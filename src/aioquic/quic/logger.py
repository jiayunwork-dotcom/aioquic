import binascii
import json
import os
import time
import uuid
import weakref
from collections import deque
from typing import Any, Deque, Dict, List, Optional

from ..h3.events import Headers
from .packet import (
    QuicFrameType,
    QuicPacketType,
    QuicStreamFrame,
    QuicTransportParameters,
)
from .rangeset import RangeSet

PACKET_TYPE_NAMES = {
    QuicPacketType.INITIAL: "initial",
    QuicPacketType.HANDSHAKE: "handshake",
    QuicPacketType.ZERO_RTT: "0RTT",
    QuicPacketType.ONE_RTT: "1RTT",
    QuicPacketType.RETRY: "retry",
    QuicPacketType.VERSION_NEGOTIATION: "version_negotiation",
}
QLOG_VERSION = "0.3"


def hexdump(data: bytes) -> str:
    return binascii.hexlify(data).decode("ascii")


class QuicLoggerTrace:
    """
    A QUIC event trace.

    Events are logged in the format defined by qlog.

    See:
    - https://datatracker.ietf.org/doc/html/draft-ietf-quic-qlog-main-schema-02
    - https://datatracker.ietf.org/doc/html/draft-marx-quic-qlog-quic-events
    - https://datatracker.ietf.org/doc/html/draft-marx-quic-qlog-h3-events
    """

    def __init__(self, *, is_client: bool, odcid: bytes) -> None:
        self._odcid = odcid
        self._events: Deque[Dict[str, Any]] = deque()
        self._vantage_point = {
            "name": "aioquic",
            "type": "client" if is_client else "server",
        }

    # QUIC

    def encode_ack_frame(self, ranges: RangeSet, delay: float) -> Dict:
        return {
            "ack_delay": self.encode_time(delay),
            "acked_ranges": [[x.start, x.stop - 1] for x in ranges],
            "frame_type": "ack",
        }

    def encode_connection_close_frame(
        self, error_code: int, frame_type: Optional[int], reason_phrase: str
    ) -> Dict:
        attrs = {
            "error_code": error_code,
            "error_space": "application" if frame_type is None else "transport",
            "frame_type": "connection_close",
            "raw_error_code": error_code,
            "reason": reason_phrase,
        }
        if frame_type is not None:
            attrs["trigger_frame_type"] = frame_type

        return attrs

    def encode_connection_limit_frame(self, frame_type: int, maximum: int) -> Dict:
        if frame_type == QuicFrameType.MAX_DATA:
            return {"frame_type": "max_data", "maximum": maximum}
        else:
            return {
                "frame_type": "max_streams",
                "maximum": maximum,
                "stream_type": "unidirectional"
                if frame_type == QuicFrameType.MAX_STREAMS_UNI
                else "bidirectional",
            }

    def encode_crypto_frame(self, frame: QuicStreamFrame) -> Dict:
        return {
            "frame_type": "crypto",
            "length": len(frame.data),
            "offset": frame.offset,
        }

    def encode_data_blocked_frame(self, limit: int) -> Dict:
        return {"frame_type": "data_blocked", "limit": limit}

    def encode_datagram_frame(self, length: int) -> Dict:
        return {"frame_type": "datagram", "length": length}

    def encode_handshake_done_frame(self) -> Dict:
        return {"frame_type": "handshake_done"}

    def encode_max_stream_data_frame(self, maximum: int, stream_id: int) -> Dict:
        return {
            "frame_type": "max_stream_data",
            "maximum": maximum,
            "stream_id": stream_id,
        }

    def encode_new_connection_id_frame(
        self,
        connection_id: bytes,
        retire_prior_to: int,
        sequence_number: int,
        stateless_reset_token: bytes,
    ) -> Dict:
        return {
            "connection_id": hexdump(connection_id),
            "frame_type": "new_connection_id",
            "length": len(connection_id),
            "reset_token": hexdump(stateless_reset_token),
            "retire_prior_to": retire_prior_to,
            "sequence_number": sequence_number,
        }

    def encode_new_token_frame(self, token: bytes) -> Dict:
        return {
            "frame_type": "new_token",
            "length": len(token),
            "token": hexdump(token),
        }

    def encode_padding_frame(self) -> Dict:
        return {"frame_type": "padding"}

    def encode_path_challenge_frame(self, data: bytes) -> Dict:
        return {"data": hexdump(data), "frame_type": "path_challenge"}

    def encode_path_response_frame(self, data: bytes) -> Dict:
        return {"data": hexdump(data), "frame_type": "path_response"}

    def encode_ping_frame(self) -> Dict:
        return {"frame_type": "ping"}

    def encode_reset_stream_frame(
        self, error_code: int, final_size: int, stream_id: int
    ) -> Dict:
        return {
            "error_code": error_code,
            "final_size": final_size,
            "frame_type": "reset_stream",
            "stream_id": stream_id,
        }

    def encode_retire_connection_id_frame(self, sequence_number: int) -> Dict:
        return {
            "frame_type": "retire_connection_id",
            "sequence_number": sequence_number,
        }

    def encode_stream_data_blocked_frame(self, limit: int, stream_id: int) -> Dict:
        return {
            "frame_type": "stream_data_blocked",
            "limit": limit,
            "stream_id": stream_id,
        }

    def encode_stop_sending_frame(self, error_code: int, stream_id: int) -> Dict:
        return {
            "frame_type": "stop_sending",
            "error_code": error_code,
            "stream_id": stream_id,
        }

    def encode_stream_frame(self, frame: QuicStreamFrame, stream_id: int) -> Dict:
        return {
            "fin": frame.fin,
            "frame_type": "stream",
            "length": len(frame.data),
            "offset": frame.offset,
            "stream_id": stream_id,
        }

    def encode_streams_blocked_frame(self, is_unidirectional: bool, limit: int) -> Dict:
        return {
            "frame_type": "streams_blocked",
            "limit": limit,
            "stream_type": "unidirectional" if is_unidirectional else "bidirectional",
        }

    def encode_time(self, seconds: float) -> float:
        """
        Convert a time to milliseconds.
        """
        return seconds * 1000

    def encode_transport_parameters(
        self, owner: str, parameters: QuicTransportParameters
    ) -> Dict[str, Any]:
        data: Dict[str, Any] = {"owner": owner}
        for param_name, param_value in parameters.__dict__.items():
            if isinstance(param_value, bool):
                data[param_name] = param_value
            elif isinstance(param_value, bytes):
                data[param_name] = hexdump(param_value)
            elif isinstance(param_value, int):
                data[param_name] = param_value
        return data

    def packet_type(self, packet_type: QuicPacketType) -> str:
        return PACKET_TYPE_NAMES[packet_type]

    # HTTP/3

    def encode_http3_data_frame(self, length: int, stream_id: int) -> Dict:
        return {
            "frame": {"frame_type": "data"},
            "length": length,
            "stream_id": stream_id,
        }

    def encode_http3_headers_frame(
        self, length: int, headers: Headers, stream_id: int
    ) -> Dict:
        return {
            "frame": {
                "frame_type": "headers",
                "headers": self._encode_http3_headers(headers),
            },
            "length": length,
            "stream_id": stream_id,
        }

    def encode_http3_push_promise_frame(
        self, length: int, headers: Headers, push_id: int, stream_id: int
    ) -> Dict:
        return {
            "frame": {
                "frame_type": "push_promise",
                "headers": self._encode_http3_headers(headers),
                "push_id": push_id,
            },
            "length": length,
            "stream_id": stream_id,
        }

    def _encode_http3_headers(self, headers: Headers) -> List[Dict]:
        return [
            {"name": h[0].decode("utf8"), "value": h[1].decode("utf8")} for h in headers
        ]

    # CORE

    def log_event(self, *, category: str, event: str, data: Dict) -> None:
        self._events.append(
            {
                "data": data,
                "name": category + ":" + event,
                "time": self.encode_time(time.time()),
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        """
        Return the trace as a dictionary which can be written as JSON.
        """
        return {
            "common_fields": {
                "ODCID": hexdump(self._odcid),
            },
            "events": list(self._events),
            "vantage_point": self._vantage_point,
        }


class QuicLogger:
    """
    A QUIC event logger which stores traces in memory.
    """

    def __init__(self) -> None:
        self._traces: List[QuicLoggerTrace] = []

    def start_trace(self, is_client: bool, odcid: bytes) -> QuicLoggerTrace:
        trace = QuicLoggerTrace(is_client=is_client, odcid=odcid)
        self._traces.append(trace)
        return trace

    def end_trace(self, trace: QuicLoggerTrace) -> None:
        assert trace in self._traces, "QuicLoggerTrace does not belong to QuicLogger"

    def to_dict(self) -> Dict[str, Any]:
        """
        Return the traces as a dictionary which can be written as JSON.
        """
        return {
            "qlog_format": "JSON",
            "qlog_version": QLOG_VERSION,
            "traces": [trace.to_dict() for trace in self._traces],
        }


class QuicFileLogger(QuicLogger):
    """
    A QUIC event logger which writes one trace per file.

    By default a single ``<ODCID>.qlog`` file is written for each trace, named
    after the trace's original destination connection ID. As both endpoints of
    a connection use the same ODCID, running a client and a server with their
    loggers pointing at the same directory causes one endpoint to overwrite the
    other endpoint's file.

    Set ``preserve_traces`` to ``True`` to share a directory between several
    connections or processes. Every trace is then written to its own
    ``<ODCID>_<token>.qlog`` file using an atomic "write to a temporary file
    then rename" procedure, so partially written files can never be read back
    and no trace is ever overwritten or discarded. The saved traces can be read
    back with :meth:`read_traces`.

    :param path: The directory the qlog files are written to.
    :param preserve_traces: When ``True``, keep every completed trace in its
                            own file instead of writing a single file per
                            ODCID.
    """

    def __init__(self, path: str, preserve_traces: bool = False) -> None:
        if not os.path.isdir(path):
            raise ValueError("QUIC log output directory '%s' does not exist" % path)
        self.path = path
        self.preserve_traces = preserve_traces
        # trace -> its dict, fixed on the first end_trace() call and retained
        # only while a write failure leaves the trace pending a retry
        self._frozen: Dict[QuicLoggerTrace, Dict[str, Any]] = {}
        # traces whose file has been fully written and renamed; weak so the
        # completed traces do not have to be kept alive by the logger
        self._saved: weakref.WeakSet[QuicLoggerTrace] = weakref.WeakSet()
        super().__init__()

    def end_trace(self, trace: QuicLoggerTrace) -> None:
        assert (
            trace in self._traces or trace in self._frozen or trace in self._saved
        ), "QuicLoggerTrace does not belong to QuicLogger"

        # fix the trace's events and metadata on the first call only
        trace_dict = self._frozen.get(trace)
        if trace_dict is None and trace not in self._saved:
            trace_dict = trace.to_dict()
            self._frozen[trace] = trace_dict
            self._traces.remove(trace)

        # a repeated end_trace() or a retry only writes the trace once
        if trace in self._saved:
            return

        odcid_hex = trace_dict["common_fields"]["ODCID"]
        if self.preserve_traces:
            filename = "%s_%s-%s.qlog" % (
                odcid_hex,
                os.getpid(),
                uuid.uuid4().hex,
            )
        else:
            filename = odcid_hex + ".qlog"
        trace_path = os.path.join(self.path, filename)
        tmp_path = os.path.join(
            self.path, ".%s.%s-%s.tmp" % (odcid_hex, os.getpid(), uuid.uuid4().hex)
        )

        try:
            with open(tmp_path, "w") as logger_fp:
                json.dump(
                    {
                        "qlog_format": "JSON",
                        "qlog_version": QLOG_VERSION,
                        "traces": [trace_dict],
                    },
                    logger_fp,
                )
                logger_fp.flush()
                os.fsync(logger_fp.fileno())
            os.replace(tmp_path, trace_path)
        except OSError:
            # best-effort cleanup, the original trace can be retried later
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        self._saved.add(trace)
        self._frozen.pop(trace, None)

    def read_traces(self, odcid: bytes) -> Dict[str, Any]:
        """
        Read the fully saved traces for an original destination connection ID.

        The directory is scanned once, so the returned value is a consistent
        view of the complete files present at some point during the call:
        partially written files are ignored and files which disappear while
        they are being read are skipped. Traces whose vantage point is a client
        are listed before server traces; the order among traces with the same
        vantage point is unspecified.

        :param odcid: The original destination connection ID, as a byte string.
        :returns: A qlog dictionary, with the same outer fields as
                  :meth:`QuicLogger.to_dict`, whose ``traces`` list only
                  contains completed traces for ``odcid``.
        """
        odcid_hex = hexdump(odcid)
        prefix = odcid_hex + "_"
        client_traces: List[Dict[str, Any]] = []
        server_traces: List[Dict[str, Any]] = []
        for filename in sorted(os.listdir(self.path)):
            if not filename.endswith(".qlog"):
                continue
            stem = filename[: -len(".qlog")]
            if stem != odcid_hex and not stem.startswith(prefix):
                continue
            file_path = os.path.join(self.path, filename)
            try:
                with open(file_path, "r") as logger_fp:
                    data = json.load(logger_fp)
            except (FileNotFoundError, json.JSONDecodeError):
                # the file was renamed/removed mid-scan, or a partially
                # written file somehow lost its ".tmp" suffix; ignore it
                continue
            for trace in data.get("traces", []):
                if trace.get("common_fields", {}).get("ODCID") != odcid_hex:
                    continue
                if trace.get("vantage_point", {}).get("type") == "client":
                    client_traces.append(trace)
                else:
                    server_traces.append(trace)
        return {
            "qlog_format": "JSON",
            "qlog_version": QLOG_VERSION,
            "traces": client_traces + server_traces,
        }
