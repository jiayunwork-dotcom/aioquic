import json
import multiprocessing
import os
import tempfile
from unittest import TestCase
from unittest.mock import patch

from aioquic.quic.logger import QuicFileLogger, QuicLogger

SINGLE_TRACE = {
    "qlog_format": "JSON",
    "qlog_version": "0.3",
    "traces": [
        {
            "common_fields": {
                "ODCID": "0000000000000000",
            },
            "events": [],
            "vantage_point": {"name": "aioquic", "type": "client"},
        }
    ],
}


def write_trace(path: str, is_client: bool, odcid: bytes) -> None:
    logger = QuicFileLogger(path, preserve_traces=True)
    trace = logger.start_trace(is_client=is_client, odcid=odcid)
    trace.log_event(category="transport", event="connection_started", data={})
    logger.end_trace(trace)


class QuicLoggerTest(TestCase):
    def test_empty(self):
        logger = QuicLogger()
        self.assertEqual(
            logger.to_dict(),
            {"qlog_format": "JSON", "qlog_version": "0.3", "traces": []},
        )

    def test_single_trace(self):
        logger = QuicLogger()
        trace = logger.start_trace(is_client=True, odcid=bytes(8))
        logger.end_trace(trace)
        self.assertEqual(logger.to_dict(), SINGLE_TRACE)


class QuicFileLoggerTest(TestCase):
    def test_invalid_path(self):
        with self.assertRaises(ValueError) as cm:
            QuicFileLogger("this_path_should_not_exist")
        self.assertEqual(
            str(cm.exception),
            "QUIC log output directory 'this_path_should_not_exist' does not exist",
        )

    def test_single_trace(self):
        with tempfile.TemporaryDirectory() as dirpath:
            logger = QuicFileLogger(dirpath)
            trace = logger.start_trace(is_client=True, odcid=bytes(8))
            logger.end_trace(trace)

            filepath = os.path.join(dirpath, "0000000000000000.qlog")
            self.assertTrue(os.path.exists(filepath))

            with open(filepath, "r") as fp:
                data = json.load(fp)
            self.assertEqual(data, SINGLE_TRACE)

            # the trace is removed from the in-memory logger
            self.assertEqual(
                logger.to_dict(),
                {"qlog_format": "JSON", "qlog_version": "0.3", "traces": []},
            )

    def test_preserve_traces_both_endpoints(self):
        with tempfile.TemporaryDirectory() as dirpath:
            logger = QuicFileLogger(dirpath, preserve_traces=True)
            client_trace = logger.start_trace(is_client=True, odcid=bytes(8))
            server_trace = logger.start_trace(is_client=False, odcid=bytes(8))
            logger.end_trace(client_trace)
            logger.end_trace(server_trace)

            # each trace gets its own file, nothing is overwritten
            qlog_files = sorted(
                name for name in os.listdir(dirpath) if name.endswith(".qlog")
            )
            self.assertEqual(len(qlog_files), 2)
            for name in qlog_files:
                self.assertTrue(
                    name.startswith("0000000000000000_"),
                    name,
                )

            # no temporary file is left behind
            self.assertEqual(
                [name for name in os.listdir(dirpath) if name.endswith(".tmp")],
                [],
            )

            # read back: the client trace is listed before the server trace
            data = logger.read_traces(bytes(8))
            self.assertEqual(data["qlog_format"], "JSON")
            self.assertEqual(data["qlog_version"], "0.3")
            self.assertEqual(len(data["traces"]), 2)
            self.assertEqual(
                [trace["vantage_point"]["type"] for trace in data["traces"]],
                ["client", "server"],
            )
            for trace in data["traces"]:
                self.assertEqual(trace["common_fields"]["ODCID"], "0000000000000000")

            # other ODCIDs have no saved trace
            self.assertEqual(
                logger.read_traces(b"\x01" * 8),
                {"qlog_format": "JSON", "qlog_version": "0.3", "traces": []},
            )

    def test_preserve_traces_identical_traces_kept(self):
        with tempfile.TemporaryDirectory() as dirpath:
            logger = QuicFileLogger(dirpath, preserve_traces=True)

            # two traces with identical ODCID, role and contents
            first = logger.start_trace(is_client=True, odcid=bytes(8))
            first.log_event(category="transport", event="connection_started", data={})
            second = logger.start_trace(is_client=True, odcid=bytes(8))
            second.log_event(category="transport", event="connection_started", data={})
            logger.end_trace(first)
            logger.end_trace(second)

            qlog_files = [
                name for name in os.listdir(dirpath) if name.endswith(".qlog")
            ]
            self.assertEqual(len(qlog_files), 2)
            self.assertEqual(len(logger.read_traces(bytes(8))["traces"]), 2)

    def test_preserve_traces_events_fixed_on_first_end(self):
        with tempfile.TemporaryDirectory() as dirpath:
            logger = QuicFileLogger(dirpath, preserve_traces=True)
            trace = logger.start_trace(is_client=True, odcid=bytes(8))
            trace.log_event(category="transport", event="connection_started", data={})
            logger.end_trace(trace)

            # events logged after end_trace() must not alter the saved record
            trace.log_event(category="transport", event="connection_closed", data={})

            data = logger.read_traces(bytes(8))
            self.assertEqual(len(data["traces"][0]["events"]), 1)
            self.assertEqual(
                data["traces"][0]["events"][0]["name"],
                "transport:connection_started",
            )

    def test_preserve_traces_repeated_end_and_retry_write_once(self):
        with tempfile.TemporaryDirectory() as dirpath:
            logger = QuicFileLogger(dirpath, preserve_traces=True)
            trace = logger.start_trace(is_client=True, odcid=bytes(8))
            logger.end_trace(trace)
            first_files = set(os.listdir(dirpath))

            # ending the same trace again or "retrying" it writes nothing new
            logger.end_trace(trace)
            logger.end_trace(trace)
            self.assertEqual(set(os.listdir(dirpath)), first_files)
            self.assertEqual(len(logger.read_traces(bytes(8))["traces"]), 1)

    def test_preserve_traces_read_after_reopen(self):
        with tempfile.TemporaryDirectory() as dirpath:
            writer = QuicFileLogger(dirpath, preserve_traces=True)
            trace = writer.start_trace(is_client=True, odcid=bytes(8))
            writer.end_trace(trace)

            # a fresh logger instance can read what the previous one wrote
            reader = QuicFileLogger(dirpath, preserve_traces=True)
            data = reader.read_traces(bytes(8))
            self.assertEqual(len(data["traces"]), 1)
            self.assertEqual(
                data["traces"][0]["vantage_point"]["type"], "client"
            )

    def test_preserve_traces_also_reads_legacy_files(self):
        with tempfile.TemporaryDirectory() as dirpath:
            # a legacy single-file trace written without preserve_traces
            legacy = QuicFileLogger(dirpath)
            legacy.end_trace(legacy.start_trace(is_client=True, odcid=bytes(8)))

            preserving = QuicFileLogger(dirpath, preserve_traces=True)
            preserving.end_trace(
                preserving.start_trace(is_client=False, odcid=bytes(8))
            )

            data = preserving.read_traces(bytes(8))
            self.assertEqual(len(data["traces"]), 2)
            self.assertEqual(
                [trace["vantage_point"]["type"] for trace in data["traces"]],
                ["client", "server"],
            )

    def test_preserve_traces_write_failure_can_retry(self):
        with tempfile.TemporaryDirectory() as dirpath:
            logger = QuicFileLogger(dirpath, preserve_traces=True)
            trace = logger.start_trace(is_client=True, odcid=bytes(8))

            failures = []

            def failing_replace(src, dst):
                failures.append((src, dst))
                raise OSError("boom")

            with patch("aioquic.quic.logger.os.replace", failing_replace):
                with self.assertRaises(OSError):
                    logger.end_trace(trace)

            # nothing readable was saved and no temp file remains
            self.assertEqual(logger.read_traces(bytes(8))["traces"], [])
            self.assertEqual(
                [name for name in os.listdir(dirpath) if name.endswith(".tmp")],
                [],
            )

            # the original trace can be retried and then succeeds once
            logger.end_trace(trace)
            logger.end_trace(trace)
            self.assertEqual(len(logger.read_traces(bytes(8))["traces"]), 1)
            self.assertEqual(len(failures), 1)

    def test_preserve_traces_partial_file_never_read(self):
        with tempfile.TemporaryDirectory() as dirpath:
            logger = QuicFileLogger(dirpath, preserve_traces=True)

            # simulate a process dying mid-write, leaving its temp file behind
            trace = logger.start_trace(is_client=True, odcid=bytes(8))
            trace_dict = trace.to_dict()
            tmp_path = os.path.join(dirpath, ".0000000000000000.dead.tmp")
            with open(tmp_path, "w") as fp:
                json.dump({"qlog_version": "0.3", "traces": [trace_dict]}, fp)
                fp.write("{ incomplete")

            self.assertEqual(logger.read_traces(bytes(8))["traces"], [])

            # a completed trace is still read normally
            other = logger.start_trace(is_client=False, odcid=bytes(8))
            logger.end_trace(other)
            data = logger.read_traces(bytes(8))
            self.assertEqual(len(data["traces"]), 1)
            self.assertEqual(data["traces"][0]["vantage_point"]["type"], "server")

    def test_preserve_traces_two_processes_share_directory(self):
        with tempfile.TemporaryDirectory() as dirpath:
            ctx = multiprocessing.get_context("spawn")
            processes = [
                ctx.Process(
                    target=write_trace,
                    args=(dirpath, is_client, bytes(8)),
                )
                for is_client in (True, False)
            ]
            for process in processes:
                process.start()
            for process in processes:
                process.join(30)
                self.assertEqual(process.exitcode, 0)

            logger = QuicFileLogger(dirpath, preserve_traces=True)
            data = logger.read_traces(bytes(8))
            self.assertEqual(len(data["traces"]), 2)
            self.assertEqual(
                [trace["vantage_point"]["type"] for trace in data["traces"]],
                ["client", "server"],
            )
            self.assertEqual(
                [name for name in os.listdir(dirpath) if name.endswith(".tmp")],
                [],
            )
