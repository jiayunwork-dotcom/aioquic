"""
Tests for the guarded 0-RTT request support in :class:`H3Connection`.

The session resumption fixture from ``tests.test_connection``
(``client_and_server`` with a ``SessionTicketStore``) and the
``h3_transfer`` fixture from ``tests.test_h3`` are used exactly as the
feature is meant to be driven: the application only pumps QUIC datagrams
through ``receive_datagram`` / ``datagrams_to_send`` (via the fixtures), and
forwards the resulting QUIC events to :meth:`H3Connection.handle_event`.
"""

import time
from typing import Dict, List, Set
from unittest import TestCase

from aioquic.h3.connection import H3Connection
from aioquic.h3.events import DataReceived, H3Event, HeadersReceived
from aioquic.quic.events import ConnectionTerminated, HandshakeCompleted

from .test_connection import (
    SERVER_ADDR,
    SessionTicketStore,
    client_and_server,
    transfer,
)
from .test_h3 import (
    QUIC_CONFIGURATION_OPTIONS,
    h3_fake_client_and_server,
    h3_transfer,
)

REQUEST_HEADERS = [
    (b":method", b"GET"),
    (b":scheme", b"https"),
    (b":authority", b"localhost"),
    (b":path", b"/"),
]


def prime_session_ticket():
    """
    Perform a full handshake and return the client session ticket together
    with the server-side ticket store.
    """
    client_ticket = None
    ticket_store = SessionTicketStore()

    def save_session_ticket(ticket):
        nonlocal client_ticket
        client_ticket = ticket

    with client_and_server(
        client_kwargs={"session_ticket_handler": save_session_ticket},
        server_kwargs={"session_ticket_handler": ticket_store.add},
        client_options=QUIC_CONFIGURATION_OPTIONS,
        server_options=QUIC_CONFIGURATION_OPTIONS,
    ):
        pass

    assert client_ticket is not None
    return client_ticket, ticket_store


def drain_server_events(h3_server, quic_server) -> List[H3Event]:
    events: List[H3Event] = []
    while True:
        event = quic_server.next_event()
        if event is None:
            break
        events.extend(h3_server.handle_event(event))
    return events


def drain_client_events(h3_client, quic_client) -> List[H3Event]:
    events: List[H3Event] = []
    while True:
        event = quic_client.next_event()
        if event is None:
            break
        events.extend(h3_client.handle_event(event))
    return events


def streams_completed(events: List[H3Event], stream_ids: Set[int]) -> bool:
    ended: Set[int] = set()
    for event in events:
        if isinstance(event, (HeadersReceived, DataReceived)) and event.stream_ended:
            ended.add(event.stream_id)
    return stream_ids <= ended


def pump_until_complete(
    quic_client, h3_client, quic_server, h3_server, stream_ids, rounds=30
):
    """
    Alternate the two directions using the ``h3_transfer`` fixture until every
    expected stream has seen its end marker.
    """
    server_events = []
    for _ in range(rounds):
        server_events.extend(h3_transfer(quic_client, h3_server))
        # Driving the server->client direction also pumps the client QUIC
        # events into the guarded H3 connection, releasing buffered requests
        # when HandshakeCompleted is handled.
        h3_transfer(quic_server, h3_client)
        if streams_completed(server_events, stream_ids):
            break
    return server_events


def group_by_stream(events: List[H3Event]) -> Dict[int, List[H3Event]]:
    grouped: Dict[int, List[H3Event]] = {}
    for event in events:
        stream_id = getattr(event, "stream_id", None)
        if stream_id is not None:
            grouped.setdefault(stream_id, []).append(event)
    return grouped


class GuardEarlyRequestsApiTest(TestCase):
    def test_default_disabled(self):
        with client_and_server() as (quic_client, quic_server):
            h3_client = H3Connection(quic_client)
            h3_server = H3Connection(quic_server)
            self.assertFalse(h3_client._guard_early_requests)
            self.assertFalse(h3_server._guard_early_requests)

    def test_server_guard_raises_value_error(self):
        with client_and_server() as (quic_client, quic_server):
            # Enabling the guard on a server is a programming error.
            with self.assertRaises(ValueError):
                H3Connection(quic_server, guard_early_requests=True)
            # The client accepts the flag.
            h3_client = H3Connection(quic_client, guard_early_requests=True)
            self.assertTrue(h3_client._guard_early_requests)

    def test_early_is_keyword_only(self):
        with client_and_server(handshake=False) as (quic_client, quic_server):
            quic_client.connect(SERVER_ADDR, now=time.time())
            h3_client = H3Connection(quic_client, guard_early_requests=True)
            stream_id = quic_client.get_next_available_stream_id()

            # `early` cannot be passed positionally.
            with self.assertRaises(TypeError):
                h3_client.send_headers(stream_id, REQUEST_HEADERS, False, True)

    def test_trailer_early_raises_value_error(self):
        with client_and_server(handshake=False) as (quic_client, quic_server):
            quic_client.connect(SERVER_ADDR, now=time.time())
            h3_client = H3Connection(quic_client, guard_early_requests=True)

            # Early stream: the first HEADERS decides early=True, the trailer
            # must not be able to override it.
            early_stream = quic_client.get_next_available_stream_id()
            h3_client.send_headers(early_stream, REQUEST_HEADERS, early=True)
            with self.assertRaises(ValueError):
                h3_client.send_headers(early_stream, [(b"x-trailer", b"1")], early=True)

            # Waiting stream: same rule for a trailer explicitly marked early.
            waiting_stream = quic_client.get_next_available_stream_id()
            h3_client.send_headers(waiting_stream, REQUEST_HEADERS)
            with self.assertRaises(ValueError):
                h3_client.send_headers(
                    waiting_stream, [(b"x-trailer", b"1")], early=True
                )

    def test_ordering_checks_still_apply_to_buffered_streams(self):
        with client_and_server(handshake=False) as (quic_client, quic_server):
            quic_client.connect(SERVER_ADDR, now=time.time())
            h3_client = H3Connection(quic_client, guard_early_requests=True)
            stream_id = quic_client.get_next_available_stream_id()

            # DATA before HEADERS is rejected.
            with self.assertRaises(Exception):
                h3_client.send_data(stream_id, b"x", end_stream=False)

            h3_client.send_headers(stream_id, REQUEST_HEADERS)
            h3_client.send_data(stream_id, b"x", end_stream=False)
            h3_client.send_headers(stream_id, [(b"x-trailer", b"1")], end_stream=True)

            # A third HEADERS frame is still rejected.
            with self.assertRaises(Exception):
                h3_client.send_headers(stream_id, [(b"x-other", b"2")])

            # DATA after trailers is still rejected.
            with self.assertRaises(Exception):
                h3_client.send_data(stream_id, b"y", end_stream=True)

    def test_guard_with_fake_quic(self):
        # The repository's FakeQuicConnection double must work with the
        # guarded API as well (stream reservation uses the public send path).
        with h3_fake_client_and_server() as (quic_client, quic_server):
            h3_client = H3Connection(quic_client, guard_early_requests=True)
            H3Connection(quic_server)

            early_id = quic_client.get_next_available_stream_id()
            h3_client.send_headers(early_id, REQUEST_HEADERS, early=True)
            h3_client.send_data(early_id, b"hello", end_stream=True)

            waiting_id = quic_client.get_next_available_stream_id()
            h3_client.send_headers(waiting_id, REQUEST_HEADERS)
            h3_client.send_data(waiting_id, b"world", end_stream=True)

            # The waiting request's operations are buffered, not transmitted.
            self.assertEqual(len(h3_client._stream[waiting_id].pending_writes), 2)
            queued_stream_ids = {event.stream_id for event in quic_client.stream_queue}
            self.assertIn(early_id, queued_stream_ids)
            self.assertNotIn(waiting_id, queued_stream_ids)


class GuardEarlyRequestsTransferTest(TestCase):
    def _assert_request_delivered_once(
        self,
        stream_events: List[H3Event],
        *,
        expected_headers,
        expected_body: bytes,
        expected_trailers=None,
    ):
        headers_events = [e for e in stream_events if isinstance(e, HeadersReceived)]
        data_events = [e for e in stream_events if isinstance(e, DataReceived)]

        # Exactly one initial HEADERS delivery.
        initial = [
            e for e in headers_events if e.headers and e.headers[0][0] == b":method"
        ]
        self.assertEqual(len(initial), 1)
        self.assertEqual(initial[0].headers, expected_headers)

        # Body bytes are delivered in order, each exactly once.
        self.assertEqual(b"".join(e.data for e in data_events), expected_body)

        if expected_trailers is not None:
            trailers = [
                e
                for e in headers_events
                if e is not initial[0]
                and not any(k.startswith(b":") for k, _ in e.headers)
            ]
            self.assertEqual(len(trailers), 1)
            self.assertEqual(trailers[0].headers, expected_trailers)
            self.assertTrue(trailers[0].stream_ended)
        else:
            ended_data = [e for e in data_events if e.stream_ended]
            self.assertEqual(len(ended_data), 1)

    def test_early_request_accepted_and_waiting_released(self):
        ticket, ticket_store = prime_session_ticket()

        with client_and_server(
            client_options={**QUIC_CONFIGURATION_OPTIONS, "session_ticket": ticket},
            server_kwargs={"session_ticket_fetcher": ticket_store.pop},
            server_options=QUIC_CONFIGURATION_OPTIONS,
            handshake=False,
        ) as (quic_client, quic_server):
            quic_client.connect(SERVER_ADDR, now=time.time())
            h3_client = H3Connection(quic_client, guard_early_requests=True)
            h3_server = H3Connection(quic_server)

            # The waiting request is submitted FIRST, with all of its parts.
            waiting_id = quic_client.get_next_available_stream_id()
            waiting_headers = [
                (b":method", b"POST"),
                (b":scheme", b"https"),
                (b":authority", b"localhost"),
                (b":path", b"/waiting"),
                (b"x-request", b"waiting"),
            ]
            waiting_trailers = [(b"x-trailer", b"waiting-ok")]
            h3_client.send_headers(waiting_id, waiting_headers)
            h3_client.send_data(waiting_id, b"waiting-", end_stream=False)
            h3_client.send_data(waiting_id, b"body", end_stream=False)
            h3_client.send_headers(waiting_id, waiting_trailers, end_stream=True)

            # Mutating the caller's objects after submission must not change
            # the buffered content.
            waiting_headers.append((b"x-mutated", b"too-late"))
            waiting_trailers.append((b"x-mutated", b"too-late"))

            # The early request is submitted AFTER the waiting one and must
            # still be able to use 0-RTT.
            early_id = quic_client.get_next_available_stream_id()
            early_headers = [
                (b":method", b"GET"),
                (b":scheme", b"https"),
                (b":authority", b"localhost"),
                (b":path", b"/early"),
                (b"x-request", b"early"),
            ]
            h3_client.send_headers(early_id, early_headers, early=True)
            h3_client.send_data(early_id, b"early-body", end_stream=True)

            # Accepting the first HEADERS occupies the stream IDs: the next
            # allocation follows the streams already reserved/created.
            self.assertEqual(quic_client.get_next_available_stream_id(), early_id + 4)

            # The waiting QUIC stream is reserved but carries no bytes yet;
            # all four H3 operations are still buffered.
            waiting_quic_stream = quic_client._streams[waiting_id]
            self.assertEqual(waiting_quic_stream.sender._buffer_stop, 0)
            self.assertEqual(len(h3_client._stream[waiting_id].pending_writes), 4)
            self.assertFalse(h3_client._guard_released)

            # First client flight: the early request goes out in 0-RTT while
            # the waiting request is held back.
            transfer(quic_client, quic_server)
            first_server_events = drain_server_events(h3_server, quic_server)
            first_stream_ids = {
                e.stream_id
                for e in first_server_events
                if isinstance(e, (HeadersReceived, DataReceived))
            }
            self.assertIn(early_id, first_stream_ids)
            self.assertNotIn(waiting_id, first_stream_ids)

            # The waiting stream still has no wire bytes after the 0-RTT flight.
            self.assertEqual(waiting_quic_stream.sender._buffer_stop, 0)

            # Drive the server handshake flight and pump the client events:
            # HandshakeCompleted releases the waiting request.
            transfer(quic_server, quic_client)
            drain_client_events(h3_client, quic_client)
            self.assertTrue(h3_client._guard_released)
            self.assertGreater(waiting_quic_stream.sender._buffer_stop, 0)
            self.assertEqual(h3_client._stream[waiting_id].pending_writes, [])

            # Pump until both requests have been fully delivered.
            server_events = list(first_server_events)
            for _ in range(20):
                server_events.extend(h3_transfer(quic_client, h3_server))
                h3_transfer(quic_server, h3_client)
                if streams_completed(server_events, {waiting_id, early_id}):
                    break

            grouped = group_by_stream(server_events)
            self._assert_request_delivered_once(
                grouped[early_id],
                expected_headers=early_headers[:5],
                expected_body=b"early-body",
            )
            self._assert_request_delivered_once(
                grouped[waiting_id],
                expected_headers=[
                    (b":method", b"POST"),
                    (b":scheme", b"https"),
                    (b":authority", b"localhost"),
                    (b":path", b"/waiting"),
                    (b"x-request", b"waiting"),
                ],
                expected_body=b"waiting-body",
                expected_trailers=[(b"x-trailer", b"waiting-ok")],
            )

    def test_early_rejected_0rtt_is_resent_in_1rtt(self):
        ticket, ticket_store = prime_session_ticket()

        # No session ticket fetcher on the second server: the resumed PSK is
        # not accepted, so 0-RTT is rejected and the server has no 0-RTT keys.
        with client_and_server(
            client_options={**QUIC_CONFIGURATION_OPTIONS, "session_ticket": ticket},
            server_options=QUIC_CONFIGURATION_OPTIONS,
            handshake=False,
        ) as (quic_client, quic_server):
            quic_client.connect(SERVER_ADDR, now=time.time())
            h3_client = H3Connection(quic_client, guard_early_requests=True)
            h3_server = H3Connection(quic_server)

            waiting_id = quic_client.get_next_available_stream_id()
            h3_client.send_headers(
                waiting_id,
                [
                    (b":method", b"POST"),
                    (b":scheme", b"https"),
                    (b":authority", b"localhost"),
                    (b":path", b"/waiting"),
                ],
            )
            h3_client.send_data(waiting_id, b"waiting-body", end_stream=True)

            early_id = quic_client.get_next_available_stream_id()
            early_headers = [
                (b":method", b"GET"),
                (b":scheme", b"https"),
                (b":authority", b"localhost"),
                (b":path", b"/early"),
            ]
            h3_client.send_headers(early_id, early_headers, early=True)
            h3_client.send_data(early_id, b"early-body", end_stream=True)

            # Spy on the immediate 0-RTT retransmission hook.
            retransmit_calls: List[float] = []
            original_retransmit = quic_client._retransmit_zero_rtt

            def spy_retransmit(now):
                retransmit_calls.append(now)
                return original_retransmit(now)

            quic_client._retransmit_zero_rtt = spy_retransmit

            # First flight carries the early request in 0-RTT; the rejecting
            # server drops the 0-RTT packet and only completes the handshake.
            transfer(quic_client, quic_server)
            first_server_events = drain_server_events(h3_server, quic_server)
            self.assertFalse(
                any(
                    isinstance(e, (HeadersReceived, DataReceived))
                    and e.stream_id == early_id
                    for e in first_server_events
                )
            )

            # Server's full (certificate) handshake flight.
            transfer(quic_server, quic_client)

            # Pump the client QUIC events through the guarded H3 connection;
            # the HandshakeCompleted hook performs the release and the
            # immediate 0-RTT retransmission.
            quic_client_events = []
            while True:
                event = quic_client.next_event()
                if event is None:
                    break
                quic_client_events.append(event)
                h3_client.handle_event(event)

            handshake_events = [
                e for e in quic_client_events if isinstance(e, HandshakeCompleted)
            ]
            self.assertEqual(len(handshake_events), 1)
            self.assertFalse(handshake_events[0].early_data_accepted)
            self.assertEqual(len(retransmit_calls), 1)

            # The early stream's original ranges have been re-queued at their
            # original offsets (no loss timer involved).
            early_sender = quic_client._streams[early_id].sender
            pending_ranges = [r for r in early_sender._pending]
            self.assertTrue(
                any(
                    r.start == 0 and r.stop == early_sender._buffer_stop
                    for r in pending_ranges
                ),
                pending_ranges,
            )

            # Pump the retransmitted early flight and the released waiting
            # request until both are delivered.
            server_events = list(first_server_events)
            for _ in range(20):
                server_events.extend(h3_transfer(quic_client, h3_server))
                h3_transfer(quic_server, h3_client)
                if streams_completed(server_events, {waiting_id, early_id}):
                    break

            grouped = group_by_stream(server_events)
            self._assert_request_delivered_once(
                grouped[early_id],
                expected_headers=early_headers,
                expected_body=b"early-body",
            )
            self._assert_request_delivered_once(
                grouped[waiting_id],
                expected_headers=[
                    (b":method", b"POST"),
                    (b":scheme", b"https"),
                    (b":authority", b"localhost"),
                    (b":path", b"/waiting"),
                ],
                expected_body=b"waiting-body",
            )

    def test_connection_terminated_discards_pending(self):
        ticket, ticket_store = prime_session_ticket()

        with client_and_server(
            client_options={**QUIC_CONFIGURATION_OPTIONS, "session_ticket": ticket},
            server_kwargs={"session_ticket_fetcher": ticket_store.pop},
            server_options=QUIC_CONFIGURATION_OPTIONS,
            handshake=False,
        ) as (quic_client, quic_server):
            quic_client.connect(SERVER_ADDR, now=time.time())
            h3_client = H3Connection(quic_client, guard_early_requests=True)

            stream_id = quic_client.get_next_available_stream_id()
            h3_client.send_headers(stream_id, REQUEST_HEADERS)
            h3_client.send_data(stream_id, b"body", end_stream=True)
            self.assertEqual(len(h3_client._stream[stream_id].pending_writes), 2)

            # The connection is gone before the handshake completes.
            h3_client.handle_event(
                ConnectionTerminated(
                    error_code=0, frame_type=None, reason_phrase="closed"
                )
            )
            self.assertEqual(h3_client._stream[stream_id].pending_writes, [])
            self.assertTrue(h3_client._guard_released)

    def test_qpack_instructions_of_waiting_request_are_deferred(self):
        ticket, ticket_store = prime_session_ticket()

        with client_and_server(
            client_options={**QUIC_CONFIGURATION_OPTIONS, "session_ticket": ticket},
            server_kwargs={"session_ticket_fetcher": ticket_store.pop},
            server_options=QUIC_CONFIGURATION_OPTIONS,
            handshake=False,
        ) as (quic_client, quic_server):
            quic_client.connect(SERVER_ADDR, now=time.time())
            h3_client = H3Connection(quic_client, guard_early_requests=True)
            h3_server = H3Connection(quic_server)

            # Make the client QPACK encoder emit dynamic-table instructions
            # for repeated custom header fields.
            h3_client._encoder.apply_settings(
                max_table_capacity=4096, blocked_streams=16
            )

            encode_calls: List[int] = []
            original_encode_headers = h3_client._encode_headers

            def recording_encode_headers(stream_id, headers):
                encode_calls.append(stream_id)
                return original_encode_headers(stream_id, headers)

            h3_client._encode_headers = recording_encode_headers

            shared_headers = [
                (b":method", b"GET"),
                (b":scheme", b"https"),
                (b":authority", b"localhost"),
                (b":path", b"/"),
                (b"x-shared", b"dynamic-table-value"),
            ]

            early_id = quic_client.get_next_available_stream_id()
            h3_client.send_headers(early_id, shared_headers, early=True)
            h3_client.send_data(early_id, b"early", end_stream=True)
            encoder_bytes_after_early = h3_client._encoder_bytes_sent
            encode_calls.clear()

            waiting_id = quic_client.get_next_available_stream_id()
            h3_client.send_headers(waiting_id, shared_headers)
            h3_client.send_data(waiting_id, b"waiting", end_stream=True)

            # Submitting the waiting request must not encode its headers yet:
            # no QPACK encoder instructions and no encode call for its stream.
            self.assertEqual(encode_calls, [])
            self.assertEqual(h3_client._encoder_bytes_sent, encoder_bytes_after_early)

            # The first (0-RTT) flight must not contain the waiting stream or
            # its QPACK encoding.
            transfer(quic_client, quic_server)
            server_events = drain_server_events(h3_server, quic_server)
            self.assertEqual(encode_calls, [])
            self.assertEqual(h3_client._encoder_bytes_sent, encoder_bytes_after_early)

            # Handshake completion releases the waiting request, which now
            # runs QPACK encoding (producing the encoder instructions) and
            # transmits everything.
            transfer(quic_server, quic_client)
            drain_client_events(h3_client, quic_client)
            self.assertIn(waiting_id, encode_calls)
            self.assertGreater(h3_client._encoder_bytes_sent, encoder_bytes_after_early)

            for _ in range(20):
                server_events.extend(h3_transfer(quic_client, h3_server))
                h3_transfer(quic_server, h3_client)
                if streams_completed(server_events, {waiting_id, early_id}):
                    break

            grouped = group_by_stream(server_events)
            self._assert_request_delivered_once(
                grouped[early_id],
                expected_headers=shared_headers,
                expected_body=b"early",
            )
            self._assert_request_delivered_once(
                grouped[waiting_id],
                expected_headers=shared_headers,
                expected_body=b"waiting",
            )

    def test_large_bodies_are_fragmented_and_delivered_once(self):
        ticket, ticket_store = prime_session_ticket()
        large_waiting = b"Z" * 200000
        large_early = b"E" * 120000

        with client_and_server(
            client_options={**QUIC_CONFIGURATION_OPTIONS, "session_ticket": ticket},
            server_kwargs={"session_ticket_fetcher": ticket_store.pop},
            server_options=QUIC_CONFIGURATION_OPTIONS,
            handshake=False,
        ) as (quic_client, quic_server):
            quic_client.connect(SERVER_ADDR, now=time.time())
            h3_client = H3Connection(quic_client, guard_early_requests=True)
            h3_server = H3Connection(quic_server)

            waiting_id = quic_client.get_next_available_stream_id()
            h3_client.send_headers(
                waiting_id,
                [
                    (b":method", b"POST"),
                    (b":scheme", b"https"),
                    (b":authority", b"localhost"),
                    (b":path", b"/large-waiting"),
                ],
            )
            h3_client.send_data(waiting_id, large_waiting, end_stream=True)

            early_id = quic_client.get_next_available_stream_id()
            h3_client.send_headers(
                early_id,
                [
                    (b":method", b"POST"),
                    (b":scheme", b"https"),
                    (b":authority", b"localhost"),
                    (b":path", b"/large-early"),
                ],
                early=True,
            )
            h3_client.send_data(early_id, large_early, end_stream=True)

            server_events = pump_until_complete(
                quic_client,
                h3_client,
                quic_server,
                h3_server,
                {waiting_id, early_id},
                rounds=80,
            )
            grouped = group_by_stream(server_events)

            self._assert_request_delivered_once(
                grouped[early_id],
                expected_headers=[
                    (b":method", b"POST"),
                    (b":scheme", b"https"),
                    (b":authority", b"localhost"),
                    (b":path", b"/large-early"),
                ],
                expected_body=large_early,
            )
            self._assert_request_delivered_once(
                grouped[waiting_id],
                expected_headers=[
                    (b":method", b"POST"),
                    (b":scheme", b"https"),
                    (b":authority", b"localhost"),
                    (b":path", b"/large-waiting"),
                ],
                expected_body=large_waiting,
            )
