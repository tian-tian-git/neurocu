"""离线单元测试：WebSocket RFC6455 纯内存对拍（假服务端 socketpair + 字节流喂解析器）。"""
from __future__ import annotations

import base64
import os
import socket
import struct
import sys
import threading
import unittest
from pathlib import Path


from neurocu.browser_cdp.ws_client import (  # noqa: E402
    WebSocketClient, FrameDecoder, Frame, HandshakeError, ProtocolError,
    FrameTooLarge, WebSocketClosed, WebSocketTimeout, compute_accept,
    make_client_key, mask_payload, encode_frame,
    OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG, OP_CONT,
)


def server_frame(opcode: int, payload: bytes = b"", fin: bool = True) -> bytes:
    return encode_frame(opcode, payload, fin=fin, mask_key=None)


class FakeWsServer:
    """socketpair 假服务端：完成握手后可逐帧注入/读取原始字节。"""

    def __init__(self, client: WebSocketClient, accept_override: str | None = None,
                 status: str = "HTTP/1.1 101 Switching Protocols"):
        self.client = client
        self.client_sock, self.server_sock = socket.socketpair()
        self.accept_override = accept_override
        self.status = status
        self.received = b""
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self):
        sock = self.server_sock
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                return
            buf += chunk
        self.received = buf
        key = ""
        for line in buf.decode("latin-1").split("\r\n")[1:]:
            name, _, value = line.partition(":")
            if name.strip().lower() == "sec-websocket-key":
                key = value.strip()
        accept = self.accept_override or compute_accept(key)
        resp = (f"{self.status}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n")
        sock.sendall(resp.encode("ascii"))

    def start(self) -> WebSocketClient:
        self._thread.start()
        self.client._handshake(self.client_sock)
        self._thread.join(timeout=5)
        return self.client

    def send(self, data: bytes):
        self.server_sock.sendall(data)

    def read_frames(self, count: int = 1) -> list[Frame]:
        """读取客户端发来的帧（必带掩码，自动去掩码）。"""
        decoder = FrameDecoder(require_unmasked=False)
        frames: list[Frame] = []
        while len(frames) < count:
            chunk = self.server_sock.recv(65536)
            if not chunk:
                break
            frames.extend(decoder.feed(chunk))
        return frames

    def close(self):
        try:
            self.server_sock.close()
        except OSError:
            pass
        try:
            self.client_sock.close()
        except OSError:
            pass


def make_client(**kwargs) -> WebSocketClient:
    return WebSocketClient("ws://127.0.0.1:9/devtools/browser/test", **kwargs)


class TestFrameCodec(unittest.TestCase):
    def test_accept_rfc6455_vector(self):
        # RFC6455 §1.3 官方示例向量
        self.assertEqual(compute_accept("dGhlIHNhbXBsZSBub25jZQ=="),
                         "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")

    def test_client_key_is_16_random_bytes(self):
        k1, k2 = make_client_key(), make_client_key()
        self.assertNotEqual(k1, k2)
        self.assertEqual(len(base64.b64decode(k1)), 16)

    def test_mask_known_vector_and_involution(self):
        key, data = b"\x37\xfa\x21\x3d", b"Hello"
        masked = mask_payload(key, data)
        self.assertEqual(masked, b"\x7f\x9f\x4d\x51\x58")  # RFC6455 §5.7 示例
        self.assertEqual(mask_payload(key, masked), data)

    def test_mask_empty_and_long_payload(self):
        key = os.urandom(4)
        self.assertEqual(mask_payload(key, b""), b"")
        data = os.urandom(100003)
        self.assertEqual(mask_payload(key, mask_payload(key, data)), data)

    def test_encode_small_medium_large_lengths(self):
        for n in (5, 125, 126, 65535, 65536, 70000):
            payload = b"x" * n
            raw = encode_frame(OP_BINARY, payload)
            frames = FrameDecoder().feed(raw)
            self.assertEqual(len(frames), 1)
            self.assertEqual(frames[0].payload, payload)
            self.assertTrue(frames[0].fin)

    def test_client_frame_always_masked_header(self):
        raw = encode_frame(OP_TEXT, b"hi", mask_key=b"\x01\x02\x03\x04")
        self.assertTrue(raw[1] & 0x80)          # MASK 位必须置位
        self.assertEqual(raw[2:6], b"\x01\x02\x03\x04")
        frames = FrameDecoder(require_unmasked=False).feed(raw)
        self.assertEqual(frames[0].payload, b"hi")

    def test_control_frame_constraints(self):
        with self.assertRaises(ValueError):
            encode_frame(OP_PING, b"x" * 126)
        with self.assertRaises(ValueError):
            encode_frame(OP_CLOSE, b"", fin=False)
        with self.assertRaises(ValueError):
            encode_frame(0x3, b"")              # 非法 opcode

    def test_decode_partial_bytes_then_complete(self):
        raw = server_frame(OP_TEXT, "你好，世界".encode("utf-8"))
        dec = FrameDecoder()
        self.assertEqual(dec.feed(raw[:3]), [])
        self.assertEqual(dec.feed(raw[3:7]), [])
        frames = dec.feed(raw[7:])
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].payload.decode("utf-8"), "你好，世界")

    def test_decode_multiple_frames_one_chunk(self):
        raw = server_frame(OP_TEXT, b"a") + server_frame(OP_TEXT, b"b") + server_frame(OP_PING, b"c")
        frames = FrameDecoder().feed(raw)
        self.assertEqual([f.opcode for f in frames], [OP_TEXT, OP_TEXT, OP_PING])

    def test_decode_rejects_rsv_and_bad_opcode(self):
        bad = bytearray(server_frame(OP_TEXT, b"x"))
        bad[0] |= 0x40                          # RSV1
        with self.assertRaises(ProtocolError):
            FrameDecoder().feed(bytes(bad))
        bad2 = bytearray(server_frame(OP_TEXT, b"x"))
        bad2[0] = (bad2[0] & 0xF0) | 0x3        # 保留 opcode
        with self.assertRaises(ProtocolError):
            FrameDecoder().feed(bytes(bad2))

    def test_decode_rejects_masked_server_frame(self):
        raw = encode_frame(OP_TEXT, b"x", mask_key=b"\x00\x00\x00\x00")
        with self.assertRaises(ProtocolError):
            FrameDecoder(require_unmasked=True).feed(raw)

    def test_decode_rejects_fragmented_control(self):
        bad = bytearray(server_frame(OP_PING, b"x"))
        bad[0] &= 0x7F                          # 清 FIN
        with self.assertRaises(ProtocolError):
            FrameDecoder().feed(bytes(bad))

    def test_frame_size_limit(self):
        dec = FrameDecoder(max_frame_size=100)
        with self.assertRaises(FrameTooLarge):
            dec.feed(server_frame(OP_BINARY, b"x" * 101))


class TestWebSocketClient(unittest.TestCase):
    def setUp(self):
        self.server = FakeWsServer(make_client(timeout=3.0))
        self.client = self.server.start()

    def tearDown(self):
        try:
            self.client.close()
        finally:
            self.server.close()

    def test_handshake_request_headers(self):
        head = self.server.received.decode("latin-1")
        self.assertIn("GET /devtools/browser/test HTTP/1.1", head)
        self.assertIn("Upgrade: websocket", head)
        self.assertIn("Connection: Upgrade", head)
        self.assertIn("Sec-WebSocket-Version: 13", head)
        self.assertIn("Sec-WebSocket-Key: ", head)

    def test_handshake_bad_accept_rejected(self):
        client = make_client()
        server = FakeWsServer(client, accept_override="AAAA")
        try:
            with self.assertRaises(HandshakeError):
                server.start()
        finally:
            server.close()

    def test_handshake_non_101_rejected(self):
        client = make_client()
        server = FakeWsServer(client, status="HTTP/1.1 403 Forbidden")
        try:
            with self.assertRaises(HandshakeError):
                server.start()
        finally:
            server.close()

    def test_send_text_masked_and_server_decodes(self):
        self.client.send_text('{"id":1}')
        frames = self.server.read_frames(1)
        self.assertEqual(frames[0].opcode, OP_TEXT)
        self.assertEqual(frames[0].payload, b'{"id":1}')

    def test_recv_fragmented_with_interleaved_ping(self):
        self.server.send(server_frame(OP_TEXT, "你好".encode("utf-8"), fin=False))
        self.server.send(server_frame(OP_PING, b"hb"))
        self.server.send(server_frame(OP_CONT, "，世界".encode("utf-8"), fin=True))
        msg = self.client.recv_message(timeout=3)
        self.assertEqual(msg, "你好，世界")
        self.assertEqual(self.client.pings_received, 1)
        pong = self.server.read_frames(1)[0]
        self.assertEqual(pong.opcode, OP_PONG)
        self.assertEqual(pong.payload, b"hb")   # pong 必须回显 ping payload

    def test_recv_fragmented_binary(self):
        self.server.send(server_frame(OP_BINARY, b"\x00\x01", fin=False))
        self.server.send(server_frame(OP_CONT, b"\x02\x03", fin=True))
        self.assertEqual(self.client.recv_message(timeout=3), b"\x00\x01\x02\x03")

    def test_continuation_without_open_raises(self):
        self.server.send(server_frame(OP_CONT, b"x", fin=True))
        with self.assertRaises(ProtocolError):
            self.client.recv_message(timeout=3)

    def test_new_data_frame_while_fragment_open_raises(self):
        self.server.send(server_frame(OP_TEXT, b"a", fin=False))
        self.server.send(server_frame(OP_TEXT, b"b", fin=True))
        with self.assertRaises(ProtocolError):
            self.client.recv_message(timeout=3)

    def test_message_size_limit(self):
        client = make_client(timeout=3.0, max_message_size=10)
        server = FakeWsServer(client)
        try:
            server.start()
            server.send(server_frame(OP_TEXT, b"x" * 11))
            with self.assertRaises(FrameTooLarge):
                client.recv_message(timeout=3)
        finally:
            client.close()
            server.close()

    def test_recv_timeout(self):
        with self.assertRaises(WebSocketTimeout):
            self.client.recv_message(timeout=0.2)

    def test_peer_eof_raises_closed(self):
        self.server.server_sock.close()
        with self.assertRaises(WebSocketClosed):
            self.client.recv_message(timeout=3)

    def test_close_sends_close_frame_and_echo(self):
        def echo():
            frames = self.server.read_frames(1)
            self.assertEqual(frames[0].opcode, OP_CLOSE)
            self.server.send(server_frame(OP_CLOSE, frames[0].payload))
        t = threading.Thread(target=echo, daemon=True)
        t.start()
        self.client.close(code=1000)
        t.join(timeout=5)
        self.assertTrue(self.client.closed)

    def test_send_after_close_raises(self):
        self.client.close()
        with self.assertRaises(WebSocketClosed):
            self.client.send_text("x")

    def test_wss_rejected(self):
        with self.assertRaises(ValueError):
            WebSocketClient("wss://example.com/")


if __name__ == "__main__":
    unittest.main()
