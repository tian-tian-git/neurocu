"""纯 Python 标准库实现的 RFC6455 WebSocket 客户端（仅支持 ws://，面向本机 CDP）。

实现要点：
- 握手：随机 16 字节 Sec-WebSocket-Key，校验服务端 Sec-WebSocket-Accept
  （SHA1(key + GUID) 的 base64，RFC6455 §4.1）。
- 帧编解码：FIN/RSV/opcode、7/16/64 位长度、客户端发送必须 mask（RFC6455 §5.3）。
- 接收：增量式 FrameDecoder（可独立单测），分片消息重组，控制帧可插入分片之间。
- 自动回 pong；close() 发送 close 帧并等待回声后优雅关闭。
- 保护：recv 超时、单帧最大字节数、单消息最大字节数、握手响应头大小上限。

坐标系无关；本模块只负责字节流与消息语义。
"""
from __future__ import annotations

import base64
import hashlib
import os
import socket
import struct
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

OP_CONT = 0x0
OP_TEXT = 0x1
OP_BINARY = 0x2
OP_CLOSE = 0x8
OP_PING = 0x9
OP_PONG = 0xA
_DATA_OPCODES = {OP_CONT, OP_TEXT, OP_BINARY}
_VALID_OPCODES = _DATA_OPCODES | {OP_CLOSE, OP_PING, OP_PONG}


class WebSocketError(Exception):
    """本模块所有异常的基类。"""


class HandshakeError(WebSocketError):
    """HTTP Upgrade 握手失败（状态码/Accept 校验不通过等）。"""


class ProtocolError(WebSocketError):
    """对端违反 RFC6455（RSV 非零、非法 opcode、控制帧分片等）。"""


class FrameTooLarge(WebSocketError):
    """帧或消息超过配置的最大字节数（防内存爆）。"""


class WebSocketClosed(WebSocketError):
    """连接已关闭（对端 close、EOF 或本地 close 后再操作）。"""


class WebSocketTimeout(WebSocketError, TimeoutError):
    """recv 等待超时。"""


def compute_accept(key: str) -> str:
    """按 RFC6455 §4.1 计算 Sec-WebSocket-Accept。"""
    digest = hashlib.sha1((key + WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def make_client_key() -> str:
    """随机 16 字节 nonce 的 base64（RFC6455 §4.1 要求）。"""
    return base64.b64encode(os.urandom(16)).decode("ascii")


def mask_payload(mask_key: bytes, payload: bytes) -> bytes:
    """RFC6455 §5.3 掩码算法（异或循环 4 字节 key），用大整数异或加速。"""
    if len(mask_key) != 4:
        raise ValueError("mask_key must be exactly 4 bytes")
    if not payload:
        return b""
    n = len(payload)
    repeated = (mask_key * (n // 4 + 1))[:n]
    xored = int.from_bytes(payload, "big") ^ int.from_bytes(repeated, "big")
    return xored.to_bytes(n, "big")


def encode_frame(opcode: int, payload: bytes = b"", *, fin: bool = True,
                 mask_key: bytes | None = None) -> bytes:
    """编码单个帧。mask_key 非 None 时按客户端要求掩码（§5.3 客户端必须 mask）。"""
    if opcode not in _VALID_OPCODES:
        raise ValueError(f"invalid opcode {opcode}")
    if opcode >= OP_CLOSE:
        if not fin:
            raise ValueError("control frames must not be fragmented")
        if len(payload) > 125:
            raise ValueError("control frame payload must be <= 125 bytes")
    header = bytearray()
    header.append((0x80 if fin else 0x00) | opcode)
    n = len(payload)
    mask_bit = 0x80 if mask_key is not None else 0x00
    if n < 126:
        header.append(mask_bit | n)
    elif n <= 0xFFFF:
        header.append(mask_bit | 126)
        header += struct.pack("!H", n)
    else:
        header.append(mask_bit | 127)
        header += struct.pack("!Q", n)
    if mask_key is not None:
        header += mask_key
        payload = mask_payload(mask_key, payload)
    return bytes(header) + payload


@dataclass(frozen=True)
class Frame:
    """解码后的单帧（payload 已去掩码）。"""
    fin: bool
    opcode: int
    payload: bytes


class FrameDecoder:
    """增量式帧解析器：feed(bytes) -> list[Frame]。

    纯内存、无 IO，可直接用字节流单测。默认按「客户端收服务端帧」校验：
    服务端帧不得带掩码（require_unmasked=True）；测试客户端帧时可设 False，
    此时带掩码帧会被自动去掩码。
    """

    def __init__(self, max_frame_size: int = 16 * 1024 * 1024,
                 require_unmasked: bool = True):
        self.max_frame_size = max_frame_size
        self.require_unmasked = require_unmasked
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[Frame]:
        self._buf += data
        frames: list[Frame] = []
        while True:
            buf = self._buf
            if len(buf) < 2:
                break
            b0, b1 = buf[0], buf[1]
            fin = bool(b0 & 0x80)
            rsv = b0 & 0x70
            opcode = b0 & 0x0F
            masked = bool(b1 & 0x80)
            length = b1 & 0x7F
            offset = 2
            if rsv:
                raise ProtocolError(f"non-zero RSV bits: {rsv:#x}")
            if opcode not in _VALID_OPCODES:
                raise ProtocolError(f"invalid opcode {opcode:#x}")
            if opcode >= OP_CLOSE and (not fin or length > 125):
                raise ProtocolError("control frame must be FIN and <=125 bytes")
            if masked and self.require_unmasked:
                raise ProtocolError("server frames must not be masked")
            if length == 126:
                if len(buf) < offset + 2:
                    break
                length = struct.unpack_from("!H", buf, offset)[0]
                offset += 2
            elif length == 127:
                if len(buf) < offset + 8:
                    break
                length = struct.unpack_from("!Q", buf, offset)[0]
                offset += 8
            if length > self.max_frame_size:
                raise FrameTooLarge(f"frame length {length} > {self.max_frame_size}")
            if masked:
                if len(buf) < offset + 4:
                    break
                mask_key = bytes(buf[offset:offset + 4])
                offset += 4
            if len(buf) < offset + length:
                break
            payload = bytes(buf[offset:offset + length])
            if masked:
                payload = mask_payload(mask_key, payload)
            del self._buf[:offset + length]
            frames.append(Frame(fin=fin, opcode=opcode, payload=payload))
        return frames


class WebSocketClient:
    """ws://127.0.0.1:port/path 客户端（CDP 场景足够，不做 TLS/wss）。"""

    def __init__(self, url: str, timeout: float = 10.0,
                 max_frame_size: int = 16 * 1024 * 1024,
                 max_message_size: int = 64 * 1024 * 1024):
        parts = urlsplit(url)
        if parts.scheme != "ws":
            raise ValueError("only ws:// is supported (CDP is local plaintext)")
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port or 80
        self._path = parts.path or "/"
        if parts.query:
            self._path += "?" + parts.query
        self.timeout = timeout
        self.max_frame_size = max_frame_size
        self.max_message_size = max_message_size
        self._sock: socket.socket | None = None
        self._decoder = FrameDecoder(max_frame_size, require_unmasked=True)
        self._closed = True
        self._close_sent = False
        self._frag_op: int | None = None
        self._frag_buf = bytearray()
        self._messages: list[str | bytes] = []
        self.pings_received = 0
        self.pongs_received = 0

    # ---------------- 连接与握手 ----------------

    def connect(self) -> "WebSocketClient":
        sock = socket.create_connection((self._host, self._port), timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            self._handshake(sock)
        except Exception:
            sock.close()
            raise
        return self

    def _handshake(self, sock: socket.socket) -> None:
        """在已连接的 socket 上完成 Upgrade 握手（测试可注入 socketpair）。"""
        key = make_client_key()
        request = (
            f"GET {self._path} HTTP/1.1\r\n"
            f"Host: {self._host}:{self._port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        )
        sock.sendall(request.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                raise HandshakeError("connection closed during handshake")
            buf += chunk
            if len(buf) > 65536:
                raise HandshakeError("handshake response headers too large")
        head, _, rest = buf.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        status = lines[0]
        if " 101 " not in status + " ":
            raise HandshakeError(f"expected HTTP 101, got: {status!r}")
        headers = {}
        for line in lines[1:]:
            name, _, value = line.partition(":")
            headers[name.strip().lower()] = value.strip()
        if headers.get("upgrade", "").lower() != "websocket":
            raise HandshakeError("missing/invalid Upgrade header")
        expected = compute_accept(key)
        if headers.get("sec-websocket-accept") != expected:
            raise HandshakeError("Sec-WebSocket-Accept mismatch")
        self._sock = sock
        self._closed = False
        if rest:
            self._process_frames(self._decoder.feed(rest))

    # ---------------- 发送 ----------------

    def _send_frame(self, opcode: int, payload: bytes, fin: bool = True) -> None:
        if self._closed or self._sock is None:
            raise WebSocketClosed("socket is closed")
        frame = encode_frame(opcode, payload, fin=fin, mask_key=os.urandom(4))
        try:
            self._sock.sendall(frame)
        except OSError as exc:
            self._closed = True
            raise WebSocketClosed(f"send failed: {exc}") from exc

    def send_text(self, text: str) -> None:
        self._send_frame(OP_TEXT, text.encode("utf-8"))

    def send_binary(self, data: bytes) -> None:
        self._send_frame(OP_BINARY, data)

    def ping(self, payload: bytes = b"") -> None:
        self._send_frame(OP_PING, payload)

    # ---------------- 接收 ----------------

    def _process_frames(self, frames: list[Frame]) -> None:
        for frame in frames:
            op = frame.opcode
            if op == OP_PING:
                self.pings_received += 1
                # 自动回 pong（§5.5.3），携带相同 payload
                self._send_frame(OP_PONG, frame.payload)
            elif op == OP_PONG:
                self.pongs_received += 1
            elif op == OP_CLOSE:
                code = struct.unpack("!H", frame.payload[:2])[0] if len(frame.payload) >= 2 else 1000
                if not self._close_sent:
                    try:
                        self._send_frame(OP_CLOSE, struct.pack("!H", code))
                        self._close_sent = True
                    except WebSocketClosed:
                        pass
                self._closed = True
                try:
                    self._sock.close()
                except OSError:
                    pass
            elif op in (OP_TEXT, OP_BINARY):
                if self._frag_op is not None:
                    raise ProtocolError("new data frame while fragmented message open")
                if len(frame.payload) > self.max_message_size:
                    raise FrameTooLarge("message exceeds max_message_size")
                if frame.fin:
                    self._messages.append(self._to_message(op, frame.payload))
                else:
                    self._frag_op = op
                    self._frag_buf = bytearray(frame.payload)
            elif op == OP_CONT:
                if self._frag_op is None:
                    raise ProtocolError("continuation frame without opening fragment")
                if len(self._frag_buf) + len(frame.payload) > self.max_message_size:
                    raise FrameTooLarge("fragmented message exceeds max_message_size")
                self._frag_buf += frame.payload
                if frame.fin:
                    self._messages.append(self._to_message(self._frag_op, bytes(self._frag_buf)))
                    self._frag_op = None
                    self._frag_buf = bytearray()

    @staticmethod
    def _to_message(op: int, payload: bytes) -> str | bytes:
        return payload.decode("utf-8") if op == OP_TEXT else payload

    def _pump(self, timeout: float | None) -> None:
        """收一段字节并处理；无消息时由 recv_message 循环调用。"""
        if self._closed or self._sock is None:
            raise WebSocketClosed("socket is closed")
        self._sock.settimeout(self.timeout if timeout is None else timeout)
        try:
            data = self._sock.recv(65536)
        except socket.timeout as exc:
            raise WebSocketTimeout("recv timed out") from exc
        except OSError as exc:
            self._closed = True
            raise WebSocketClosed(f"recv failed: {exc}") from exc
        if not data:
            self._closed = True
            raise WebSocketClosed("connection closed by peer (EOF)")
        self._process_frames(self._decoder.feed(data))

    def recv_message(self, timeout: float | None = None) -> str | bytes:
        """阻塞收一条完整消息（自动处理 ping/pong/close 与分片重组）。"""
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self._messages:
            remaining = None
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise WebSocketTimeout("recv_message timed out")
            self._pump(remaining)
        return self._messages.pop(0)

    # ---------------- 关闭 ----------------

    def close(self, code: int = 1000, reason: str = "") -> None:
        """优雅关闭：发 close 帧，短暂等待对端回声，然后关闭 socket。"""
        if self._sock is None:
            self._closed = True
            return
        if not self._closed and not self._close_sent:
            try:
                payload = struct.pack("!H", code) + reason.encode("utf-8")[:123]
                self._send_frame(OP_CLOSE, payload)
                self._close_sent = True
                self._sock.settimeout(1.0)
                try:
                    while not self._closed:
                        self._pump(1.0)
                except (WebSocketClosed, WebSocketTimeout):
                    pass
            except WebSocketError:
                pass
        self._closed = True
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass

    @property
    def closed(self) -> bool:
        return self._closed

    def __enter__(self) -> "WebSocketClient":
        return self.connect()

    def __exit__(self, *exc) -> None:
        self.close()