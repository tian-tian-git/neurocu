"""neurocu.browser_cdp：NeuroCU 浏览器 CDP 直读与三源融合 Grounding 引擎（独立自包含包）。

纯 Python 标准库实现：RFC6455 WebSocket 客户端 + CDP 客户端 + DOM 定位 + 三源投票融合。
坐标系铁律与 NeuroCU contracts 对齐：对外输出屏幕物理像素；DOM 内部为 CSS 视口坐标。
"""
from .ws_client import (
    WebSocketClient, FrameDecoder, Frame, WebSocketError, HandshakeError,
    ProtocolError, FrameTooLarge, WebSocketClosed, WebSocketTimeout,
    compute_accept, make_client_key, mask_payload, encode_frame,
    OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG, OP_CONT,
)
from .cdp_client import CdpClient, CdpSession, CdpError
from .locator import (
    DomCandidate, query_dom_targets, to_screen_point, match_score, normalize_text,
    css_viewport_to_screen_phys, screen_phys_to_css_viewport,
    screenshot_phys_to_css_viewport, css_viewport_to_screenshot_phys,
    css_page_to_viewport, css_viewport_to_page, COORDINATE_SPACE,
)
from .fusion import fuse_grounding, SOURCE_WEIGHTS
from .browser_session import IsolatedTestBrowser, find_browser, snapshot_browser_pids

__version__ = "1.0.0"

__all__ = [
    "WebSocketClient", "FrameDecoder", "Frame", "WebSocketError", "HandshakeError",
    "ProtocolError", "FrameTooLarge", "WebSocketClosed", "WebSocketTimeout",
    "compute_accept", "make_client_key", "mask_payload", "encode_frame",
    "OP_TEXT", "OP_BINARY", "OP_CLOSE", "OP_PING", "OP_PONG", "OP_CONT",
    "CdpClient", "CdpSession", "CdpError",
    "DomCandidate", "query_dom_targets", "to_screen_point", "match_score",
    "normalize_text", "css_viewport_to_screen_phys", "screen_phys_to_css_viewport",
    "screenshot_phys_to_css_viewport", "css_viewport_to_screenshot_phys",
    "css_page_to_viewport", "css_viewport_to_page", "COORDINATE_SPACE",
    "fuse_grounding", "SOURCE_WEIGHTS",
    "IsolatedTestBrowser", "find_browser", "snapshot_browser_pids",
]