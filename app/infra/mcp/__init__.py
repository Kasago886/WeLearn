"""MCP 客户端基础设施（FR-1007）：配置解析、JSON-RPC 协议与 stdio / HTTP 传输。"""

from app.infra.mcp.client import McpConnection, McpConnector
from app.infra.mcp.config import (
    DEFAULT_TIMEOUT_SECONDS,
    TRANSPORT_HTTP,
    TRANSPORT_STDIO,
    McpConfigError,
    McpServerConfig,
    parse_mcp_servers,
)
from app.infra.mcp.protocol import (
    MAX_TOOL_TEXT_CHARS,
    McpError,
    RemoteTool,
    normalize_tool_result,
    parse_tools,
)

__all__ = [
    "DEFAULT_TIMEOUT_SECONDS",
    "MAX_TOOL_TEXT_CHARS",
    "TRANSPORT_HTTP",
    "TRANSPORT_STDIO",
    "McpConfigError",
    "McpConnection",
    "McpConnector",
    "McpError",
    "McpServerConfig",
    "RemoteTool",
    "normalize_tool_result",
    "parse_mcp_servers",
    "parse_tools",
]
