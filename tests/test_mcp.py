"""MCP 客户端（FR-1007）测试：配置校验、协议归一、stdio / Streamable HTTP 传输。

不引第三方 MCP SDK，因此这里用**真实子进程**（一个几十行的假 MCP 服务器脚本）验证
stdio 握手与调用，用 ``httpx.MockTransport`` 验证 Streamable HTTP（JSON 与 SSE 两种响应）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.infra.mcp.client import McpConnection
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
    normalize_tool_result,
    parse_tools,
    result_of,
)

# --------------------------------------------------------------------------- #
# 假 MCP 服务器（stdio）
# --------------------------------------------------------------------------- #

FAKE_STDIO_SERVER = '''
import json, sys, time

# MCP 的 stdio 传输规定消息是 UTF-8；Windows 上 Python 的子进程管道默认是本地代码页
sys.stdin.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")

def send(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\\n")
    sys.stdout.flush()

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    message = json.loads(line)
    method = message.get("method")
    request_id = message.get("id")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": request_id,
              "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}},
                         "serverInfo": {"name": "fake", "version": "1.0"}}})
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info"}})
        send({"jsonrpc": "2.0", "id": request_id,
              "result": {"tools": [
                  {"name": "echo", "description": "回显输入", "inputSchema": {
                      "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
                  {"name": "fail", "description": "总是失败", "inputSchema": {"type": "object"}},
              ]}})
    elif method == "tools/call":
        name = message["params"]["name"]
        args = message["params"].get("arguments") or {}
        if name == "echo":
            send({"jsonrpc": "2.0", "id": request_id,
                  "result": {"content": [{"type": "text", "text": "ECHO:" + str(args.get("text", ""))}]}})
        elif name == "fail":
            send({"jsonrpc": "2.0", "id": request_id,
                  "result": {"content": [{"type": "text", "text": "炸了"}], "isError": True}})
        elif name == "hang":
            time.sleep(10)
        else:
            send({"jsonrpc": "2.0", "id": request_id,
                  "error": {"code": -32602, "message": "Unknown tool"}})
'''


@pytest.fixture
def stdio_server(tmp_path: Path) -> Path:
    script = tmp_path / "fake_mcp_server.py"
    script.write_text(FAKE_STDIO_SERVER, encoding="utf-8")
    return script


def stdio_config(script: Path, *, timeout: int = 10) -> McpServerConfig:
    return McpServerConfig(
        name="fake",
        transport=TRANSPORT_STDIO,
        command=sys.executable,
        args=("-u", str(script)),
        timeout_seconds=timeout,
    )


# --------------------------------------------------------------------------- #
# 配置解析
# --------------------------------------------------------------------------- #


def test_parse_returns_empty_for_blank_text() -> None:
    assert parse_mcp_servers("") == []
    assert parse_mcp_servers("   ") == []


def test_parse_stdio_and_http_servers() -> None:
    raw = json.dumps(
        [
            {
                "name": "fs",
                "transport": "stdio",
                "command": "npx",
                "args": ["-y", "server-filesystem", "D:/notes"],
                "env": {"NODE_ENV": "production"},
                "timeout_seconds": 12,
                "enabled": False,
            },
            {
                "name": "remote",
                "transport": "http",
                "url": "http://127.0.0.1:3001/mcp",
                "headers": {"Authorization": "Bearer abc"},
            },
        ],
        ensure_ascii=False,
    )

    servers = parse_mcp_servers(raw)

    assert [item.name for item in servers] == ["fs", "remote"]
    assert servers[0].transport == TRANSPORT_STDIO
    assert servers[0].args == ("-y", "server-filesystem", "D:/notes")
    assert servers[0].env == {"NODE_ENV": "production"}
    assert servers[0].timeout_seconds == 12
    assert servers[0].enabled is False
    assert servers[1].transport == TRANSPORT_HTTP
    assert servers[1].url == "http://127.0.0.1:3001/mcp"
    assert servers[1].headers == {"Authorization": "Bearer abc"}
    assert servers[1].timeout_seconds == DEFAULT_TIMEOUT_SECONDS
    assert servers[1].enabled is True
    # 指纹随连接字段变化，不随 enabled 变化（停用不用重建连接）
    assert servers[1].signature() == parse_mcp_servers(raw)[1].signature()


def test_transport_defaults_to_stdio() -> None:
    servers = parse_mcp_servers(json.dumps([{"name": "fs", "command": "python"}]))
    assert servers[0].transport == TRANSPORT_STDIO


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("[", "不是合法的 JSON"),
        ('{"name": "fs"}', "必须是 JSON 数组"),
        ("[123]", "必须是 JSON 对象"),
        ('[{"name": "has space", "command": "x"}]', "name 只能由字母"),
        (
            '[{"name": "a", "command": "x"}, {"name": "a", "command": "y"}]',
            "名称重复",
        ),
        ('[{"name": "a", "transport": "websocket", "command": "x"}]', "transport 只能是"),
        ('[{"name": "a", "transport": "stdio"}]', "必须填写 command"),
        ('[{"name": "a", "transport": "http", "url": "ftp://host/mcp"}]', "http:// 或 https://"),
        ('[{"name": "a", "transport": "http", "url": "http://user:pass@host/mcp"}]', "不能带账号或密码"),
        ('[{"name": "a", "transport": "http", "url": "http:///mcp"}]', "缺少主机名"),
        ('[{"name": "a", "command": "x", "args": [1]}]', "args 每一项都必须是字符串"),
        ('[{"name": "a", "command": "x", "timeout_seconds": 0}]', "timeout_seconds"),
        ('[{"name": "a", "command": "x", "timeout_seconds": 301}]', "timeout_seconds"),
        ('[{"name": "a", "command": "x", "enabled": "yes"}]', "enabled 必须是 true 或 false"),
        ('[{"name": "a", "transport": "http", "url": "http://host/mcp", "headers": {"X": "a\\nb"}}]', "不能包含换行"),
    ],
)
def test_invalid_config_is_rejected_with_reason(raw: str, expected: str) -> None:
    with pytest.raises(McpConfigError) as excinfo:
        parse_mcp_servers(raw)
    assert expected in str(excinfo.value)


def test_too_many_servers_is_rejected() -> None:
    raw = json.dumps([{"name": f"s{i}", "command": "x"} for i in range(11)])
    with pytest.raises(McpConfigError) as excinfo:
        parse_mcp_servers(raw)
    assert "最多配置 10 个" in str(excinfo.value)


# --------------------------------------------------------------------------- #
# 协议归一
# --------------------------------------------------------------------------- #


def test_normalize_joins_text_blocks_and_flags_error() -> None:
    text, is_error = normalize_tool_result(
        {
            "content": [
                {"type": "text", "text": "  第一段  "},
                {"type": "text", "text": "第二段"},
            ]
        }
    )
    assert text == "第一段\n第二段"
    assert is_error is False

    text, is_error = normalize_tool_result(
        {"content": [{"type": "text", "text": "出错了"}], "isError": True}
    )
    assert text == "出错了"
    assert is_error is True


def test_normalize_describes_non_text_blocks_instead_of_silently_dropping() -> None:
    text, _ = normalize_tool_result(
        {
            "content": [
                {"type": "image", "mimeType": "image/png", "data": "abcd"},
                {"type": "resource", "resource": {"uri": "file:///a.txt", "text": "资源正文"}},
                {"type": "resource_link", "uri": "https://example.com/x", "name": "示例"},
            ]
        }
    )
    assert "[图片：image/png，4 字节（未展开）]" in text
    assert "[资源 file:///a.txt]\n资源正文" in text
    assert "[链接：示例](https://example.com/x)" in text


def test_normalize_falls_back_to_structured_or_placeholder() -> None:
    text, _ = normalize_tool_result({"content": [], "structuredContent": {"answer": 42}})
    assert text == '{"answer": 42}'

    text, _ = normalize_tool_result({"content": []})
    assert "没有返回内容" in text


def test_normalize_truncates_long_result() -> None:
    text, _ = normalize_tool_result({"content": [{"type": "text", "text": "字" * (MAX_TOOL_TEXT_CHARS + 50)}]})
    assert text.startswith("字" * 10)
    assert f"仅保留前 {MAX_TOOL_TEXT_CHARS} 字" in text
    assert len(text) < MAX_TOOL_TEXT_CHARS + 40


def test_parse_tools_defaults_schema_and_cursor() -> None:
    tools, cursor = parse_tools(
        {
            "tools": [
                {"name": " a ", "description": "说明"},
                {"name": ""},
                {"name": "b", "inputSchema": {"type": "object", "properties": {"x": {"type": "string"}}}},
            ],
            "nextCursor": "p2",
        }
    )
    assert [tool.name for tool in tools] == ["a", "b"]
    assert tools[0].parameters == {"type": "object"}
    assert tools[1].parameters["properties"]["x"] == {"type": "string"}
    assert cursor == "p2"


def test_result_of_turns_error_into_mcp_error() -> None:
    with pytest.raises(McpError) as excinfo:
        result_of({"jsonrpc": "2.0", "id": 1, "error": {"code": -32602, "message": "Unknown tool"}})
    assert "Unknown tool" in str(excinfo.value)
    assert "-32602" in str(excinfo.value)


# --------------------------------------------------------------------------- #
# stdio 传输（真实子进程）
# --------------------------------------------------------------------------- #


async def test_stdio_initialize_list_and_call(stdio_server: Path) -> None:
    connection = McpConnection(stdio_config(stdio_server))
    try:
        tools = await connection.list_tools()
        assert [tool.name for tool in tools] == ["echo", "fail"]

        text, is_error = await connection.call_tool("echo", {"text": "你好"})
        assert text == "ECHO:你好"
        assert is_error is False

        text, is_error = await connection.call_tool("fail", {})
        assert text == "炸了"
        assert is_error is True
    finally:
        await connection.aclose()


async def test_stdio_unknown_tool_returns_protocol_error(stdio_server: Path) -> None:
    connection = McpConnection(stdio_config(stdio_server))
    try:
        with pytest.raises(McpError) as excinfo:
            await connection.call_tool("nope", {})
        assert "Unknown tool" in str(excinfo.value)
    finally:
        await connection.aclose()


async def test_stdio_timeout_restarts_the_process(stdio_server: Path) -> None:
    connection = McpConnection(stdio_config(stdio_server, timeout=1))
    try:
        with pytest.raises(McpError) as excinfo:
            await connection.call_tool("hang", {})
        assert "超时" in str(excinfo.value)

        # 超时后连接被丢弃，下一次调用重新拉起进程并重新握手
        tools = await connection.list_tools()
        assert [tool.name for tool in tools] == ["echo", "fail"]
    finally:
        await connection.aclose()


async def test_stdio_missing_command_reports_config_problem() -> None:
    broken = McpServerConfig(
        name="broken", transport=TRANSPORT_STDIO, command="welearn-definitely-missing-binary"
    )
    connection = McpConnection(broken)
    try:
        with pytest.raises(McpError) as excinfo:
            await connection.list_tools()
        assert "无法启动外部工具「broken」" in str(excinfo.value)
    finally:
        await connection.aclose()


async def test_stdio_process_exit_is_reported(tmp_path: Path) -> None:
    script = tmp_path / "exit_now.py"
    script.write_text("import sys\nsys.exit(1)\n", encoding="utf-8")
    connection = McpConnection(stdio_config(script, timeout=5))
    try:
        with pytest.raises(McpError) as excinfo:
            await connection.list_tools()
        message = str(excinfo.value)
        assert "「fake」" in message
        assert any(word in message for word in ("退出", "断开", "缺少 result"))
    finally:
        await connection.aclose()


# --------------------------------------------------------------------------- #
# Streamable HTTP（MockTransport）
# --------------------------------------------------------------------------- #


def http_config(**overrides: Any) -> McpServerConfig:
    values: dict[str, Any] = {
        "name": "remote",
        "transport": TRANSPORT_HTTP,
        "url": "http://127.0.0.1:3999/mcp",
        "headers": {"Authorization": "Bearer token-abc"},
        "timeout_seconds": 5,
    }
    values.update(overrides)
    return McpServerConfig(**values)


def json_response(payload: dict[str, Any], *, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "application/json", **(headers or {})}, json=payload)


def sse_response(*messages: dict[str, Any]) -> httpx.Response:
    body = ""
    for message in messages:
        body += f"event: message\ndata: {json.dumps(message, ensure_ascii=False)}\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode("utf-8"))


async def test_http_initialize_session_header_and_sse_tools_list() -> None:
    seen: list[tuple[str, str | None, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append((payload.get("method", ""), request.headers.get("mcp-session-id"), dict(request.headers)))
        method = payload.get("method")
        if method == "initialize":
            return json_response(
                {"jsonrpc": "2.0", "id": payload["id"], "result": {"protocolVersion": "2025-03-26"}},
                headers={"Mcp-Session-Id": "sess-1"},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            return sse_response(
                {"jsonrpc": "2.0", "method": "notifications/progress", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"tools": [{"name": "search", "description": "搜索"}]},
                },
            )
        raise AssertionError(f"unexpected method {method}")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        connection = McpConnection(http_config(), http_client=client)
        tools = await connection.list_tools()
        await connection.aclose()

    assert [tool.name for tool in tools] == ["search"]
    assert [item[0] for item in seen] == ["initialize", "notifications/initialized", "tools/list"]
    # 会话 id 只出现在握手之后的请求上；自定义 headers 每次都要带上
    assert seen[0][1] is None
    assert seen[1][1] == "sess-1"
    assert seen[2][1] == "sess-1"
    assert seen[2][2].get("authorization") == "Bearer token-abc"
    assert "text/event-stream" in seen[2][2].get("accept", "")
    # 握手后的工具请求携带 JSON-RPC 2.0 信封
    assert seen[2][2]["content-type"] == "application/json"


async def test_http_call_tool_returns_normalized_result() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        method = payload.get("method")
        if method == "initialize":
            return json_response({"jsonrpc": "2.0", "id": payload["id"], "result": {}})
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/call":
            assert payload["params"] == {"name": "echo", "arguments": {"text": "hi"}}
            return json_response(
                {
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"content": [{"type": "text", "text": "HTTP:hi"}]},
                }
            )
        raise AssertionError(method)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        connection = McpConnection(http_config(), http_client=client)
        text, is_error = await connection.call_tool("echo", {"text": "hi"})
        await connection.aclose()

    assert (text, is_error) == ("HTTP:hi", False)


async def test_http_session_expired_reinitializes_once() -> None:
    state = {"initialize": 0, "tools_list": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        method = payload.get("method")
        if method == "initialize":
            state["initialize"] += 1
            return json_response(
                {"jsonrpc": "2.0", "id": payload["id"], "result": {}},
                headers={"Mcp-Session-Id": f"sess-{state['initialize']}"},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            state["tools_list"] += 1
            if state["tools_list"] == 1:
                return httpx.Response(404, json={"detail": "session not found"})
            return json_response(
                {"jsonrpc": "2.0", "id": payload["id"], "result": {"tools": [{"name": "t"}]}}
            )
        raise AssertionError(method)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        connection = McpConnection(http_config(), http_client=client)
        tools = await connection.list_tools()
        await connection.aclose()

    assert [tool.name for tool in tools] == ["t"]
    assert state == {"initialize": 2, "tools_list": 2}


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, "鉴权失败"),
        (403, "鉴权失败"),
        (500, "暂时不可用"),
        (400, "拒绝了请求"),
    ],
)
async def test_http_error_statuses_become_actionable_messages(status: int, expected: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload.get("method") == "initialize":
            return httpx.Response(status, json={"detail": "nope"})
        raise AssertionError(payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        connection = McpConnection(http_config(), http_client=client)
        with pytest.raises(McpError) as excinfo:
            await connection.list_tools()
        await connection.aclose()

    assert expected in str(excinfo.value)
    assert "token-abc" not in str(excinfo.value)  # 不在错误里回显 headers


async def test_http_initialize_404_means_wrong_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "no such path"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        connection = McpConnection(http_config(), http_client=client)
        with pytest.raises(McpError) as excinfo:
            await connection.list_tools()
        await connection.aclose()

    assert "地址不存在" in str(excinfo.value)


async def test_http_connection_error_is_reported_without_raising() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        connection = McpConnection(http_config(), http_client=client)
        with pytest.raises(McpError) as excinfo:
            await connection.list_tools()
        await connection.aclose()

    assert "无法连接外部工具「remote」" in str(excinfo.value)


async def test_http_tools_list_paginates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        method = payload.get("method")
        if method == "initialize":
            return json_response({"jsonrpc": "2.0", "id": payload["id"], "result": {}})
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            cursor = (payload.get("params") or {}).get("cursor")
            if not cursor:
                return json_response(
                    {"jsonrpc": "2.0", "id": payload["id"], "result": {"tools": [{"name": "a"}], "nextCursor": "p2"}}
                )
            return json_response(
                {"jsonrpc": "2.0", "id": payload["id"], "result": {"tools": [{"name": "b"}]}}
            )
        raise AssertionError(method)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        connection = McpConnection(http_config(), http_client=client)
        tools = await connection.list_tools()
        await connection.aclose()

    assert [tool.name for tool in tools] == ["a", "b"]
