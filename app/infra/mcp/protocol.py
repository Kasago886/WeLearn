"""MCP 协议最小组件（FR-1007）：JSON-RPC 信封、工具解析、结果归一与截断。

只实现本项目用到的三种方法（``initialize`` / ``tools/list`` / ``tools/call``）。
协议本身是 JSON-RPC 2.0，自实现换来的是依赖面小、行为可控，不必跟随第三方 SDK 的版本节奏。

**截断是硬要求**：MCP 工具可能返回整篇文档，原样塞进上下文会挤爆 token 预算甚至触发
上下文超限，因此所有工具结果在进入模型之前都按 :data:`MAX_TOOL_TEXT_CHARS` 截断并注明。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

JSONRPC_VERSION = "2.0"
PROTOCOL_VERSION = "2025-03-26"
CLIENT_INFO = {"name": "WeLearn", "version": "0.1.0"}

MAX_TOOL_TEXT_CHARS = 4000
MAX_TOOL_DESCRIPTION_CHARS = 500


class McpError(RuntimeError):
    """MCP 调用失败。消息面向用户（也会作为工具结果回给模型），不含敏感配置。"""


def initialize_params() -> dict[str, Any]:
    return {
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": dict(CLIENT_INFO),
    }


def request_payload(request_id: int, method: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "id": request_id, "method": method}
    if params is not None:
        payload["params"] = dict(params)
    return payload


def notification_payload(method: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "method": method}
    if params is not None:
        payload["params"] = dict(params)
    return payload


def encode_line(payload: Mapping[str, Any]) -> bytes:
    """stdio 传输的一帧：一行一个 JSON（协议规定消息内不得含换行）。"""
    return (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def decode_message(raw: str) -> dict[str, Any] | None:
    """解析一条 JSON-RPC 消息；不是 JSON 对象（比如子进程打到 stdout 的日志）返回 None。"""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def result_of(message: Mapping[str, Any]) -> Any:
    """取 JSON-RPC 响应的 result；错误响应转成 :class:`McpError`。"""
    error = message.get("error")
    if isinstance(error, Mapping):
        text = str(error.get("message") or "").strip() or "未知错误"
        code = error.get("code")
        detail = f"{text}（代码 {code}）" if code is not None else text
        raise McpError(f"外部工具服务返回错误：{detail}")
    if "result" not in message:
        raise McpError("外部工具服务返回的消息缺少 result。")
    return message["result"]


@dataclass(frozen=True)
class RemoteTool:
    """MCP 服务器声明的工具（``tools/list`` 的一项）。"""

    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)


def parse_tools(result: Any) -> tuple[list[RemoteTool], str | None]:
    """解析 ``tools/list`` 的结果，返回 (工具列表, 下一页 cursor)。"""
    if not isinstance(result, Mapping):
        raise McpError("tools/list 的结果不是 JSON 对象。")
    raw = result.get("tools")
    if not isinstance(raw, list):
        raise McpError("tools/list 的结果缺少 tools 数组。")
    tools: list[RemoteTool] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        schema = item.get("inputSchema")
        parameters = dict(schema) if isinstance(schema, Mapping) else {}
        parameters.setdefault("type", "object")
        description = item.get("description")
        tools.append(
            RemoteTool(
                name=name.strip(),
                description=description if isinstance(description, str) else "",
                parameters=parameters,
            )
        )
    cursor = result.get("nextCursor")
    next_cursor = cursor if isinstance(cursor, str) and cursor else None
    return tools, next_cursor


def normalize_tool_result(result: Any, *, limit: int = MAX_TOOL_TEXT_CHARS) -> tuple[str, bool]:
    """把 ``tools/call`` 的结果转成（文本, 是否错误）。

    MCP 的结果是内容块数组（text / image / resource / resource_link …）。模型只能读文本，
    因此非文本块转成可读占位说明——不提一句"这里有张图"，模型会以为调用没结果。
    """
    if not isinstance(result, Mapping):
        return _truncate(str(result), limit), False

    is_error = bool(result.get("isError"))
    parts: list[str] = []
    content = result.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, Mapping):
                continue
            kind = item.get("type")
            if kind == "text":
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
            elif kind == "resource":
                resource = item.get("resource")
                if isinstance(resource, Mapping):
                    uri = str(resource.get("uri") or "")
                    text = resource.get("text")
                    if isinstance(text, str) and text.strip():
                        parts.append(f"[资源 {uri}]\n{text.strip()}" if uri else text.strip())
                    elif uri:
                        parts.append(f"[资源 {uri}：二进制内容未展开]")
            elif kind == "resource_link":
                uri = str(item.get("uri") or "")
                name = str(item.get("name") or "")
                parts.append(f"[链接：{name or uri}]({uri})" if uri else f"[链接：{name}]")
            elif kind in {"image", "audio"}:
                size = len(str(item.get("data") or ""))
                mime = str(item.get("mimeType") or "")
                label = "图片" if kind == "image" else "音频"
                parts.append(f"[{label}：{mime or '未知类型'}，{size} 字节（未展开）]")

    if not parts:
        structured = result.get("structuredContent")
        if structured is not None:
            parts.append(json.dumps(structured, ensure_ascii=False))
        elif is_error:
            parts.append("（工具返回错误但没有说明原因）")
        else:
            parts.append("（工具没有返回内容）")

    return _truncate("\n".join(parts), limit), is_error


def truncate_description(text: str, *, limit: int = MAX_TOOL_DESCRIPTION_CHARS) -> str:
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= limit:
        return collapsed
    return f"{collapsed[:limit]}…"


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n……（结果过长，已截断，仅保留前 {limit} 字）"
