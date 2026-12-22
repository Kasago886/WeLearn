"""MCP 服务器配置（FR-1007）：把设置里的 JSON 文本解析成可连接的配置。

配置存在 ``app_settings.mcp_servers``（一段 JSON 数组文本），每项一个服务器::

    [
      {"name": "fs", "transport": "stdio", "command": "npx",
       "args": ["-y", "@modelcontextprotocol/server-filesystem", "D:/notes"],
       "env": {"KEY": "value"}, "timeout_seconds": 30, "enabled": true},
      {"name": "remote", "transport": "http", "url": "http://127.0.0.1:3001/mcp",
       "headers": {"Authorization": "Bearer ..."}, "enabled": true}
    ]

校验原则：**配置错了要立刻告诉用户错在哪**，而不是等教学时才发现服务器连不上。
因此逐项校验并给出中文原因；任何一项不合法就拒绝整份配置（保存时 422），
避免"保存成功但一半服务器其实是废的"。

安全边界（与 MCP 客户端一致）：stdio 只执行用户自己填的 command；http 只连用户填的
URL，且不允许带账号密码、不允许跟随跳转（见 client）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

DEFAULT_TIMEOUT_SECONDS = 30
MIN_TIMEOUT_SECONDS = 1
MAX_TIMEOUT_SECONDS = 300
MAX_SERVERS = 10
MAX_ARGS = 32
MAX_ARG_CHARS = 512
MAX_COMMAND_CHARS = 200
MAX_ENV_ITEMS = 32
MAX_ENV_VALUE_CHARS = 2000
MAX_HEADERS = 32
MAX_HEADER_VALUE_CHARS = 4000
MAX_URL_LENGTH = 2048

TRANSPORT_STDIO = "stdio"
TRANSPORT_HTTP = "http"
SUPPORTED_TRANSPORTS = (TRANSPORT_STDIO, TRANSPORT_HTTP)

_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,24}$")


class McpConfigError(ValueError):
    """MCP 配置不合法，消息面向用户。"""


@dataclass(frozen=True)
class McpServerConfig:
    """一个 MCP 服务器的连接配置（来自设置页的 JSON）。"""

    name: str
    transport: str = TRANSPORT_STDIO
    command: str = ""
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    enabled: bool = True

    def signature(self) -> str:
        """连接配置的指纹：设置里改了任意连接字段就重建连接（不含 enabled）。"""
        return json.dumps(
            {
                "transport": self.transport,
                "command": self.command,
                "args": list(self.args),
                "env": self.env,
                "url": self.url,
                "headers": self.headers,
                "timeout_seconds": self.timeout_seconds,
            },
            ensure_ascii=False,
            sort_keys=True,
        )


def parse_mcp_servers(raw: str) -> list[McpServerConfig]:
    """解析设置里的 JSON 文本；空文本视为"没有外部工具"。"""
    text = (raw or "").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise McpConfigError(
            f"MCP 服务器配置不是合法的 JSON：{exc.msg}（第 {exc.lineno} 行第 {exc.colno} 列）"
        ) from exc
    if not isinstance(data, list):
        raise McpConfigError('MCP 服务器配置必须是 JSON 数组，形如 [{"name": "fs", "command": "npx", "args": []}]。')
    if len(data) > MAX_SERVERS:
        raise McpConfigError(f"MCP 服务器最多配置 {MAX_SERVERS} 个。")

    servers: list[McpServerConfig] = []
    seen: set[str] = set()
    for index, item in enumerate(data, start=1):
        servers.append(_parse_server(item, index, seen))
    return servers


def _parse_server(item: Any, index: int, seen: set[str]) -> McpServerConfig:
    if not isinstance(item, dict):
        raise McpConfigError(f"第 {index} 个 MCP 服务器必须是 JSON 对象。")

    raw_name = item.get("name")
    if not isinstance(raw_name, str) or not _NAME_PATTERN.fullmatch(raw_name.strip()):
        raise McpConfigError(f"第 {index} 个 MCP 服务器的 name 只能由字母、数字、下划线和短横线组成（1~24 个字符）。")
    name = raw_name.strip()
    if name in seen:
        raise McpConfigError(f"MCP 服务器名称重复：{name}。")
    seen.add(name)

    transport = item.get("transport", TRANSPORT_STDIO)
    if not isinstance(transport, str) or transport not in SUPPORTED_TRANSPORTS:
        raise McpConfigError(f"MCP 服务器「{name}」的 transport 只能是 stdio 或 http。")

    timeout = item.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, int)
        or not MIN_TIMEOUT_SECONDS <= timeout <= MAX_TIMEOUT_SECONDS
    ):
        raise McpConfigError(
            f"MCP 服务器「{name}」的 timeout_seconds 必须是 "
            f"{MIN_TIMEOUT_SECONDS}~{MAX_TIMEOUT_SECONDS} 之间的整数。"
        )

    enabled = item.get("enabled", True)
    if not isinstance(enabled, bool):
        raise McpConfigError(f"MCP 服务器「{name}」的 enabled 必须是 true 或 false。")

    if transport == TRANSPORT_HTTP:
        url = _parse_url(item.get("url"), name)
        headers = _parse_string_map(
            item.get("headers"), f"MCP 服务器「{name}」的 headers", MAX_HEADERS, MAX_HEADER_VALUE_CHARS
        )
        _reject_newlines(headers, f"MCP 服务器「{name}」的 headers")
        return McpServerConfig(
            name=name,
            transport=transport,
            url=url,
            headers=headers,
            timeout_seconds=timeout,
            enabled=enabled,
        )

    raw_command = item.get("command")
    if not isinstance(raw_command, str) or not raw_command.strip():
        raise McpConfigError(f"MCP 服务器「{name}」使用 stdio 时必须填写 command（要启动的程序）。")
    command = raw_command.strip()
    if len(command) > MAX_COMMAND_CHARS:
        raise McpConfigError(f"MCP 服务器「{name}」的 command 太长（最多 {MAX_COMMAND_CHARS} 个字符）。")

    args = _parse_args(item.get("args"), name)
    env = _parse_string_map(item.get("env"), f"MCP 服务器「{name}」的 env", MAX_ENV_ITEMS, MAX_ENV_VALUE_CHARS)
    return McpServerConfig(
        name=name,
        transport=transport,
        command=command,
        args=args,
        env=env,
        timeout_seconds=timeout,
        enabled=enabled,
    )


def _parse_url(raw: Any, name: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise McpConfigError(f"MCP 服务器「{name}」使用 http 时必须填写 url。")
    value = raw.strip()
    if len(value) > MAX_URL_LENGTH:
        raise McpConfigError(f"MCP 服务器「{name}」的 url 太长（最多 {MAX_URL_LENGTH} 个字符）。")
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"}:
        raise McpConfigError(f"MCP 服务器「{name}」的 url 必须以 http:// 或 https:// 开头。")
    if not parsed.hostname:
        raise McpConfigError(f"MCP 服务器「{name}」的 url 缺少主机名。")
    if parsed.username or parsed.password:
        raise McpConfigError(f"MCP 服务器「{name}」的 url 不能带账号或密码，鉴权信息请写进 headers。")
    return value


def _parse_args(raw: Any, name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or len(raw) > MAX_ARGS:
        raise McpConfigError(f"MCP 服务器「{name}」的 args 必须是字符串数组（最多 {MAX_ARGS} 项）。")
    args: list[str] = []
    for item in raw:
        if not isinstance(item, str) or len(item) > MAX_ARG_CHARS:
            raise McpConfigError(
                f"MCP 服务器「{name}」的 args 每一项都必须是字符串（最多 {MAX_ARG_CHARS} 个字符）。"
            )
        args.append(item)
    return tuple(args)


def _parse_string_map(raw: Any, label: str, max_items: int, max_value_chars: int) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict) or len(raw) > max_items:
        raise McpConfigError(f"{label} 必须是字符串键值对对象（最多 {max_items} 项）。")
    result: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip() or len(key) > 100:
            raise McpConfigError(f"{label} 的键必须是非空字符串（最多 100 个字符）。")
        if not isinstance(value, str) or len(value) > max_value_chars:
            raise McpConfigError(f"{label} 的值必须是字符串（最多 {max_value_chars} 个字符）。")
        result[key] = value
    return result


def _reject_newlines(mapping: dict[str, str], label: str) -> None:
    for key, value in mapping.items():
        if "\r" in key or "\n" in key or "\r" in value or "\n" in value:
            raise McpConfigError(f"{label} 的键与值都不能包含换行。")
