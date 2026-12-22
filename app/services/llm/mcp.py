"""MCP 外部工具（FR-1007~FR-1010）：把 MCP 服务器的工具接进教学用的工具注册表。

分工：

- ``app/infra/mcp`` 负责协议与传输（一个连接会说 JSON-RPC）；
- 本模块负责按设置挑服务器、缓存工具清单、把 MCP 工具映射成 :class:`ToolSpec`、
  把结果截断，以及给设置页做连通性探测。

三条边界：

1. **外部工具挂了不能拖垮教学**：任何服务器出错只跳过它的工具并记日志，本轮教学照常进行；
2. **工具结果进上下文前按字符上限截断**（见 ``app.infra.mcp.protocol.MAX_TOOL_TEXT_CHARS``）：
   MCP 工具可能返回整篇文档，不截断会把上下文挤爆；
3. **工具名加前缀** ``mcp__<server>__<tool>``：避免与内置工具撞名，也让模型和用户都看得出
   这个工具来自哪个服务器（"来源"在界面上要说得清）。
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.infra.llm.client import shared_ssl_context
from app.infra.logging.queue_logger import CHANNEL_APP, get_logger
from app.infra.mcp import (
    TRANSPORT_HTTP,
    McpConfigError,
    McpConnection,
    McpConnector,
    McpError,
    McpServerConfig,
    RemoteTool,
    parse_mcp_servers,
)
from app.infra.mcp.protocol import MAX_TOOL_DESCRIPTION_CHARS, truncate_description
from app.infra.settings import AppSettings
from app.services.llm.tools import TOOL_SOURCE_MCP, ToolSpec

TOOL_NAME_LIMIT = 64
"""OpenAI 兼容接口对函数名长度的限制。"""

TOOLS_TTL_SECONDS = 300.0
"""工具清单缓存时长：每个教学回合都去 ``tools/list`` 一次太浪费，且数组顺序会抖（破坏缓存前缀）。"""


def mcp_tool_alias(server: str, tool: str) -> str:
    """MCP 工具在请求体里的名字：``mcp__<server>__<tool>``，超长时加 8 位短哈希。"""
    raw = f"mcp__{server}__{tool}"
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", raw)
    if len(cleaned) <= TOOL_NAME_LIMIT:
        return cleaned
    digest = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:8]
    return f"{cleaned[: TOOL_NAME_LIMIT - 9]}_{digest}"


@dataclass(frozen=True)
class McpTool:
    """一个可下发给模型的 MCP 工具。"""

    server: str
    remote_name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)

    @property
    def alias(self) -> str:
        return mcp_tool_alias(self.server, self.remote_name)


@dataclass(frozen=True)
class McpProbeTool:
    """连通性探测里列出的单个工具（给设置页看清单）。"""

    name: str
    tool: str
    description: str


@dataclass(frozen=True)
class McpTestResult:
    """一个 MCP 服务器的连通性探测结果。"""

    name: str
    transport: str
    enabled: bool
    ok: bool
    message: str
    latency_ms: int
    tools: tuple[McpProbeTool, ...] = ()


@dataclass
class _Slot:
    """一个服务器的活连接与其工具清单缓存。"""

    signature: str
    connection: McpConnector
    tools: tuple[McpTool, ...] = ()
    listed_at: float = 0.0


class McpToolService:
    """按设置管理 MCP 连接、发现工具并执行调用。"""

    def __init__(
        self,
        settings_provider: Callable[[], AppSettings],
        *,
        http_client: httpx.AsyncClient | None = None,
        connection_factory: Callable[[McpServerConfig], McpConnector] | None = None,
    ) -> None:
        self._settings = settings_provider
        self._http = http_client
        self._owns_http = http_client is None
        self._connection_factory = connection_factory
        self._slots: dict[str, _Slot] = {}
        self._lock = asyncio.Lock()
        self._log = get_logger(CHANNEL_APP)

    # ------------------------------------------------------------------ #
    # 工具清单（教学用）
    # ------------------------------------------------------------------ #

    async def specs(self) -> list[ToolSpec]:
        """当前启用的服务器提供的工具（映射成 ToolSpec）。

        单个服务器连不上只跳过它：外部工具是增强能力，不该让整轮教学失败。
        返回前按工具名排序——同一个数组顺序每轮一致，才不会破坏缓存前缀（FR-720）。
        """
        servers = self._servers()
        active = {server.name for server in servers if server.enabled}
        specs: list[ToolSpec] = []
        async with self._lock:
            await self._prune(active)
            for server in servers:
                if not server.enabled:
                    continue
                try:
                    tools = await self._tools_of(server)
                except McpError as exc:
                    self._log.warning(f"MCP 服务器不可用，已跳过 name={server.name} 原因={exc}")
                    continue
                except Exception as exc:
                    self._log.warning(f"MCP 服务器异常，已跳过 name={server.name} {type(exc).__name__}: {exc}")
                    continue
                specs.extend(self._spec(server, tool) for tool in tools)
        specs.sort(key=lambda spec: spec.name)
        return specs

    def _servers(self) -> list[McpServerConfig]:
        try:
            return parse_mcp_servers(self._settings().mcp_servers)
        except McpConfigError as exc:
            self._log.warning(f"MCP 配置无法解析，已按「没有外部工具」处理：{exc}")
            return []

    async def _tools_of(self, server: McpServerConfig) -> tuple[McpTool, ...]:
        slot = await self._slot_for(server)
        now = time.monotonic()
        if slot.tools and now - slot.listed_at < TOOLS_TTL_SECONDS:
            return slot.tools
        remote = await slot.connection.list_tools()
        slot.tools = tuple(_to_tool(server.name, item) for item in remote)
        slot.listed_at = now
        return slot.tools

    async def _slot_for(self, server: McpServerConfig) -> _Slot:
        signature = server.signature()
        slot = self._slots.get(server.name)
        if slot is not None and slot.signature == signature:
            return slot
        if slot is not None:
            # 连接配置改了：旧连接立即关掉，避免两个进程/两条连接同时指着同一服务器
            await self._close_slot(slot)
        connection = self._make_connection(server)
        slot = _Slot(signature=signature, connection=connection)
        self._slots[server.name] = slot
        return slot

    async def _prune(self, active_names: set[str]) -> None:
        for name in [name for name in self._slots if name not in active_names]:
            slot = self._slots.pop(name, None)
            if slot is not None:
                await self._close_slot(slot)

    @staticmethod
    async def _close_slot(slot: _Slot) -> None:
        with contextlib.suppress(Exception):
            await slot.connection.aclose()

    def _make_connection(self, server: McpServerConfig) -> McpConnector:
        if self._connection_factory is not None:
            return self._connection_factory(server)
        http_client = self.http if server.transport == TRANSPORT_HTTP else None
        return McpConnection(server, http_client=http_client)

    @property
    def http(self) -> httpx.AsyncClient:
        """共享的 HTTP 客户端：懒创建（构造时会解析 CA 证书包，只有配了 HTTP 服务器才需要）。"""
        if self._http is None:
            self._http = httpx.AsyncClient(verify=shared_ssl_context(), follow_redirects=False)
            self._owns_http = True
        return self._http

    def _spec(self, server: McpServerConfig, tool: McpTool) -> ToolSpec:
        async def handler(arguments: dict[str, Any]) -> str:
            return await self.call(server.name, tool, arguments)

        description = f"[外部工具：{server.name}] {tool.description or '（没有说明）'}"
        return ToolSpec(
            name=tool.alias,
            description=description,
            parameters=tool.parameters,
            async_handler=handler,
            source=TOOL_SOURCE_MCP,
            server=server.name,
            tool_name=tool.remote_name,
        )

    # ------------------------------------------------------------------ #
    # 调用（由 ToolRegistry 的异步 handler 触发）
    # ------------------------------------------------------------------ #

    async def call(self, server_name: str, tool: McpTool, arguments: Mapping[str, Any]) -> str:
        """执行一次 MCP 工具调用；**任何失败都返回给模型看的错误文本**，不抛出。"""
        server = next(
            (item for item in self._servers() if item.name == server_name and item.enabled),
            None,
        )
        if server is None:
            return f"错误：外部工具「{server_name}」已停用或已删除，请改用其他方式完成这一步。"
        try:
            async with self._lock:
                slot = await self._slot_for(server)
                text, is_error = await slot.connection.call_tool(tool.remote_name, dict(arguments))
        except McpError as exc:
            return f"错误：外部工具 {tool.alias} 调用失败：{exc}"
        except Exception as exc:
            self._log.warning(f"MCP 工具调用异常 name={tool.alias} {type(exc).__name__}: {exc}")
            return f"错误：外部工具 {tool.alias} 调用失败（{type(exc).__name__}）。请换一种做法或先不用工具。"
        if is_error:
            return f"错误：外部工具 {tool.alias} 返回失败：{text}"
        return text

    # ------------------------------------------------------------------ #
    # 连通性探测（设置页用，不进教学流程）
    # ------------------------------------------------------------------ #

    async def test_servers(self, configs: Sequence[McpServerConfig]) -> list[McpTestResult]:
        """逐个探测服务器：握手 + 列工具；每次都新建连接并在结束时关掉。"""
        results: list[McpTestResult] = []
        for server in configs:
            started = time.monotonic()
            connection = self._make_connection(server)
            try:
                remote = await connection.list_tools()
            except McpError as exc:
                results.append(_probe_result(server, started, ok=False, message=str(exc)))
                continue
            except Exception as exc:
                message = f"探测失败（{type(exc).__name__}），请检查配置与服务端日志。"
                results.append(_probe_result(server, started, ok=False, message=message))
                continue
            finally:
                with contextlib.suppress(Exception):
                    await connection.aclose()
            tools = tuple(
                McpProbeTool(
                    name=mcp_tool_alias(server.name, item.name),
                    tool=item.name,
                    description=truncate_description(item.description),
                )
                for item in remote
            )
            results.append(
                _probe_result(
                    server,
                    started,
                    ok=True,
                    message=f"连接正常，发现 {len(tools)} 个工具。",
                    tools=tools,
                )
            )
        return results

    # ------------------------------------------------------------------ #

    async def aclose(self) -> None:
        """应用关闭时收尾：关掉所有外部进程/连接与自建的 HTTP 客户端。"""
        async with self._lock:
            for slot in list(self._slots.values()):
                await self._close_slot(slot)
            self._slots.clear()
        if self._http is not None and self._owns_http:
            with contextlib.suppress(Exception):
                await self._http.aclose()
        self._http = None


def _to_tool(server_name: str, item: RemoteTool) -> McpTool:
    return McpTool(
        server=server_name,
        remote_name=item.name,
        description=truncate_description(item.description, limit=MAX_TOOL_DESCRIPTION_CHARS),
        parameters=item.parameters,
    )


def _probe_result(
    server: McpServerConfig,
    started: float,
    *,
    ok: bool,
    message: str,
    tools: tuple[McpProbeTool, ...] = (),
) -> McpTestResult:
    return McpTestResult(
        name=server.name,
        transport=server.transport,
        enabled=server.enabled,
        ok=ok,
        message=message,
        latency_ms=int((time.monotonic() - started) * 1000),
        tools=tools,
    )
