"""MCP 客户端（FR-1007）：stdio 与 Streamable HTTP 两种传输。

自实现，不引第三方 SDK：

- **stdio**：新行分隔的 JSON-RPC，一行一条消息；子进程由配置里的 command 启动。
  Windows 上 ``npx`` / ``uvx`` 是 ``.cmd`` 垫片，CreateProcess 不能直接执行，
  经 ``cmd.exe /c`` 转一手（参数由用户自己配置，不拼接模型/外部输入）。
- **Streamable HTTP**：POST JSON-RPC；响应可能是 ``application/json``，也可能是
  ``text/event-stream``（在事件流里取 id 匹配的那条响应）；服务端返回
  ``Mcp-Session-Id`` 时后续请求带上它，404 视为会话过期并重新 initialize 一次。
  不跟随跳转（只连用户填的地址）。

错误统一转成 :class:`McpError`：消息面向用户（也会作为工具结果回给模型），
**不含命令行、环境变量、请求头的内容**——这些配置里可能有密钥。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

import httpx

from app.infra.llm.client import shared_ssl_context
from app.infra.logging.queue_logger import CHANNEL_APP, get_logger
from app.infra.mcp.config import TRANSPORT_HTTP, McpServerConfig
from app.infra.mcp.protocol import (
    JSONRPC_VERSION,
    McpError,
    RemoteTool,
    decode_message,
    encode_line,
    initialize_params,
    normalize_tool_result,
    notification_payload,
    parse_tools,
    request_payload,
    result_of,
)

MAX_TOOL_PAGES = 10
"""``tools/list`` 的分页上限：防止服务端返回同一个 cursor 把教学请求卡死。"""
STDERR_TAIL_LINES = 20
PROCESS_EXIT_TIMEOUT_SECONDS = 2.0


class McpConnector(Protocol):
    """连接的最小接口：服务层只依赖这三个方法，测试可以注入假连接。"""

    async def list_tools(self) -> list[RemoteTool]: ...

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> tuple[str, bool]: ...

    async def aclose(self) -> None: ...


class _SessionExpiredError(McpError):
    """HTTP 会话过期（服务端不认旧 session id）：内部用，触发重连一次。"""


class McpConnection:
    """一条到 MCP 服务器的连接：负责握手、列工具、调工具与关闭。"""

    def __init__(self, config: McpServerConfig, *, http_client: httpx.AsyncClient | None = None) -> None:
        self._config = config
        self._http = http_client
        self._owns_http = False
        self._log = get_logger(CHANNEL_APP)

        self._next_request_id = 0
        self._initialized = False

        # stdio
        self._process: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=STDERR_TAIL_LINES)
        self._pending: dict[int, asyncio.Future[Mapping[str, Any]]] = {}
        self._stdio_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()

        # http
        self._http_lock = asyncio.Lock()
        self._session_id: str | None = None

    # ------------------------------------------------------------------ #
    # 对外接口
    # ------------------------------------------------------------------ #

    async def list_tools(self) -> list[RemoteTool]:
        tools: list[RemoteTool] = []
        cursor: str | None = None
        for _ in range(MAX_TOOL_PAGES):
            params: dict[str, Any] = {"cursor": cursor} if cursor else {}
            page, cursor = parse_tools(await self._request("tools/list", params))
            tools.extend(page)
            if not cursor:
                break
        return tools

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> tuple[str, bool]:
        result = await self._request("tools/call", {"name": name, "arguments": dict(arguments)})
        return normalize_tool_result(result)

    async def aclose(self) -> None:
        await self._stop_process()
        if self._http is not None and self._owns_http:
            with contextlib.suppress(Exception):
                await self._http.aclose()
        self._http = None
        self._owns_http = False
        self._initialized = False

    # ------------------------------------------------------------------ #
    # 分发
    # ------------------------------------------------------------------ #

    async def _request(self, method: str, params: Mapping[str, Any] | None = None) -> Any:
        if self._config.transport == TRANSPORT_HTTP:
            return await self._http_request(method, params)
        return await self._stdio_request(method, params)

    def _new_request_id(self) -> int:
        self._next_request_id += 1
        return self._next_request_id

    # ------------------------------------------------------------------ #
    # stdio
    # ------------------------------------------------------------------ #

    async def _stdio_request(self, method: str, params: Mapping[str, Any] | None) -> Any:
        async with self._stdio_lock:
            if not self._initialized:
                await self._stdio_initialize()
            request_id = self._new_request_id()
            return await self._stdio_roundtrip(
                request_payload(request_id, method, params), request_id
            )

    async def _stdio_initialize(self) -> None:
        request_id = self._new_request_id()
        result = await self._stdio_roundtrip(
            request_payload(request_id, "initialize", initialize_params()), request_id
        )
        if not isinstance(result, Mapping):
            raise McpError(f"外部工具「{self._config.name}」的 initialize 响应格式不对。")
        await self._stdio_write(notification_payload("notifications/initialized"))
        self._initialized = True

    async def _stdio_roundtrip(self, payload: Mapping[str, Any], request_id: int) -> Any:
        await self._ensure_process()
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Mapping[str, Any]] = loop.create_future()
        self._pending[request_id] = future
        try:
            await self._stdio_write(payload)
            message = await asyncio.wait_for(future, timeout=self._config.timeout_seconds)
        except TimeoutError as exc:
            # 超时后协议可能已经错位（旧响应晚到）：直接结束这个进程，下次调用重新拉起
            await self._stop_process()
            raise McpError(
                f"等待外部工具「{self._config.name}」响应超时（{self._config.timeout_seconds} 秒）。"
            ) from exc
        finally:
            self._pending.pop(request_id, None)
        return result_of(message)

    async def _stdio_write(self, payload: Mapping[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None or process.returncode is not None:
            raise McpError(f"外部工具「{self._config.name}」未在运行。")
        try:
            async with self._write_lock:
                process.stdin.write(encode_line(payload))
                await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, RuntimeError) as exc:
            raise McpError(f"与外部工具「{self._config.name}」的连接已断开。") from exc

    async def _ensure_process(self) -> None:
        process = self._process
        if process is not None and process.returncode is None:
            return
        await self._stop_process()
        argv = _resolve_command(self._config.command) + list(self._config.args)
        env = {**os.environ, **self._config.env}
        try:
            process = await asyncio.create_subprocess_exec(
                argv[0],
                *argv[1:],
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
        except (OSError, ValueError) as exc:
            self._log.warning(
                f"MCP 进程启动失败 name={self._config.name} {type(exc).__name__}: {exc}"
            )
            raise McpError(
                f"无法启动外部工具「{self._config.name}」：请检查 command 与 args 配置。"
            ) from exc
        self._process = process
        self._pending.clear()
        self._stderr_tail.clear()
        self._reader_task = asyncio.create_task(self._read_stdout(process))
        self._stderr_task = asyncio.create_task(self._drain_stderr(process))

    async def _read_stdout(self, process: asyncio.subprocess.Process) -> None:
        stdout = process.stdout
        if stdout is None:
            return
        try:
            while True:
                line = await stdout.readline()
                if not line:
                    break
                message = decode_message(line.decode("utf-8", errors="replace"))
                if message is None:
                    continue
                await self._handle_stdio_message(message)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # 读循环不能把异常抛成未处理任务异常
            self._log.warning(f"MCP 读输出失败 name={self._config.name} {type(exc).__name__}: {exc}")
        finally:
            if self._process is process:
                self._fail_pending(f"外部工具「{self._config.name}」已退出。")

    async def _handle_stdio_message(self, message: Mapping[str, Any]) -> None:
        if "method" in message:
            # 服务端发来的通知或请求：通知无需应答；请求只认得 ping，其余回 method not found
            if message.get("id") is not None:
                await self._answer_server_request(message)
            return
        request_id = message.get("id")
        if isinstance(request_id, bool) or not isinstance(request_id, int):
            return
        future = self._pending.pop(request_id, None)
        if future is not None and not future.done():
            future.set_result(message)

    async def _answer_server_request(self, message: Mapping[str, Any]) -> None:
        request_id = message.get("id")
        if message.get("method") == "ping":
            reply: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": {}}
        else:
            reply = {
                "jsonrpc": JSONRPC_VERSION,
                "id": request_id,
                "error": {"code": -32601, "message": "Method not found"},
            }
        with contextlib.suppress(McpError):
            await self._stdio_write(reply)

    async def _drain_stderr(self, process: asyncio.subprocess.Process) -> None:
        stderr = process.stderr
        if stderr is None:
            return
        with contextlib.suppress(asyncio.CancelledError, Exception):
            while True:
                line = await stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    self._stderr_tail.append(text)

    def _fail_pending(self, message: str) -> None:
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(McpError(message))
        self._pending.clear()

    async def _stop_process(self) -> None:
        process = self._process
        self._process = None
        tasks = [task for task in (self._reader_task, self._stderr_task) if task is not None]
        self._reader_task = None
        self._stderr_task = None
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if process is not None:
            with contextlib.suppress(Exception):
                if process.stdin is not None and not process.stdin.is_closing():
                    process.stdin.close()
            if process.returncode is None:
                try:
                    await asyncio.wait_for(process.wait(), timeout=PROCESS_EXIT_TIMEOUT_SECONDS)
                except TimeoutError:
                    with contextlib.suppress(ProcessLookupError, Exception):
                        process.kill()
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(process.wait(), timeout=PROCESS_EXIT_TIMEOUT_SECONDS)
            if self._stderr_tail:
                self._log.info(
                    f"MCP 进程已结束 name={self._config.name} stderr尾={self._stderr_tail[-1][:200]}"
                )
        self._fail_pending(f"外部工具「{self._config.name}」已关闭。")
        self._initialized = False

    # ------------------------------------------------------------------ #
    # Streamable HTTP
    # ------------------------------------------------------------------ #

    @property
    def _http_client(self) -> httpx.AsyncClient:
        if self._http is None:
            # 懒创建：只有真的配了 HTTP 服务器才付一次 CA 证书包解析的成本
            self._http = httpx.AsyncClient(
                verify=shared_ssl_context(),
                follow_redirects=False,
            )
            self._owns_http = True
        return self._http

    async def _http_request(self, method: str, params: Mapping[str, Any] | None) -> Any:
        async with self._http_lock:
            if not self._initialized:
                await self._http_initialize()
            request_id = self._new_request_id()
            try:
                return await self._http_post(request_payload(request_id, method, params), request_id)
            except _SessionExpiredError:
                # 会话过期（服务端重启过）：重新握手后再试一次
                self._session_id = None
                self._initialized = False
                await self._http_initialize()
                request_id = self._new_request_id()
                return await self._http_post(request_payload(request_id, method, params), request_id)

    async def _http_initialize(self) -> None:
        self._session_id = None
        request_id = self._new_request_id()
        result = await self._http_post(
            request_payload(request_id, "initialize", initialize_params()), request_id
        )
        if not isinstance(result, Mapping):
            raise McpError(f"外部工具「{self._config.name}」的 initialize 响应格式不对。")
        await self._http_post(notification_payload("notifications/initialized"), None)
        self._initialized = True

    async def _http_post(self, payload: Mapping[str, Any], request_id: int | None) -> Any:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self._config.headers,
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        timeout = httpx.Timeout(float(self._config.timeout_seconds), connect=10.0)
        try:
            async with self._http_client.stream(
                "POST", self._config.url, json=payload, headers=headers, timeout=timeout
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    self._raise_for_status(response.status_code, payload)
                session_id = response.headers.get("mcp-session-id")
                if session_id:
                    self._session_id = session_id
                if request_id is None:
                    await response.aread()
                    return None
                content_type = response.headers.get("content-type", "").lower()
                if "text/event-stream" in content_type:
                    message = await _read_sse_response(response, request_id)
                else:
                    body = await response.aread()
                    message = _pick_json_response(body, request_id)
                return result_of(message)
        except httpx.TimeoutException as exc:
            raise McpError(
                f"等待外部工具「{self._config.name}」响应超时（{self._config.timeout_seconds} 秒）。"
            ) from exc
        except httpx.HTTPError as exc:
            raise McpError(
                f"无法连接外部工具「{self._config.name}」（{type(exc).__name__}），请检查地址与网络。"
            ) from exc

    def _raise_for_status(self, status: int, payload: Mapping[str, Any]) -> None:
        if (
            status == 404
            and self._session_id
            and request_id_targets_resource(payload)
        ):
            raise _SessionExpiredError("外部工具会话已过期。")
        if status in (401, 403):
            raise McpError(f"外部工具服务鉴权失败（HTTP {status}），请检查 headers 配置。")
        if status == 404:
            raise McpError("外部工具地址不存在（HTTP 404），请检查 url 配置。")
        if status >= 500:
            raise McpError(f"外部工具服务暂时不可用（HTTP {status}）。")
        raise McpError(f"外部工具服务拒绝了请求（HTTP {status}），请检查 url 与 headers 配置。")


def request_id_targets_resource(payload: Mapping[str, Any]) -> bool:
    """判断一条请求是不是走会话的资源请求（initialize 本身 404 就是地址错了）。"""
    return payload.get("method") != "initialize"


def _resolve_command(command: str) -> list[str]:
    """把 command 解析成可直接执行的 argv（Windows 上 ``.cmd`` 垫片经 cmd.exe 启动）。"""
    found = shutil.which(command)
    if found is None:
        return [command]
    if os.name == "nt" and Path(found).suffix.lower() in {".cmd", ".bat"}:
        comspec = os.environ.get("COMSPEC") or "cmd.exe"
        return [comspec, "/c", found]
    return [found]


def _pick_json_response(body: bytes, request_id: int) -> Mapping[str, Any]:
    """从 JSON 响应体里取 id 匹配的那条；兼容批量响应与旧式字符串 id。"""
    try:
        parsed = json.loads(body.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise McpError("外部工具服务的响应不是合法 JSON。") from exc
    candidates = parsed if isinstance(parsed, list) else [parsed]
    for item in candidates:
        if isinstance(item, Mapping) and _id_matches(item.get("id"), request_id):
            return item
    raise McpError("外部工具服务的响应里没有对应这次请求的结果。")


async def _read_sse_response(response: httpx.Response, request_id: int) -> Mapping[str, Any]:
    """在 Streamable HTTP 的事件流里读到本次请求的响应就停。"""
    data_lines: list[str] = []

    def flush_all() -> Mapping[str, Any] | None:
        if not data_lines:
            return None
        payload = "\n".join(data_lines)
        data_lines.clear()
        message = decode_message(payload)
        if message is None:
            return None
        if _id_matches(message.get("id"), request_id) and ("result" in message or "error" in message):
            return message
        return None

    async for line in response.aiter_lines():
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
            continue
        if line.strip():
            # event: / id: / retry: / 注释行：本项目只看 data
            continue
        found = flush_all()
        if found is not None:
            return found

    found = flush_all()
    if found is not None:
        return found
    raise McpError("外部工具服务的事件流里没有返回对应这次请求的结果。")


def _id_matches(value: Any, request_id: int) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value == request_id
    return isinstance(value, str) and value.strip() == str(request_id)
