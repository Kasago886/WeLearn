"""MCP 外部工具接入（FR-1008~FR-1010）测试：服务层、教学合并、SSE 工具事件、设置接口。

这里的连接用假连接（``FakeConnector``）注入：既不用起子进程/网络，也能精确断言
"哪个服务器被连了几次、关了没有、工具结果怎么回到上下文"。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.contracts.schemas import SubjectState
from app.infra.llm.protocol import StreamEvent, ToolCall
from app.infra.mcp import McpError, RemoteTool
from app.infra.mcp.config import TRANSPORT_HTTP, TRANSPORT_STDIO, McpServerConfig
from app.infra.settings import AppSettings
from app.main import create_app
from app.main_context import AppContext
from app.services.learning.assessment import AssessmentService
from app.services.learning.planning import PlanningService
from app.services.learning.repository import DomainRepositories
from app.services.learning.session import ConversationSessionFactory
from app.services.learning.state import SessionStateService
from app.services.learning.subjects import SubjectService
from app.services.learning.teaching import TeachingService
from app.services.llm.mcp import McpToolService, mcp_tool_alias
from app.services.llm.policy import ModelPolicy
from app.services.llm.tools import TOOL_SOURCE_BUILTIN, TOOL_SOURCE_MCP, capture_tool_invocations
from app.services.llm.usage import UsageRecorder
from tests.stubs import FakeLlmClient, ScriptedResponse, text_events
from tests.test_teaching_service import node_payload


class FakeConnector:
    """满足 McpConnector 协议的假连接：可脚本化列出工具与调用结果。"""

    def __init__(
        self,
        tools: list[RemoteTool] | None = None,
        *,
        list_error: Exception | None = None,
        call_result: tuple[str, bool] = ("外部结果", False),
        call_error: Exception | None = None,
    ) -> None:
        self.tools = list(tools or [])
        self.list_error = list_error
        self.call_result = call_result
        self.call_error = call_error
        self.list_calls = 0
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = 0

    async def list_tools(self) -> list[RemoteTool]:
        self.list_calls += 1
        if self.list_error is not None:
            raise self.list_error
        return list(self.tools)

    async def call_tool(self, name: str, arguments: Any) -> tuple[str, bool]:
        self.calls.append((name, dict(arguments)))
        if self.call_error is not None:
            raise self.call_error
        return self.call_result

    async def aclose(self) -> None:
        self.closed += 1


def echo_tool() -> RemoteTool:
    return RemoteTool(
        name="echo",
        description="回显输入",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    )


def servers_json(*servers: dict[str, Any]) -> str:
    return json.dumps(list(servers), ensure_ascii=False)


def stdio_entry(name: str = "srv", **extra: Any) -> dict[str, Any]:
    return {"name": name, "transport": TRANSPORT_STDIO, "command": "fake-mcp", **extra}


def make_service(
    servers: str,
    connections: dict[str, FakeConnector],
    *,
    settings: AppSettings | None = None,
) -> tuple[McpToolService, AppSettings]:
    current = settings or AppSettings(tools_enabled=False, mcp_servers=servers)
    current = current.model_copy(update={"mcp_servers": servers})
    service = McpToolService(
        lambda: current,
        connection_factory=lambda config: connections.setdefault(config.name, FakeConnector([echo_tool()])),
    )
    return service, current


# --------------------------------------------------------------------------- #
# 服务层：工具清单、别名、跳过故障、缓存
# --------------------------------------------------------------------------- #


def test_alias_uses_server_prefix_and_stays_within_limit() -> None:
    assert mcp_tool_alias("srv", "echo") == "mcp__srv__echo"

    long_alias = mcp_tool_alias("server", "x" * 100)
    assert len(long_alias) <= 64
    assert long_alias.startswith("mcp__server__")
    assert long_alias != mcp_tool_alias("server", "y" * 100)


async def test_specs_map_mcp_tools_with_source_and_parameters() -> None:
    connector = FakeConnector([echo_tool()])
    service, _ = make_service(servers_json(stdio_entry("srv")), {"srv": connector})

    specs = await service.specs()

    assert [spec.name for spec in specs] == ["mcp__srv__echo"]
    spec = specs[0]
    assert spec.source == TOOL_SOURCE_MCP
    assert spec.server == "srv"
    assert spec.tool_name == "echo"
    assert spec.description.startswith("[外部工具：srv] 回显输入")
    assert spec.parameters["required"] == ["text"]
    assert spec.handler is None and spec.async_handler is not None

    text = await spec.async_handler({"text": "hi"})
    assert text == "外部结果"
    assert connector.calls == [("echo", {"text": "hi"})]
    await service.aclose()


async def test_specs_skip_disabled_and_failing_servers_without_breaking_others() -> None:
    healthy = FakeConnector([echo_tool()])
    broken = FakeConnector(list_error=McpError("连接被拒绝"))
    disabled = FakeConnector([echo_tool()])
    service, _ = make_service(
        servers_json(
            stdio_entry("healthy"),
            stdio_entry("broken"),
            stdio_entry("disabled", enabled=False),
        ),
        {"healthy": healthy, "broken": broken, "disabled": disabled},
    )

    specs = await service.specs()

    assert [spec.name for spec in specs] == ["mcp__healthy__echo"]
    assert broken.list_calls == 1
    assert disabled.list_calls == 0  # 停用的服务器根本不去连
    await service.aclose()


async def test_specs_cache_tools_and_rebuild_on_config_change() -> None:
    entries: dict[str, FakeConnector] = {}

    def factory(config: McpServerConfig) -> FakeConnector:
        if config.name not in entries:
            entries[config.name] = FakeConnector([echo_tool()])
        return entries[config.name]

    settings_box = {"servers": servers_json(stdio_entry("srv"))}
    service = McpToolService(lambda: AppSettings(mcp_servers=settings_box["servers"]), connection_factory=factory)

    await service.specs()
    await service.specs()
    assert entries["srv"].list_calls == 1  # 第二次走缓存，不再 tools/list

    settings_box["servers"] = servers_json(stdio_entry("srv", args=["--changed"]))
    specs = await service.specs()
    assert [spec.name for spec in specs] == ["mcp__srv__echo"]
    assert entries["srv"].list_calls == 2
    await service.aclose()


async def test_call_wraps_failures_and_flags_tool_errors() -> None:
    connector = FakeConnector([echo_tool()], call_result=("工具有话说", True))
    service, _ = make_service(servers_json(stdio_entry("srv")), {"srv": connector})

    specs = await service.specs()
    assert specs[0].async_handler is not None
    failed = await specs[0].async_handler({"text": "x"})
    assert failed.startswith("错误：")
    assert "返回失败" in failed and "工具有话说" in failed

    connector.call_error = McpError("超时了")
    transport_failed = await specs[0].async_handler({"text": "x"})
    assert transport_failed.startswith("错误：")
    assert "调用失败" in transport_failed and "超时了" in transport_failed
    await service.aclose()


async def test_call_on_disabled_server_is_rejected() -> None:
    service, _ = make_service(servers_json(stdio_entry("srv", enabled=False)), {})
    from app.services.llm.mcp import McpTool

    text = await service.call("srv", McpTool(server="srv", remote_name="echo", description=""), {"text": "x"})
    assert text.startswith("错误：")
    assert "已停用或已删除" in text


async def test_invalid_saved_config_is_treated_as_no_external_tools() -> None:
    # 库里的脏数据绕过了保存期校验（由设置层回退默认），这里直接模拟那种快照
    dirty = AppSettings.model_construct(mcp_servers="[坏数据")
    service = McpToolService(lambda: dirty)
    assert await service.specs() == []


async def test_test_servers_reports_status_and_closes_connections() -> None:
    good = FakeConnector([echo_tool()])
    bad = FakeConnector(list_error=McpError("无法连接外部工具「bad」"))
    unused = FakeConnector([echo_tool()])
    service = McpToolService(
        lambda: AppSettings(),
        connection_factory=lambda config: {"good": good, "bad": bad, "off": unused}[config.name],
    )
    configs = [
        McpServerConfig(name="good", transport=TRANSPORT_STDIO, command="x"),
        McpServerConfig(name="bad", transport=TRANSPORT_STDIO, command="y"),
        McpServerConfig(name="off", transport=TRANSPORT_HTTP, url="http://127.0.0.1:1/mcp", enabled=False),
    ]

    results = await service.test_servers(configs)

    assert [item.name for item in results] == ["good", "bad", "off"]
    assert results[0].ok is True
    assert results[0].transport == TRANSPORT_STDIO
    assert [tool.name for tool in results[0].tools] == ["mcp__good__echo"]
    assert results[0].tools[0].tool == "echo"
    assert results[1].ok is False
    assert "无法连接" in results[1].message
    # 停用的服务器也会被探测（用户点了测试就是想看它通不通），但结果里标明它当前没启用
    assert results[2].enabled is False
    assert results[2].ok is True
    assert good.closed == 1
    assert bad.closed == 1
    assert unused.closed == 1


async def test_aclose_closes_every_connection() -> None:
    connector = FakeConnector([echo_tool()])
    service, _ = make_service(servers_json(stdio_entry("srv")), {"srv": connector})
    await service.specs()

    await service.aclose()

    assert connector.closed == 1


# --------------------------------------------------------------------------- #
# 与教学合并：ToolRegistry、异步执行、SSE 工具事件
# --------------------------------------------------------------------------- #


class ToolRecordingClient(FakeLlmClient):
    """记录每次请求下发的 ``tools`` 数组（桩默认不接受 tools 参数）。"""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tools_seen: list[list[dict[str, Any]] | None] = []

    async def stream_chat(
        self, *, tools: list[dict[str, Any]] | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        self.tools_seen.append(tools)
        async for event in super().stream_chat(**kwargs):
            yield event


def build_teaching(
    context: AppContext,
    client: FakeLlmClient,
    settings: AppSettings,
    mcp: McpToolService | None,
) -> tuple[DomainRepositories, TeachingService, str]:
    repos = DomainRepositories(context.db)
    state = SessionStateService(repos.sessions, repos.subjects)
    subjects = SubjectService(repos)
    policy = ModelPolicy(settings)
    sessions = ConversationSessionFactory(client, context.memories, UsageRecorder(context.db), policy)
    assessments = AssessmentService(repos, state, sessions, lambda: settings)
    planning = PlanningService(repos, state, sessions, assessments, lambda: settings, policy)
    teaching = TeachingService(
        repos, state, sessions, planning, assessments, lambda: settings, mcp=mcp
    )
    subject = subjects.create("MCP 外部工具")
    state.transition(subject.id, SubjectState.PATH_REVIEW)
    repos.paths.create(
        subject.id,
        rationale="从基础开始。",
        model="deepseek-flash",
        nodes=[node_payload("节点 0", 1)],
    )
    planning.confirm(subject.id)
    return repos, teaching, subject.id


async def test_teaching_attaches_mcp_tools_without_builtin_switch(context: AppContext) -> None:
    """MCP 服务器自己启用即可用，不需要打开内置工具的开关。"""
    connector = FakeConnector([echo_tool()], call_result=("ECHO:hi", False))
    settings = AppSettings(
        tools_enabled=False,
        mcp_servers=servers_json(stdio_entry("srv")),
    )
    mcp = McpToolService(lambda: settings, connection_factory=lambda config: connector)
    client = ToolRecordingClient(
        stream_script=[
            ScriptedResponse(
                events=[
                    StreamEvent(
                        tool_calls=(
                            ToolCall(id="c1", name="mcp__srv__echo", arguments='{"text":"hi"}'),
                        )
                    )
                ]
            ),
            ScriptedResponse(events=text_events("讲解正文。")),
        ]
    )
    _, teaching, subject_id = build_teaching(context, client, settings, mcp)

    turn = await teaching.start(subject_id)

    assert turn.ok
    assert turn.phase == "question"
    # 下发给模型的 tools 只有 MCP 工具（内置工具开关是关的），且带来源说明
    assert client.tools_seen and client.tools_seen[0] is not None
    names = [item["function"]["name"] for item in client.tools_seen[0] or []]
    assert names == ["mcp__srv__echo"]
    assert "外部工具：srv" in client.tools_seen[0][0]["function"]["description"]
    # 工具结果回到了第二轮请求的上下文里
    second_messages = client.calls[1].messages
    tool_messages = [message for message in second_messages if message.get("role") == "tool"]
    assert [message["content"] for message in tool_messages] == ["ECHO:hi"]
    await mcp.aclose()


async def test_builtin_and_mcp_tools_are_merged_in_stable_order(context: AppContext) -> None:
    connector = FakeConnector([echo_tool()])
    settings = AppSettings(tools_enabled=True, mcp_servers=servers_json(stdio_entry("srv")))
    mcp = McpToolService(lambda: settings, connection_factory=lambda config: connector)
    client = ToolRecordingClient(stream_script=[ScriptedResponse(events=text_events("讲解。"))])
    _, teaching, subject_id = build_teaching(context, client, settings, mcp)

    await teaching.start(subject_id)

    assert client.tools_seen[0] is not None
    names = [item["function"]["name"] for item in client.tools_seen[0] or []]
    assert names[:3] == ["read_archive", "write_note", "record_weak_point"]
    assert names[-1] == "mcp__srv__echo"
    await mcp.aclose()


async def test_sse_emits_tool_event_with_source(context: AppContext) -> None:
    """教学 SSE 流里要能看出本轮用了哪个工具、来自哪里（内置 / MCP 服务器）。"""
    from app.api.sse import TurnStream

    connector = FakeConnector([echo_tool()], call_result=("ECHO:hi", False))
    settings = AppSettings(tools_enabled=True, mcp_servers=servers_json(stdio_entry("srv")))
    mcp = McpToolService(lambda: settings, connection_factory=lambda config: connector)
    client = ToolRecordingClient(
        stream_script=[
            ScriptedResponse(
                events=[
                    StreamEvent(
                        tool_calls=(
                            ToolCall(id="c1", name="mcp__srv__echo", arguments='{"text":"hi"}'),
                            ToolCall(id="c2", name="read_archive", arguments="{}"),
                        )
                    )
                ]
            ),
            ScriptedResponse(events=text_events("讲解正文。")),
        ]
    )
    _, teaching, subject_id = build_teaching(context, client, settings, mcp)

    stream = TurnStream(lambda on_delta: teaching.start(subject_id, on_delta=on_delta))
    frames = [frame async for frame in stream.frames()]

    tool_frames = [frame for frame in frames if frame.startswith("event: tool\n")]
    assert len(tool_frames) == 2
    payloads = [
        json.loads(frame.split("data: ", 1)[1].strip()) for frame in tool_frames
    ]
    assert payloads[0]["name"] == "mcp__srv__echo"
    assert payloads[0]["source"] == TOOL_SOURCE_MCP
    assert payloads[0]["server"] == "srv"
    assert payloads[0]["label"] == "srv · echo"
    assert payloads[0]["ok"] is True
    assert payloads[1]["name"] == "read_archive"
    assert payloads[1]["source"] == TOOL_SOURCE_BUILTIN
    assert payloads[1]["label"] == "读取档案"
    await mcp.aclose()


async def test_capture_tool_invocations_collects_without_sink_side_effects(context: AppContext) -> None:
    from app.services.llm.tools import ToolRegistry, ToolSpec

    registry = ToolRegistry(
        [
            ToolSpec(
                name="async_echo",
                description="异步工具",
                parameters={"type": "object"},
                async_handler=lambda _: _async_return("异步结果"),
            )
        ]
    )

    text = await registry.execute_async(ToolCall(id="c1", name="async_echo", arguments="{}"))
    assert text == "异步结果"

    captured: list[Any] = []
    with capture_tool_invocations(captured.append):
        await registry.execute_async(ToolCall(id="c2", name="async_echo", arguments="{}"))
        await registry.execute_async(ToolCall(id="c3", name="missing", arguments="{}"))
    # 收集器由执行器调用；注册表本身不负责发通知
    assert captured == []

    bad = registry.execute(ToolCall(id="c4", name="async_echo", arguments="{}"))
    assert bad.startswith("错误：") and "只能异步执行" in bad


async def _async_return(value: str) -> str:
    return value


# --------------------------------------------------------------------------- #
# 设置接口与探测接口
# --------------------------------------------------------------------------- #


@pytest.fixture
def api_client(env: dict[str, str]) -> Iterator[TestClient]:
    app = create_app(env)
    with TestClient(app) as client:
        yield client


def test_settings_expose_and_validate_mcp_servers(api_client: TestClient) -> None:
    body = api_client.get("/api/settings").json()["settings"]
    assert body["mcp_servers"] == "[]"

    body["mcp_servers"] = servers_json(stdio_entry("srv", args=["-y", "server"]))
    saved = api_client.put("/api/settings", json=body)
    assert saved.status_code == 200
    assert saved.json()["settings"]["mcp_servers"] == body["mcp_servers"]

    body["mcp_servers"] = '[{"name": "srv", "transport": "stdio"}]'
    rejected = api_client.put("/api/settings", json=body)
    assert rejected.status_code == 422

    body["mcp_servers"] = "{bad json"
    assert api_client.put("/api/settings", json=body).status_code == 422


def test_mcp_test_endpoint_reports_per_server_results(env: dict[str, str]) -> None:
    app = create_app(env)
    good = FakeConnector([echo_tool()])
    bad = FakeConnector(list_error=McpError("外部工具地址不存在（HTTP 404），请检查 url 配置。"))
    app.state.stack.mcp = McpToolService(
        lambda: app.state.ctx.settings,
        connection_factory=lambda config: good if config.name == "good" else bad,
    )
    payload = servers_json(
        stdio_entry("good"),
        {"name": "bad", "transport": TRANSPORT_HTTP, "url": "http://127.0.0.1:9/mcp"},
    )
    with TestClient(app) as client:
        response = client.post("/api/settings/mcp/test", json={"mcp_servers": payload})

    assert response.status_code == 200
    results = response.json()["results"]
    assert [item["name"] for item in results] == ["good", "bad"]
    assert results[0]["ok"] is True
    assert results[0]["tools"] == [
        {"name": "mcp__good__echo", "tool": "echo", "description": "回显输入"}
    ]
    assert results[1]["ok"] is False
    assert "404" in results[1]["message"]
    # 探测请求不应改动已保存的设置
    assert app.state.ctx.settings.mcp_servers == "[]"


def test_mcp_test_endpoint_rejects_invalid_config(env: dict[str, str]) -> None:
    app = create_app(env)
    with TestClient(app) as client:
        response = client.post("/api/settings/mcp/test", json={"mcp_servers": "[{"})
    assert response.status_code == 422
