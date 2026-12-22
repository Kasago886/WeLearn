"""网页搜索与联网查证（FR-1004、FR-1005）。

三条底线都在这里守：来源可配置（关闭 / DeepSeek / 自定义）、请求形状与官方一致、
查证属岔路（不动教学状态）。
"""

import json
from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from app.contracts.schemas import ConversationKind, SubjectState
from app.infra.secrets import WEB_SEARCH_SECRET
from app.infra.settings import AppSettings
from app.main import create_app
from app.main_context import AppContext
from app.services.learning.stack import build_learning_stack
from app.services.learning.teaching import TeachingService
from app.services.learning.web_search import (
    WebSearchError,
    WebSearchService,
    parse_search_results,
    validate_url,
)
from app.services.llm.memory import KIND_WEB
from tests.learning_harness import make_harness
from tests.stubs import FakeLlmClient, ScriptedResponse, json_response, text_events
from tests.test_api_closed_loop import path_json
from tests.test_teaching_service import build_services, create_path

# --------------------------------------------------------------------------- #
# 服务层：请求形状与来源切换
# --------------------------------------------------------------------------- #


def make_service(
    context: AppContext,
    settings: AppSettings,
    handler: object,
) -> WebSearchService:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]
    return WebSearchService(lambda: settings, context.secrets, http_client=client)


def search_payload(*titles: str) -> dict:
    return {
        "results": [
            {
                "rerank_score": 2.1,
                "title": title,
                "url": f"https://example.com/{index}",
                "snippet": f"{title} 的短摘要",
                "summary": f"{title} 的长摘要",
                "content": "",
                "site_name": "Example",
                "date": "2026-06-01T00:00:00+00:00",
            }
            for index, title in enumerate(titles)
        ]
    }


def recording_handler(response: httpx.Response, seen: list[httpx.Request]) -> object:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return response

    return handler


async def test_off_provider_reports_how_to_enable(context: AppContext) -> None:
    service = make_service(context, AppSettings(), recording_handler(httpx.Response(200, json={}), []))

    with pytest.raises(WebSearchError) as exc:
        await service.search("贝叶斯定理")

    assert "未开启网页搜索" in str(exc.value)
    assert service.available() is False


async def test_deepseek_provider_posts_to_tools_search_with_bearer_key(context: AppContext) -> None:
    context.secrets.set_api_key("sk-deepseek-key")
    seen: list[httpx.Request] = []
    service = make_service(
        context,
        AppSettings(web_search_provider="deepseek"),
        recording_handler(httpx.Response(200, json=search_payload("一", "二")), seen),
    )

    results = await service.search("核技巧 site:github.com", count=2)

    assert [item.title for item in results] == ["一", "二"]
    request = seen[0]
    assert str(request.url) == "https://api.deepseek.com/v1/tools/search"
    assert request.headers["authorization"] == "Bearer sk-deepseek-key"
    body = json.loads(request.content)
    assert body == {"query": "核技巧 site:github.com", "count": 2, "need_content": False}


async def test_deepseek_base_url_ending_with_v1_is_not_doubled(context: AppContext) -> None:
    context.secrets.set_api_key("sk-test")
    seen: list[httpx.Request] = []
    service = make_service(
        context,
        AppSettings(web_search_provider="deepseek", base_url="https://gateway.example/v1"),
        recording_handler(httpx.Response(200, json=search_payload()), seen),
    )

    await service.search("问题")

    assert str(seen[0].url) == "https://gateway.example/v1/tools/search"


async def test_deepseek_provider_requires_api_key(context: AppContext) -> None:
    service = make_service(
        context, AppSettings(web_search_provider="deepseek"), recording_handler(httpx.Response(200, json={}), [])
    )

    with pytest.raises(WebSearchError) as exc:
        await service.search("问题")

    assert "API Key" in str(exc.value)


async def test_custom_provider_uses_its_own_base_url_and_key(context: AppContext) -> None:
    context.secrets.set_named_secret(WEB_SEARCH_SECRET, "sk-custom-key")
    seen: list[httpx.Request] = []
    settings = AppSettings(web_search_provider="custom", web_search_base_url="http://127.0.0.1:9000/v1/tools/")
    service = make_service(context, settings, recording_handler(httpx.Response(200, json=search_payload("X")), seen))

    await service.search("问题")

    assert str(seen[0].url) == "http://127.0.0.1:9000/v1/tools/search"
    assert seen[0].headers["authorization"] == "Bearer sk-custom-key"


async def test_custom_provider_without_key_sends_no_authorization_header(context: AppContext) -> None:
    seen: list[httpx.Request] = []
    settings = AppSettings(web_search_provider="custom", web_search_base_url="http://127.0.0.1:9000/v1/tools")
    service = make_service(context, settings, recording_handler(httpx.Response(200, json=search_payload("X")), seen))

    await service.search("问题")

    assert "authorization" not in seen[0].headers


async def test_custom_provider_requires_a_base_url(context: AppContext) -> None:
    service = make_service(
        context,
        AppSettings(web_search_provider="custom"),
        recording_handler(httpx.Response(200, json={}), []),
    )

    with pytest.raises(WebSearchError) as exc:
        await service.search("问题")

    assert "第三方搜索服务的地址" in str(exc.value)


async def test_http_error_from_search_service_is_actionable(context: AppContext) -> None:
    context.secrets.set_api_key("sk-test")
    service = make_service(
        context,
        AppSettings(web_search_provider="deepseek"),
        recording_handler(httpx.Response(401, json={"error": {"message": "invalid key"}}), []),
    )

    with pytest.raises(WebSearchError) as exc:
        await service.search("问题")

    assert "API Key 无效" in str(exc.value)


async def test_network_failure_becomes_web_search_error(context: AppContext) -> None:
    context.secrets.set_api_key("sk-test")

    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    service = make_service(context, AppSettings(web_search_provider="deepseek"), handler)

    with pytest.raises(WebSearchError) as exc:
        await service.search("问题")

    assert "无法连接网页搜索服务" in str(exc.value)


async def test_empty_query_is_rejected(context: AppContext) -> None:
    context.secrets.set_api_key("sk-test")
    service = make_service(
        context, AppSettings(web_search_provider="deepseek"), recording_handler(httpx.Response(200, json={}), [])
    )

    with pytest.raises(WebSearchError):
        await service.search("   ")


def test_parse_search_results_skips_malformed_and_respects_limit() -> None:
    payload = {
        "results": [
            {"title": "没有链接"},
            "not a dict",
            {"title": "好的", "url": "https://example.com/a", "snippet": "摘要"},
            {"title": "二", "url": "https://example.com/b"},
            {"title": "三", "url": "https://example.com/c"},
        ]
    }

    results = parse_search_results(payload, limit=2)

    assert [item.title for item in results] == ["好的", "二"]
    assert results[0].snippet == "摘要"
    assert parse_search_results({"results": "not a list"}, limit=5) == []


async def test_fetch_returns_title_and_markdown(context: AppContext) -> None:
    context.secrets.set_api_key("sk-test")
    seen: list[httpx.Request] = []
    service = make_service(
        context,
        AppSettings(web_search_provider="deepseek"),
        recording_handler(httpx.Response(200, json={"title": "示例文章", "content": "# 正文\n内容"}), seen),
    )

    page = await service.fetch("https://example.com/article")

    assert page.title == "示例文章"
    assert page.content.startswith("# 正文")
    assert str(seen[0].url) == "https://api.deepseek.com/v1/tools/fetch"
    assert json.loads(seen[0].content) == {"url": "https://example.com/article"}


async def test_fetch_without_content_is_reported(context: AppContext) -> None:
    context.secrets.set_api_key("sk-test")
    service = make_service(
        context,
        AppSettings(web_search_provider="deepseek"),
        recording_handler(httpx.Response(200, json={"title": "空页", "content": "  "}), []),
    )

    with pytest.raises(WebSearchError) as exc:
        await service.fetch("https://example.com/empty")

    assert "没有抓到正文" in str(exc.value)


@pytest.mark.parametrize(
    "url",
    ["ftp://example.com/a", "https://", "https://user:pass@example.com/a", "", "not-a-url"],
)
def test_validate_url_rejects_unsafe_addresses(url: str) -> None:
    with pytest.raises(WebSearchError):
        validate_url(url)


def test_validate_url_accepts_plain_http_url() -> None:
    assert validate_url(" https://example.com/a?b=1 ") == "https://example.com/a?b=1"


# --------------------------------------------------------------------------- #
# 教学服务：联网查证是岔路
# --------------------------------------------------------------------------- #


async def make_teaching(context: AppContext, settings: AppSettings) -> tuple[object, TeachingService, str]:
    harness = make_harness(context, settings=settings)
    assessments, planning, _ = build_services(harness)
    service = make_service(context, settings, recording_handler(httpx.Response(200, json=search_payload("结果一")), []))
    teaching = TeachingService(
        harness.repos,
        harness.state,
        harness.sessions,
        planning,
        assessments,
        lambda: settings,
        web_search=service,
    )
    subject_id = harness.new_subject()
    harness.state.transition(subject_id, SubjectState.PATH_REVIEW)
    create_path(harness, subject_id, node_count=2)
    planning.confirm(subject_id)
    harness.client.stream_script = [ScriptedResponse(events=text_events("讲解。"))]
    harness.client.blocking_script = [json_response("[]")]
    harness.client.stream_calls = 0
    harness.client.blocking_calls = 0
    await teaching.start(subject_id)
    return harness, teaching, subject_id


async def test_web_search_answers_with_sources_and_keeps_state(context: AppContext) -> None:
    settings = AppSettings(web_search_provider="deepseek")
    context.secrets.set_api_key("sk-test")
    harness, teaching, subject_id = await make_teaching(context, settings)
    before = harness.state.snapshot(subject_id)
    harness.client.stream_script = [ScriptedResponse(events=text_events("根据[1]，答案是……"))]
    harness.client.stream_calls = 0

    turn = await teaching.web_search(subject_id, "核函数是什么")

    assert turn.ok
    assert turn.phase == "web"
    assert [item.title for item in turn.sources] == ["结果一"]
    after = harness.state.snapshot(subject_id)
    assert after.pending_question == before.pending_question
    assert after.node_attempts == before.node_attempts
    assert after.last_action == before.last_action
    system = harness.client.calls[-1].messages[0]["content"]
    assert "核函数是什么" in system
    assert "结果一" in system
    conversation_id = harness.ctx.memories.conversation_id_for(subject_id, ConversationKind.TEACH)
    assert conversation_id is not None
    kinds = [envelope.kind for envelope in harness.ctx.memories.load(conversation_id).envelopes()]
    assert KIND_WEB in kinds


async def test_web_search_without_results_reports_error(context: AppContext) -> None:
    settings = AppSettings(web_search_provider="deepseek")
    context.secrets.set_api_key("sk-test")
    harness, teaching, subject_id = await make_teaching(context, settings)
    from app.services.learning.web_search import WebSearchService as Service

    teaching._web_search = Service(
        lambda: settings,
        context.secrets,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _request: httpx.Response(200, json={"results": []}))
        ),
    )
    harness.client.stream_calls = 0

    turn = await teaching.web_search(subject_id, "冷门问题")

    assert not turn.ok
    assert turn.error_category == "web_search"
    assert harness.client.stream_calls == 0


async def test_web_search_rejects_empty_query(context: AppContext) -> None:
    settings = AppSettings(web_search_provider="deepseek")
    context.secrets.set_api_key("sk-test")
    _harness, teaching, subject_id = await make_teaching(context, settings)

    turn = await teaching.web_search(subject_id, "  ")

    assert not turn.ok
    assert turn.error_category == "validation"


# --------------------------------------------------------------------------- #
# HTTP：/api/search/web 与 /teach/web
# --------------------------------------------------------------------------- #


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.split("\n\n"):
        lines = [line for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        event_type = ""
        payload: dict = {}
        for line in lines:
            if line.startswith("event:"):
                event_type = line[len("event:") :].strip()
            elif line.startswith("data:"):
                payload = json.loads(line[len("data:") :].strip())
        if event_type:
            events.append((event_type, payload))
    return events


@pytest.fixture
def api(env: dict[str, str]) -> Iterator[tuple[TestClient, FakeLlmClient, object]]:
    app = create_app(env)
    stub = FakeLlmClient()
    app.state.ctx.llm = stub  # type: ignore[assignment]
    stack = build_learning_stack(app.state.ctx)
    app.state.stack = stack
    # 替换网页搜索的底层连接：测试不能真的访问外网
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=search_payload("网页结果一", "网页结果二"))
            if request.url.path.endswith("/search")
            else httpx.Response(200, json={"title": "示例页", "content": "# 页面正文"})
        )
    )
    service = WebSearchService(
        lambda: app.state.ctx.settings, app.state.ctx.secrets, http_client=client
    )
    stack.web_search = service
    stack.teaching._web_search = service
    with TestClient(app) as http:
        yield http, stub, app


def _enable_search(app: object) -> None:
    ctx = app.state.ctx  # type: ignore[attr-defined]
    ctx.secrets.set_api_key("sk-test")
    saved = ctx.settings.model_copy(update={"web_search_provider": "deepseek"})
    ctx.settings_service.save(saved)
    ctx.refresh_settings(saved)
    app.state.stack.refresh_settings(saved)  # type: ignore[attr-defined]


def test_web_search_endpoint_returns_results(api: tuple[TestClient, FakeLlmClient, object]) -> None:
    client, _stub, app = api
    _enable_search(app)

    response = client.post("/api/search/web", json={"query": "核函数", "count": 2})

    assert response.status_code == 200
    payload = response.json()
    assert payload["provider"] == "deepseek"
    assert [item["title"] for item in payload["items"]] == ["网页结果一", "网页结果二"]
    assert payload["items"][0]["url"] == "https://example.com/0"


def test_web_search_endpoint_reports_disabled_provider(api: tuple[TestClient, FakeLlmClient, object]) -> None:
    client, _stub, _app = api

    response = client.post("/api/search/web", json={"query": "核函数"})

    assert response.status_code == 422
    assert "未开启网页搜索" in response.json()["detail"]


def test_teach_web_streams_answer_and_sources(api: tuple[TestClient, FakeLlmClient, object]) -> None:
    client, stub, app = api
    _enable_search(app)
    subject_id = client.post("/api/subjects", json={"title": "支持向量机"}).json()["subject"]["id"]
    assert client.post(f"/api/subjects/{subject_id}/assessment/skip").status_code == 200
    stub.blocking_script = [json_response(path_json(3))]
    stub.blocking_calls = 0
    assert client.post(f"/api/subjects/{subject_id}/path/generate").status_code == 200
    assert client.post(f"/api/subjects/{subject_id}/path/confirm").status_code == 200
    stub.stream_script = [ScriptedResponse(events=text_events("讲解。"))]
    stub.stream_calls = 0
    assert client.post(f"/api/subjects/{subject_id}/teach/start").status_code == 200
    before = client.get(f"/api/subjects/{subject_id}/state").json()["session"]
    stub.stream_script = [ScriptedResponse(events=text_events("根据[1]，可以这样理解。"))]
    stub.stream_calls = 0

    response = client.post(f"/api/subjects/{subject_id}/teach/web", json={"query": "核函数是什么"})

    assert response.status_code == 200
    events = _parse_sse(response.text)
    kinds = [kind for kind, _ in events]
    assert "token" in kinds and "sources" in kinds
    assert "node_state" not in kinds and "verdict" not in kinds
    sources = next(payload for kind, payload in events if kind == "sources")
    assert sources["items"][0]["url"] == "https://example.com/0"
    text = "".join(payload["text"] for kind, payload in events if kind == "token")
    assert "根据[1]" in text
    after = client.get(f"/api/subjects/{subject_id}/state").json()["session"]
    assert after["pending_question"] == before["pending_question"]
    assert after["node_attempts"] == before["node_attempts"]


def test_documents_endpoints_round_trip(api: tuple[TestClient, FakeLlmClient, object]) -> None:
    client, _stub, _app = api
    subject_id = client.post("/api/subjects", json={"title": "核方法"}).json()["subject"]["id"]

    uploaded = client.post(
        f"/api/subjects/{subject_id}/documents",
        files={"file": ("笔记.md", "# 核技巧\n把低维映射到高维。".encode(), "text/markdown")},
    )
    assert uploaded.status_code == 201
    document = uploaded.json()["document"]
    assert document["status"] == "parsed"
    assert document["parser"] == "local"
    assert document["usable"] is True
    assert "核技巧" in document["preview"]

    listed = client.get(f"/api/subjects/{subject_id}/documents").json()
    assert [item["id"] for item in listed["items"]] == [document["id"]]
    assert listed["limits"]["max_documents"] >= 1

    removed = client.delete(f"/api/subjects/{subject_id}/documents/{document['id']}")
    assert removed.status_code == 204
    assert client.get(f"/api/subjects/{subject_id}/documents").json()["items"] == []


def test_documents_upload_rejects_empty_file(api: tuple[TestClient, FakeLlmClient, object]) -> None:
    client, _stub, _app = api
    subject_id = client.post("/api/subjects", json={"title": "核方法"}).json()["subject"]["id"]

    response = client.post(
        f"/api/subjects/{subject_id}/documents",
        files={"file": ("empty.txt", b"", "text/plain")},
    )

    assert response.status_code == 422
    assert "空的" in response.json()["detail"]


def test_documents_url_endpoint_fetches_and_stores(api: tuple[TestClient, FakeLlmClient, object]) -> None:
    client, _stub, app = api
    _enable_search(app)
    subject_id = client.post("/api/subjects", json={"title": "核方法"}).json()["subject"]["id"]

    response = client.post(
        f"/api/subjects/{subject_id}/documents/url",
        json={"url": "https://example.com/page"},
    )

    assert response.status_code == 201
    document = response.json()["document"]
    assert document["source"] == "url"
    assert document["filename"] == "示例页"
    assert document["url"] == "https://example.com/page"
    assert "页面正文" in document["preview"]


def test_documents_url_endpoint_rejects_invalid_url(api: tuple[TestClient, FakeLlmClient, object]) -> None:
    client, _stub, _app = api
    subject_id = client.post("/api/subjects", json={"title": "核方法"}).json()["subject"]["id"]

    response = client.post(f"/api/subjects/{subject_id}/documents/url", json={"url": "ftp://example.com/a"})

    assert response.status_code == 422
