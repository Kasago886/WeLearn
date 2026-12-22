"""网页搜索与抓取（FR-1004、FR-1005）。

来源由设置项 ``web_search_provider`` 决定：

- ``off``（默认）：不联网，任何调用都直接报"未开启"；
- ``deepseek``：用 DeepSeek 的 ``/v1/tools/search`` 与 ``/v1/tools/fetch``，沿用模型接口的
  Key 与地址；
- ``custom``：用户自填一个**兼容 DeepSeek 同一形状**的地址（如自建聚合服务或 SearXNG 适配层），
  密钥单独保存（加密），地址以 ``/search``、``/fetch`` 结尾两个端点对外。

为什么不自己抓网页：抓取的合规、反爬与正文提取都要自己兜，而这两件事在自建服务或第三方
接口里通常已经有了。这里只负责"按用户选的来源调用并归一结果"。
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from app.infra.llm.client import shared_ssl_context
from app.infra.llm.errors import LlmError
from app.infra.logging.queue_logger import CHANNEL_APP, get_logger
from app.infra.secrets import WEB_SEARCH_SECRET, SecretStore
from app.infra.settings import AppSettings

DEFAULT_COUNT = 5
MAX_COUNT = 10
SEARCH_TIMEOUT_SECONDS = 30.0
MAX_URL_LENGTH = 8192
"""单个网页正文进入提示词前的上限：搜索结果本来就有摘要，正文只是补充。"""

MAX_PAGE_CHARS = 12000


class WebSearchError(RuntimeError):
    """网页搜索/抓取失败，消息面向用户。"""


@dataclass(frozen=True)
class WebResult:
    """一条搜索结果。"""

    title: str
    url: str
    snippet: str = ""
    summary: str = ""
    content: str = ""
    site_name: str = ""
    published_at: str = ""
    score: float | None = None


@dataclass(frozen=True)
class FetchedPage:
    """抓取到的单个网页。"""

    url: str
    title: str
    content: str


def validate_url(url: str) -> str:
    """收录网页前的地址校验：只要 http(s)、不许带账号密码（官方 fetch 接口同样如此）。"""
    value = (url or "").strip()
    if not value:
        raise WebSearchError("请填写网页地址。")
    if len(value) > MAX_URL_LENGTH:
        raise WebSearchError("网页地址太长。")
    if not value.startswith(("http://", "https://")):
        raise WebSearchError("网页地址必须以 http:// 或 https:// 开头。")
    parsed = httpx.URL(value)
    if not parsed.host:
        raise WebSearchError("网页地址里缺少主机名。")
    if parsed.username or parsed.password:
        raise WebSearchError("网页地址里不能带账号或密码。")
    return value


def parse_search_results(body: Mapping[str, Any], *, limit: int) -> list[WebResult]:
    """把 ``{results: [...]}`` 归一成 :class:`WebResult` 列表；畸形项直接跳过。"""
    raw = body.get("results")
    if not isinstance(raw, Sequence) or isinstance(raw, str):
        return []
    results: list[WebResult] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        url = item.get("url")
        title = item.get("title")
        if not isinstance(url, str) or not url:
            continue
        score = item.get("rerank_score")
        results.append(
            WebResult(
                title=title if isinstance(title, str) and title else url,
                url=url,
                snippet=_text(item.get("snippet")),
                summary=_text(item.get("summary")),
                content=_text(item.get("content")),
                site_name=_text(item.get("site_name")),
                published_at=_text(item.get("date")),
                score=float(score) if isinstance(score, int | float) else None,
            )
        )
        if len(results) >= limit:
            break
    return results


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


class WebSearchService:
    """按配置的来源搜索网页、抓取网页正文。"""

    def __init__(
        self,
        settings_provider: Callable[[], AppSettings],
        secrets: SecretStore,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings_provider
        self._secrets = secrets
        self._owns_client = http_client is None
        self._client = http_client
        self._log = get_logger(CHANNEL_APP)

    @property
    def http(self) -> httpx.AsyncClient:
        """懒创建客户端：构造 httpx 会解析 CA 证书包（本机实测 1.5s 以上），
        而"装了搜索服务却一次没搜"是常态（默认来源就是关闭）。"""
        if self._client is None:
            self._client = httpx.AsyncClient(
                follow_redirects=True,
                timeout=httpx.Timeout(SEARCH_TIMEOUT_SECONDS, connect=10.0),
                verify=shared_ssl_context(),
            )
        return self._client

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    # ------------------------------------------------------------------ #
    # 配置解析
    # ------------------------------------------------------------------ #

    def provider(self) -> str:
        return self._settings().web_search_provider

    def available(self) -> bool:
        """当前配置下能否搜索（供前端/健康检查灰掉入口）。"""
        settings = self._settings()
        if settings.web_search_provider == "off":
            return False
        if settings.web_search_provider == "custom":
            return bool(settings.web_search_base_url.strip())
        return self._secrets.has_api_key()

    def _endpoints(self) -> tuple[str, str, str | None]:
        """返回 ``(搜索地址, 抓取地址, 密钥)``。"""
        settings = self._settings()
        if settings.web_search_provider == "off":
            raise WebSearchError("未开启网页搜索：请在设置页选择搜索来源。")
        if settings.web_search_provider == "custom":
            base = settings.web_search_base_url.strip().rstrip("/")
            if not base:
                raise WebSearchError("未填写第三方搜索服务的地址。")
            if not base.startswith(("http://", "https://")):
                raise WebSearchError("搜索服务地址必须以 http:// 或 https:// 开头。")
            key = self._secrets.get_named_secret(WEB_SEARCH_SECRET)
            return f"{base}/search", f"{base}/fetch", key
        base = settings.base_url.strip().rstrip("/")
        if not base:
            raise WebSearchError("未配置模型接口地址。")
        # 官方把搜索接口放在 /v1/tools/ 下；地址本身已带 /v1 时不再重复拼一次
        tools = f"{base}/tools" if base.endswith("/v1") else f"{base}/v1/tools"
        key = self._secrets.get_api_key()
        if not key:
            raise WebSearchError("未配置 API Key，无法使用 DeepSeek 的搜索接口。")
        return f"{tools}/search", f"{tools}/fetch", key

    # ------------------------------------------------------------------ #
    # 对外接口
    # ------------------------------------------------------------------ #

    async def search(self, query: str, *, count: int = DEFAULT_COUNT) -> list[WebResult]:
        text = (query or "").strip()
        if not text:
            raise WebSearchError("请先输入搜索词。")
        url, _fetch_url, key = self._endpoints()
        limit = max(1, min(MAX_COUNT, count))
        body = {"query": text, "count": limit, "need_content": False}
        payload = await self._post(url, body, key)
        return parse_search_results(payload, limit=limit)

    async def fetch(self, url: str) -> FetchedPage:
        target = validate_url(url)
        _search_url, fetch_url, key = self._endpoints()
        payload = await self._post(fetch_url, {"url": target}, key)
        content = _text(payload.get("content")).strip()
        if not content:
            raise WebSearchError("这个网页没有抓到正文（可能需要登录，或站点拒绝了抓取）。")
        if len(content) > MAX_PAGE_CHARS:
            content = content[:MAX_PAGE_CHARS].rstrip() + "\n\n…（网页过长，已截断）"
        return FetchedPage(url=target, title=_text(payload.get("title")).strip() or target, content=content)

    # ------------------------------------------------------------------ #

    async def _post(self, url: str, body: Mapping[str, Any], key: str | None) -> Mapping[str, Any]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        try:
            response = await self.http.post(url, json=dict(body), headers=headers)
        except httpx.TimeoutException as exc:
            self._log.warning(f"网页搜索超时 url={url} {type(exc).__name__}")
            raise WebSearchError("网页搜索服务没有及时响应，请稍后重试。") from exc
        except httpx.HTTPError as exc:
            self._log.warning(f"网页搜索网络错误 url={url} {type(exc).__name__}: {exc}")
            raise WebSearchError("无法连接网页搜索服务，请检查网络或设置里的服务地址。") from exc

        if response.status_code >= 400:
            detail = response.text[:300]
            error = LlmError.from_status(response.status_code, detail=detail)
            self._log.warning(f"网页搜索失败 status={response.status_code} {error.user_message}")
            raise WebSearchError(f"网页搜索失败：{error.user_message}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise WebSearchError("网页搜索服务返回的不是合法 JSON。") from exc
        if not isinstance(payload, Mapping):
            raise WebSearchError("网页搜索服务返回的结构不符合预期。")
        return payload
