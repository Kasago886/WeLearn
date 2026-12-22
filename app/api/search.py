"""全局检索接口（T4.4，FR-803）与网页搜索（FR-1004）。

``q`` 未填写或只有空白时返回空结果：前端是边输入边请求，空串属于正常输入而不是错误。
"""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from app.api.deps import get_context, get_stack
from app.api.serializers import iso
from app.main_context import AppContext
from app.services.learning.search import (
    DEFAULT_LIMIT,
    AnswerHit,
    MessageHit,
    NoteHit,
    search,
)
from app.services.learning.stack import LearningStack
from app.services.learning.web_search import WebResult, WebSearchError

router = APIRouter(prefix="/api", tags=["search"])


def _note_payload(hit: NoteHit) -> dict[str, Any]:
    return {
        "subject_id": hit.subject_id,
        "subject_title": hit.subject_title,
        "node_id": hit.node_id,
        "node_title": hit.node_title,
        "snippet": hit.snippet,
        "updated_at": iso(hit.updated_at),
    }


def _answer_payload(hit: AnswerHit) -> dict[str, Any]:
    return {
        "subject_id": hit.subject_id,
        "subject_title": hit.subject_title,
        "node_id": hit.node_id,
        "node_title": hit.node_title,
        "verdict": hit.verdict,
        "snippet": hit.snippet,
        "created_at": iso(hit.created_at),
        "source": hit.source,
    }


def _message_payload(hit: MessageHit) -> dict[str, Any]:
    return {
        "subject_id": hit.subject_id,
        "subject_title": hit.subject_title,
        "conversation_kind": hit.conversation_kind,
        "role": hit.role,
        "snippet": hit.snippet,
        "created_at": iso(hit.created_at),
    }


@router.get("/search")
def search_everything(
    q: str = "",
    subject_id: str | None = None,
    limit: int = Query(default=DEFAULT_LIMIT, ge=1),
    ctx: AppContext = Depends(get_context),
) -> dict[str, Any]:
    """跨笔记、作答与对话消息检索。``limit`` 超过上限时按上限截断，而不是报错。"""
    results = search(ctx.db, query=q, subject_id=subject_id, limit=limit)
    return {
        "query": results.query,
        "total": results.total,
        "notes": [_note_payload(hit) for hit in results.notes],
        "answers": [_answer_payload(hit) for hit in results.answers],
        "messages": [_message_payload(hit) for hit in results.messages],
    }


class WebSearchRequest(BaseModel):
    """网页搜索（FR-1004）。"""

    query: str = Field(min_length=1, max_length=500)
    count: int = Field(default=5, ge=1, le=10)


def _web_result_payload(item: WebResult) -> dict[str, Any]:
    return {
        "title": item.title,
        "url": item.url,
        "snippet": item.snippet,
        "summary": item.summary,
        "site_name": item.site_name,
        "published_at": item.published_at,
    }


@router.post("/search/web")
async def search_web(
    payload: WebSearchRequest,
    stack: LearningStack = Depends(get_stack),
) -> dict[str, Any]:
    """网页搜索（FR-1004）：按设置里的来源调用，返回归一后的结果列表。"""
    try:
        results = await stack.web_search.search(payload.query, count=payload.count)
    except WebSearchError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    return {
        "provider": stack.web_search.provider(),
        "query": payload.query,
        "items": [_web_result_payload(item) for item in results],
    }
