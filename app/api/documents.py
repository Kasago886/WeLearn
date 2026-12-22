"""主题资料接口（FR-1001~FR-1003）：上传文件、收录网页、列出与删除。

上传与收录都要先做解析/抓取，属于耗时操作，因此这里的端点返回 JSON 而不是 SSE：
没有流式文本可看，用户要的只是"好了没有、正文有多少字、失败了为什么"。
"""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from app.api.deps import get_stack, require_subject
from app.api.serializers import document_payload
from app.services.learning.documents import (
    MAX_DOCUMENTS_PER_SUBJECT,
    MAX_UPLOAD_BYTES,
    DocumentError,
    DocumentService,
)
from app.services.learning.stack import LearningStack
from app.services.learning.web_search import WebSearchError, validate_url

router = APIRouter(prefix="/api/subjects", tags=["documents"])


class UrlRequest(BaseModel):
    """收录一个网页（FR-1003）。"""

    url: str = Field(min_length=1, max_length=2000)


def _service(stack: LearningStack) -> DocumentService:
    return stack.documents


@router.get("/{subject_id}/documents")
def list_documents(subject_id: str, stack: LearningStack = Depends(get_stack)) -> dict[str, Any]:
    require_subject(stack, subject_id)
    items = [document_payload(item) for item in _service(stack).list(subject_id)]
    return {
        "items": items,
        "limits": {"max_documents": MAX_DOCUMENTS_PER_SUBJECT, "max_bytes": MAX_UPLOAD_BYTES},
    }


@router.post("/{subject_id}/documents", status_code=status.HTTP_201_CREATED)
async def upload_document(
    subject_id: str,
    file: Annotated[UploadFile, File()],
    stack: LearningStack = Depends(get_stack),
) -> dict[str, Any]:
    """上传一份资料（FR-1001）。解析失败也返回 201：资料已保存，失败原因在 ``document.error``。"""
    require_subject(stack, subject_id)
    try:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
            raise DocumentError(f"文件太大（上限 {limit_mb} MB）。")
        document = await _service(stack).attach_file(
            subject_id,
            file.filename or "",
            data,
            mime=file.content_type or "",
        )
    except DocumentError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    return {"document": document_payload(document)}


@router.post("/{subject_id}/documents/url", status_code=status.HTTP_201_CREATED)
async def add_document_url(
    subject_id: str,
    payload: UrlRequest,
    stack: LearningStack = Depends(get_stack),
) -> dict[str, Any]:
    """收录一个网页作为资料（FR-1003）。抓取由网页搜索来源完成。"""
    require_subject(stack, subject_id)
    try:
        url = validate_url(payload.url)
        page = await stack.web_search.fetch(url)
        document = _service(stack).attach_webpage(subject_id, page.url, page.title, page.content)
    except (DocumentError, WebSearchError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    return {"document": document_payload(document)}


@router.delete("/{subject_id}/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    subject_id: str,
    document_id: str,
    stack: LearningStack = Depends(get_stack),
) -> None:
    require_subject(stack, subject_id)
    try:
        _service(stack).delete(subject_id, document_id)
    except DocumentError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
