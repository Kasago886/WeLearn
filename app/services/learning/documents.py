"""主题资料（FR-1001~FR-1003）：上传文件、收录网页，把正文喂给提示词。

解析顺序（设置项 ``document_parser``）：

- ``auto``（默认）：先用本地解析（纯文本/代码/PDF/DOCX/XLSX），抽不出文字再走
  DeepSeek Files API；
- ``local``：只用本地，抽不出就如实报告失败原因；
- ``deepseek``：一律走 Files API。

走 Files API 时，文档在服务端解析完只返回 ``file_id``、下载不到正文。这里紧接着用一次
对话请求把文档内容整理成笔记存下来（:data:`~app.prompts.DOC_EXTRACT`）：之后拼提示词
只带必要的片段，而不是每轮都把整份文档作为 ``file`` 块重发一遍。
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from app.contracts.schemas import LlmPurpose
from app.infra import extract
from app.infra.llm.errors import LlmError
from app.infra.llm.protocol import (
    FILE_PURPOSE_RICH,
    FILE_PURPOSE_USER_DATA,
    BlockingResult,
    RemoteFile,
)
from app.infra.logging.queue_logger import CHANNEL_APP, get_logger
from app.infra.paths import DataPaths
from app.infra.settings import AppSettings
from app.prompts import DOC_EXTRACT, render
from app.services.learning.entities import Subject, SubjectDocument
from app.services.learning.repository import DomainRepositories, new_id
from app.services.llm.usage import UsageRecorder

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
"""单个上传文件上限。原样留一份在数据目录里，太大只会把盘占满。"""

MAX_DOCUMENTS_PER_SUBJECT = 20
"""每个主题的资料份数上限：提示词容量有限，再多也拼不进去。"""

MAX_MATERIALS_CHARS = 6000
"""拼进提示词的总字数上限（所有资料合计）。超出只带前几份，避免把上下文顶满。"""

PREVIEW_CHARS = 200
"""列表里回显的正文开头长度。"""

UPLOAD_DIR = "uploads"
"""原文件相对数据根目录的存放位置：``uploads/<subject_id>/<文档 id><扩展名>``。"""

REMOTE_TIMEOUT_SECONDS = 300
"""Files API 上传 + 解析的超时（官方：上传 120 秒、解析 120 秒）。"""


class DocumentError(RuntimeError):
    """面向用户的资料错误（格式不支持、太多、内容为空等）。"""


class LlmBridge(Protocol):
    """资料解析需要的两项能力：上传文件（FR-1002）与一次抽取正文的对话调用。"""

    async def upload_file(
        self,
        *,
        filename: str,
        data: bytes,
        purpose: str,
        timeout_seconds: int | None = None,
    ) -> RemoteFile: ...

    async def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        thinking: bool = True,
        reasoning_effort: str = "high",
        max_tokens: int = 8192,
        json_object: bool = False,
        purpose: LlmPurpose = LlmPurpose.TEACH,
        timeout_seconds: int | None = None,
    ) -> BlockingResult: ...


@dataclass(frozen=True)
class Parsed:
    """一次解析的结果：正文、解析器与失败原因。"""

    content: str = ""
    parser: str = "local"
    status: str = "parsed"
    file_id: str | None = None
    purpose: str | None = None
    error: str | None = None


def _clean_filename(filename: str) -> str:
    """只取文件名本身：上传方给的名字可能带着路径（``..\\..\\etc\\passwd``）。"""
    name = (filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    name = name.replace("\x00", "")
    if not name:
        raise DocumentError("文件名不能为空。")
    if len(name) > 200:
        raise DocumentError("文件名太长（最多 200 个字符）。")
    return name


def purpose_for(filename: str, settings: AppSettings) -> str:
    """按格式选 Files API 的 ``purpose``。

    纯文本、表格与电子书归 ``user_data``（官方按这类文件不收解析费）；文档类按用户选的精度走。
    """
    ext = extract.extension_of(filename)
    if ext in extract.TEXT_EXTENSIONS or ext in {".xlsx", ".xls", ".epub", ".mobi"}:
        return FILE_PURPOSE_USER_DATA
    if settings.document_parse_purpose == "rich_layout_recognition":
        return FILE_PURPOSE_RICH
    return "text_recognition"


class DocumentService:
    """主题资料的上传、解析与拼装。"""

    def __init__(
        self,
        repos: DomainRepositories,
        paths: DataPaths,
        settings_provider: Callable[[], AppSettings],
        llm: LlmBridge,
        *,
        usage: UsageRecorder | None = None,
    ) -> None:
        self._repos = repos
        self._paths = paths
        self._settings = settings_provider
        self._llm = llm
        self._usage = usage
        self._log = get_logger(CHANNEL_APP)

    # ------------------------------------------------------------------ #
    # 读取
    # ------------------------------------------------------------------ #

    def list(self, subject_id: str) -> list[SubjectDocument]:
        return self._repos.documents.list_for_subject(subject_id)

    def get(self, subject_id: str, document_id: str) -> SubjectDocument:
        document = self._repos.documents.get(document_id)
        if document is None or document.subject_id != subject_id:
            raise DocumentError("资料不存在或已被删除。")
        return document

    def materials_text(self, subject_id: str, *, limit: int = MAX_MATERIALS_CHARS) -> str:
        """把可用的资料正文拼成一段"参考资料"文本；没有资料时返回空串。

        截断按资料先后顺序进行，超出的部分标注省略，避免模型把半句话当完整结论。
        """
        documents = [item for item in self._repos.documents.list_for_subject(subject_id) if item.usable]
        if not documents:
            return ""
        parts: list[str] = []
        remaining = limit
        for document in documents:
            if remaining <= 0:
                break
            body = document.content.strip()
            head = f"### 资料：{document.filename}"
            if document.url:
                head += f"（来源：{document.url}）"
            piece = body[:remaining]
            remaining -= len(piece)
            if len(piece) < len(body):
                piece += "\n…（以下省略）"
            parts.append(f"{head}\n{piece}")
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ #
    # 写入：上传文件
    # ------------------------------------------------------------------ #

    async def attach_file(
        self,
        subject_id: str,
        filename: str,
        data: bytes,
        *,
        mime: str = "",
    ) -> SubjectDocument:
        subject = self._require_subject(subject_id)
        name = _clean_filename(filename)
        ext = extract.extension_of(name)
        if not ext:
            raise DocumentError("文件没有扩展名，无法判断格式。")
        if not data:
            raise DocumentError("文件是空的，没有可解析的内容。")
        if len(data) > MAX_UPLOAD_BYTES:
            limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
            raise DocumentError(f"文件太大（上限 {limit_mb} MB）。")
        if len(self._repos.documents.list_for_subject(subject_id)) >= MAX_DOCUMENTS_PER_SUBJECT:
            raise DocumentError(f"每个主题最多保留 {MAX_DOCUMENTS_PER_SUBJECT} 份资料，先删掉一些再上传。")

        document_id = new_id()
        stored_name = f"{UPLOAD_DIR}/{subject_id}/{document_id}{ext}"
        target = self._paths.ensure_parent(self._paths.resolve(*stored_name.split("/")))
        target.write_bytes(data)

        parsed = await self._parse(name, data, subject)
        document = self._repos.documents.create(
            document_id=document_id,
            subject_id=subject_id,
            source="file",
            filename=name,
            mime=mime or "",
            size_bytes=len(data),
            stored_name=stored_name,
            parser=parsed.parser,
            status=parsed.status,
            file_id=parsed.file_id,
            purpose=parsed.purpose,
            url=None,
            content=parsed.content,
            error=parsed.error,
        )
        self._log.info(
            f"资料已保存 subject={subject_id} doc={document_id} parser={parsed.parser} "
            f"status={parsed.status} chars={len(parsed.content)}"
        )
        return document

    def attach_webpage(self, subject_id: str, url: str, title: str, content: str) -> SubjectDocument:
        """把抓取到的网页存成资料（抓取本身由网页搜索服务完成，见 :mod:`web_search`）。"""
        self._require_subject(subject_id)
        if len(self._repos.documents.list_for_subject(subject_id)) >= MAX_DOCUMENTS_PER_SUBJECT:
            raise DocumentError(f"每个主题最多保留 {MAX_DOCUMENTS_PER_SUBJECT} 份资料，先删掉一些再添加。")
        body = content.strip()
        if len(body) > extract.MAX_TEXT_CHARS:
            body = body[: extract.MAX_TEXT_CHARS].rstrip() + extract.TRUNCATED_MARK
        return self._repos.documents.create(
            document_id=new_id(),
            subject_id=subject_id,
            source="url",
            filename=(title.strip() or url)[:300],
            mime="text/markdown",
            size_bytes=len(body.encode("utf-8")),
            stored_name="",
            parser="url",
            status="parsed",
            file_id=None,
            purpose=None,
            url=url[:1000],
            content=body,
            error=None,
        )

    def delete(self, subject_id: str, document_id: str) -> None:
        removed = self._repos.documents.delete(subject_id, document_id)
        if removed is None:
            raise DocumentError("资料不存在或已被删除。")
        self._remove_stored(removed.stored_name)

    def purge(self, subject_id: str) -> None:
        """主题被删除后清掉磁盘上的原文件（数据库行由仓储的级联删除处理）。"""
        directory = self._paths.resolve(UPLOAD_DIR, subject_id)
        if not directory.exists():
            return
        for file in sorted(directory.rglob("*"), reverse=True):
            if file.is_file():
                file.unlink(missing_ok=True)
            elif file.is_dir():
                file.rmdir()
        directory.rmdir()

    # ------------------------------------------------------------------ #
    # 内部：解析
    # ------------------------------------------------------------------ #

    async def _parse(self, filename: str, data: bytes, subject: Subject) -> Parsed:
        settings = self._settings()
        local_error = ""

        if settings.document_parser != "deepseek":
            try:
                text = extract.extract_text(filename, data)
            except extract.ExtractError as exc:
                local_error = str(exc)
            else:
                if text.strip():
                    return Parsed(content=text, parser="local", status="parsed")
                local_error = "文件里没有可提取的文字（可能是空文件或扫描件）。"
        else:
            local_error = "已设置为「只用接口解析」。"

        if settings.document_parser == "local":
            return Parsed(parser="local", status="failed", error=local_error)
        if settings.provider.value != "deepseek":
            reason = "当前接口类型不提供文件解析接口，只有本地可解析的格式可用。"
            return Parsed(parser="local", status="failed", error=f"{local_error} {reason}".strip())

        return await self._parse_remote(filename, data, subject, settings)

    async def _parse_remote(
        self, filename: str, data: bytes, subject: Subject, settings: AppSettings
    ) -> Parsed:
        purpose = purpose_for(filename, settings)
        try:
            remote: RemoteFile = await self._llm.upload_file(
                filename=filename, data=data, purpose=purpose, timeout_seconds=REMOTE_TIMEOUT_SECONDS
            )
        except LlmError as exc:
            return Parsed(
                parser="deepseek",
                status="failed",
                purpose=purpose,
                error=f"接口解析失败：{exc.user_message}",
            )

        try:
            content = await self._extract_remote_text(filename, remote, subject, settings)
        except LlmError as exc:
            return Parsed(
                parser="deepseek",
                status="failed",
                file_id=remote.id,
                purpose=purpose,
                error=f"文件已上传，但没能取到可用的文字内容：{exc.user_message}",
            )
        if not content.strip():
            return Parsed(
                parser="deepseek",
                status="failed",
                file_id=remote.id,
                purpose=purpose,
                error="接口解析成功，但整理出的内容为空；请换一份可读的文件再试。",
            )
        return Parsed(content=content, parser="deepseek", status="parsed", file_id=remote.id, purpose=purpose)

    async def _extract_remote_text(
        self, filename: str, remote: RemoteFile, subject: Subject, settings: AppSettings
    ) -> str:
        """用一次对话请求把 ``file_id`` 里的文档内容整理成笔记（关闭思考，只求抽取）。"""
        prompt = render(DOC_EXTRACT, subject_title=subject.title, filename=filename)
        messages: list[dict[str, object]] = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "请按系统提示整理这份资料。"},
                    {"type": "file", "file_id": remote.id},
                ],
            },
        ]
        chat = self._llm.chat
        result = await chat(
            model=settings.model_default,
            messages=messages,
            thinking=False,
            reasoning_effort="low",
            max_tokens=settings.max_tokens,
            json_object=False,
            purpose=LlmPurpose.TEACH,
            timeout_seconds=max(settings.timeout_seconds, 120),
        )
        content = result.content.strip()
        if len(content) > extract.MAX_TEXT_CHARS:
            content = content[: extract.MAX_TEXT_CHARS].rstrip() + extract.TRUNCATED_MARK
        if self._usage is not None:
            self._usage.record(
                LlmPurpose.TEACH,
                settings.model_default,
                getattr(result, "usage", None),
                subject_id=subject.id,
            )
        return content

    def _require_subject(self, subject_id: str) -> Subject:
        subject = self._repos.subjects.get(subject_id)
        if subject is None:
            raise KeyError(f"主题不存在: {subject_id}")
        return subject

    def _remove_stored(self, stored_name: str) -> None:
        if not stored_name:
            return
        try:
            path = self._paths.resolve(*stored_name.split("/"))
        except Exception:  # 老数据里可能存着越界路径：拒绝删除，不动文件系统
            self._log.warning(f"资料存储路径不安全，已跳过删除: {stored_name}")
            return
        path.unlink(missing_ok=True)
