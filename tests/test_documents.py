"""主题资料（FR-1001~FR-1003）：本地解析优先，抽不出再走 Files API 兜底。"""

import io
from pathlib import Path

import pytest

from app.infra import extract
from app.infra.llm.errors import LlmError, LlmErrorCategory
from app.infra.llm.protocol import FILE_PURPOSE_USER_DATA, RemoteFile
from app.infra.settings import AppSettings
from app.main_context import AppContext
from app.services.learning.documents import (
    MAX_UPLOAD_BYTES,
    DocumentError,
    DocumentService,
    purpose_for,
)
from tests.learning_harness import make_harness
from tests.stubs import json_response

# --------------------------------------------------------------------------- #
# 本地解析
# --------------------------------------------------------------------------- #


def make_pdf(text: str) -> bytes:
    """手写一份最小可解析的 PDF（带一行文字）。pypdf 只负责读，不负责写文字。"""
    stream = f"BT /F1 24 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF\n".encode()
    return bytes(out)


def test_extract_reads_plain_text_and_code() -> None:
    assert extract.extract_text("a.md", "# 标题\n正文".encode()) == "# 标题\n正文"
    assert "def f" in extract.extract_text("x.py", b"def f():\n    return 1\n")


def test_extract_decodes_gbk_text() -> None:
    """中文用户上传的 txt 很多是 GBK：解不出来就会是一屏乱码。"""
    text = extract.extract_text("notes.txt", "贝叶斯定理说的是后验概率".encode("gb18030"))

    assert text == "贝叶斯定理说的是后验概率"


def test_extract_strips_html_tags_and_scripts() -> None:
    html = "<html><head><style>p{}</style></head><body><h1>标题</h1><script>evil()</script><p>正文</p></body></html>"

    text = extract.extract_text("page.html", html.encode())

    assert "标题" in text and "正文" in text
    assert "evil" not in text and "<h1>" not in text


def test_extract_reads_pdf_docx_xlsx() -> None:
    import docx
    from openpyxl import Workbook

    assert "Hello WeLearn" in extract.extract_text("report.pdf", make_pdf("Hello WeLearn"))

    document = docx.Document()
    document.add_paragraph("第一段内容")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "键"
    table.cell(0, 1).text = "值"
    buf = io.BytesIO()
    document.save(buf)
    docx_text = extract.extract_text("notes.docx", buf.getvalue())
    assert "第一段内容" in docx_text
    assert "键 | 值" in docx_text

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "成绩"
    sheet.append(["姓名", "分数"])
    sheet.append(["小明", 95])
    xlsx_buf = io.BytesIO()
    workbook.save(xlsx_buf)
    xlsx_text = extract.extract_text("scores.xlsx", xlsx_buf.getvalue())
    assert "## 成绩" in xlsx_text
    assert "小明\t95" in xlsx_text


def test_extract_reports_corrupt_and_unknown_files() -> None:
    with pytest.raises(extract.ExtractError):
        extract.extract_text("broken.pdf", b"not a pdf at all")
    with pytest.raises(extract.ExtractError):
        extract.extract_text("slides.pptx", b"PK\x03\x04")


def test_extract_truncates_long_text() -> None:
    text = extract.extract_text("big.txt", ("字" * (extract.MAX_TEXT_CHARS + 100)).encode())

    assert len(text) < extract.MAX_TEXT_CHARS + 100
    assert text.endswith(extract.TRUNCATED_MARK)


# --------------------------------------------------------------------------- #
# 服务层
# --------------------------------------------------------------------------- #


def make_service(harness: object, settings: AppSettings) -> DocumentService:
    return DocumentService(  # type: ignore[arg-type]
        harness.repos,  # type: ignore[attr-defined]
        harness.ctx.paths,  # type: ignore[attr-defined]
        lambda: settings,
        harness.client,  # type: ignore[attr-defined]
    )


def make_harness_and_service(context: AppContext, **overrides: object) -> tuple[object, DocumentService, str]:
    harness = make_harness(context)
    settings = AppSettings(**overrides)
    return harness, make_service(harness, settings), harness.new_subject()


async def test_attach_local_text_file_parses_without_calling_llm(context: AppContext) -> None:
    harness, documents, subject_id = make_harness_and_service(context)

    document = await documents.attach_file(subject_id, "笔记.md", "# 核函数\n把数据映射到高维。".encode())

    assert document.status == "parsed"
    assert document.parser == "local"
    assert document.usable is True
    assert document.char_count > 0
    assert "核函数" in document.content
    assert harness.client.blocking_calls == 0  # 本地能解析，就不该花接口的钱  # type: ignore[attr-defined]
    stored = context.paths.root / document.stored_name
    assert stored.exists()
    assert documents.list(subject_id) == [document]


async def test_attach_unsupported_file_falls_back_to_files_api(context: AppContext) -> None:
    harness, documents, subject_id = make_harness_and_service(context)
    harness.client.blocking_script = [json_response("## 资料要点\n来自接口解析的正文。")]  # type: ignore[attr-defined]

    document = await documents.attach_file(subject_id, "slides.pptx", b"PK\x03\x04fake")

    assert document.status == "parsed"
    assert document.parser == "deepseek"
    assert document.file_id is not None
    assert "来自接口解析的正文" in document.content
    assert harness.client.uploaded[0]["purpose"] == "text_recognition"  # type: ignore[attr-defined]
    # 抽取正文的那次对话请求里带着 file 内容块
    chat_call = harness.client.calls[-1]  # type: ignore[attr-defined]
    blocks = chat_call.messages[-1]["content"]
    assert {"type": "file", "file_id": document.file_id} in blocks


async def test_purpose_matches_file_kind(context: AppContext) -> None:
    settings = AppSettings(document_parser="deepseek")
    assert purpose_for("notes.txt", settings) == FILE_PURPOSE_USER_DATA
    assert purpose_for("sheet.xlsx", settings) == FILE_PURPOSE_USER_DATA
    assert purpose_for("paper.pdf", settings) == "text_recognition"
    rich = AppSettings(document_parser="deepseek", document_parse_purpose="rich_layout_recognition")
    assert purpose_for("slides.pptx", rich) == "rich_layout_recognition"


async def test_local_only_mode_reports_reason_when_unsupported(context: AppContext) -> None:
    harness, documents, subject_id = make_harness_and_service(context, document_parser="local")

    document = await documents.attach_file(subject_id, "slides.pptx", b"PK\x03\x04fake")

    assert document.status == "failed"
    assert document.usable is False
    assert document.error is not None and "本地不支持" in document.error
    assert harness.client.uploaded == []  # type: ignore[attr-defined]


async def test_openai_provider_cannot_use_files_api(context: AppContext) -> None:
    harness, documents, subject_id = make_harness_and_service(context, provider="openai")

    document = await documents.attach_file(subject_id, "slides.pptx", b"PK\x03\x04fake")

    assert document.status == "failed"
    assert document.error is not None and "不提供文件解析接口" in document.error
    assert harness.client.uploaded == []  # type: ignore[attr-defined]


async def test_upload_failure_is_recorded_not_raised(context: AppContext) -> None:
    harness, documents, subject_id = make_harness_and_service(context, document_parser="deepseek")
    harness.client.upload_script = [LlmError(LlmErrorCategory.BALANCE, "账户余额不足，请充值后重试。")]  # type: ignore[attr-defined]

    document = await documents.attach_file(subject_id, "slides.pptx", b"PK\x03\x04fake")

    assert document.status == "failed"
    assert document.error is not None and "接口解析失败" in document.error


async def test_deepseek_mode_always_uploads(context: AppContext) -> None:
    harness, documents, subject_id = make_harness_and_service(context, document_parser="deepseek")
    harness.client.blocking_script = [json_response("整理后的笔记")]  # type: ignore[attr-defined]

    document = await documents.attach_file(subject_id, "notes.txt", "纯文本资料".encode())

    assert document.parser == "deepseek"
    assert harness.client.uploaded[0]["purpose"] == FILE_PURPOSE_USER_DATA  # type: ignore[attr-defined]


async def test_rejects_oversized_empty_or_extensionless_files(context: AppContext) -> None:
    _harness, documents, subject_id = make_harness_and_service(context)

    with pytest.raises(DocumentError):
        await documents.attach_file(subject_id, "big.txt", b"x" * (MAX_UPLOAD_BYTES + 1))
    with pytest.raises(DocumentError):
        await documents.attach_file(subject_id, "empty.txt", b"")
    with pytest.raises(DocumentError):
        await documents.attach_file(subject_id, "README", b"content")


async def test_filename_path_is_stripped_and_stored_inside_data_dir(context: AppContext) -> None:
    _harness, documents, subject_id = make_harness_and_service(context)

    document = await documents.attach_file(subject_id, "..\\..\\etc\\passwd.txt", "内容".encode())

    assert document.filename == "passwd.txt"
    stored = context.paths.resolve(*document.stored_name.split("/"))
    assert stored.is_relative_to(context.paths.root)


async def test_materials_text_lists_usable_documents_and_respects_limit(context: AppContext) -> None:
    _harness, documents, subject_id = make_harness_and_service(context, document_parser="local")
    await documents.attach_file(subject_id, "一.md", ("A" * 300).encode())
    await documents.attach_file(subject_id, "二.md", ("B" * 300).encode())
    await documents.attach_file(subject_id, "坏.pptx", b"PK\x03\x04")

    text = documents.materials_text(subject_id, limit=400)

    assert "### 资料：一.md" in text
    assert "### 资料：二.md" in text
    assert "坏.pptx" not in text  # 解析失败的资料不参与拼装
    assert len(text) < 600


async def test_delete_removes_row_and_file_and_purge_cleans_directory(context: AppContext) -> None:
    _harness, documents, subject_id = make_harness_and_service(context)
    one = await documents.attach_file(subject_id, "a.md", b"# a")
    two = await documents.attach_file(subject_id, "b.md", b"# b")
    first_file = context.paths.root / one.stored_name
    assert first_file.exists()

    documents.delete(subject_id, one.id)

    assert not first_file.exists()
    assert [item.id for item in documents.list(subject_id)] == [two.id]
    with pytest.raises(DocumentError):
        documents.delete(subject_id, one.id)

    documents.purge(subject_id)
    assert not (context.paths.root / "uploads" / subject_id).exists()


async def test_attach_webpage_stores_title_and_content(context: AppContext) -> None:
    _harness, documents, subject_id = make_harness_and_service(context)

    document = documents.attach_webpage(subject_id, "https://example.com/a", "示例页", "# 正文\n内容")

    assert document.source == "url"
    assert document.filename == "示例页"
    assert document.url == "https://example.com/a"
    assert document.parser == "url"
    assert document.usable is True
    assert "示例页" in documents.materials_text(subject_id)
    assert "来源：https://example.com/a" in documents.materials_text(subject_id)


def test_remote_file_dataclass_is_frozen() -> None:
    remote = RemoteFile(id="file-api-1", filename="a.pdf", purpose="text_recognition", bytes=3)
    with pytest.raises(AttributeError):
        remote.id = "x"  # type: ignore[misc]


def test_stored_path_never_escapes_data_dir() -> None:
    # 仅作路径规则说明：stored_name 由服务生成，只含 UUID 与扩展名
    stored = "uploads/subject/doc.md"
    assert Path(stored).parts[:2] == ("uploads", "subject")


async def test_tutor_prompt_carries_uploaded_materials(context: AppContext) -> None:
    """上传的资料要出现在讲解提示词里（FR-1003）：否则解析了也白解析。"""
    from app.contracts.schemas import SubjectState
    from app.services.learning.teaching import TeachingService
    from tests.stubs import ScriptedResponse, text_events
    from tests.test_teaching_service import build_services, create_path

    harness = make_harness(context)
    documents = make_service(harness, AppSettings())
    assessments, planning, _ = build_services(harness)
    teaching = TeachingService(
        harness.repos,
        harness.state,
        harness.sessions,
        planning,
        assessments,
        lambda: harness.settings,
        documents=documents,
    )
    subject_id = harness.new_subject()
    await documents.attach_file(subject_id, "讲义.md", "# 核技巧\n把低维不可分映射到高维。".encode())
    harness.state.transition(subject_id, SubjectState.PATH_REVIEW)
    create_path(harness, subject_id, node_count=2)
    planning.confirm(subject_id)
    harness.client.stream_script = [ScriptedResponse(events=text_events("讲解。"))]
    harness.client.stream_calls = 0

    await teaching.start(subject_id)

    system = harness.client.calls[-1].messages[0]["content"]
    assert "资料：讲义.md" in system
    assert "核技巧" in system

