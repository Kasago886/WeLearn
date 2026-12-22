"""本地文档解析（FR-1001）：能在本地抽出的文字就不交给远端接口。

为什么本地优先：远端解析按页计费，且解析结果只以 ``file_id`` 的形式存在——每次引用都要
重新给模型看一遍。本地能抽出的内容直接成为"资料正文"，只在提示词里带需要的片段，
这两笔开销都省掉了。

只覆盖确定的格式：纯文本与代码、PDF、DOCX、XLSX。其余（PPT、电子书、扫描件）交给
DeepSeek Files API 兜底（见 ``app.services.learning.documents``）。
"""

import html
import io
import re

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".csv",
        ".tsv",
        ".json",
        ".yaml",
        ".yml",
        ".xml",
        ".html",
        ".htm",
        ".log",
        ".ini",
        ".toml",
        # 代码：学习编程概念时上传源码是很自然的用法
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".go",
        ".java",
        ".kt",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".cs",
        ".rs",
        ".rb",
        ".php",
        ".sql",
        ".sh",
        ".bash",
        ".ps1",
        ".vue",
        ".css",
        ".scss",
    }
)
LOCAL_EXTENSIONS: frozenset[str] = TEXT_EXTENSIONS | {".pdf", ".docx", ".xlsx"}

MAX_TEXT_CHARS = 40000
"""单份资料最多保留的字符数。再多也不会被读进去，留着只是占库。"""

TRUNCATED_MARK = "\n\n…（内容过长，已截断）"

_HTML_DROP = re.compile(r"<(script|style)\b.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_TAG = re.compile(r"<[^>]+>")
_HTML_BLOCK = re.compile(r"</(p|div|li|tr|h[1-6]|br)>", re.IGNORECASE)


class ExtractError(ValueError):
    """解析失败（文件损坏、加密、格式不受支持等），消息面向用户。"""


def extension_of(filename: str) -> str:
    """取小写扩展名（含点）；没有扩展名返回空串。"""
    name = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    index = name.rfind(".")
    return name[index:].lower() if index > 0 else ""


def is_locally_supported(filename: str) -> bool:
    return extension_of(filename) in LOCAL_EXTENSIONS


def extract_text(filename: str, data: bytes) -> str:
    """把文件字节抽成纯文本；格式不支持或文件损坏时抛 :class:`ExtractError`。"""
    ext = extension_of(filename)
    if ext in TEXT_EXTENSIONS:
        text = _decode_text(data)
        if ext in {".html", ".htm"}:
            text = _strip_html(text)
    elif ext == ".pdf":
        text = _extract_pdf(data)
    elif ext == ".docx":
        text = _extract_docx(data)
    elif ext == ".xlsx":
        text = _extract_xlsx(data)
    else:
        raise ExtractError(f"本地不支持解析 {ext or '无扩展名'} 的文件。")

    text = text.strip()
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS].rstrip() + TRUNCATED_MARK
    return text


def _decode_text(data: bytes) -> str:
    """按 utf-8 → gb18030 → 容错替换的顺序解码。

    中文用户上传的 txt/csv 很多是 GBK：先试 utf-8 是因为它对非 UTF-8 字节必然抛错，
    不会把 GBK 文本"解成乱码却返回成功"。
    """
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _strip_html(text: str) -> str:
    text = _HTML_DROP.sub(" ", text)
    text = _HTML_BLOCK.sub("\n", text)
    text = _HTML_TAG.sub("", text)
    text = html.unescape(text)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _extract_pdf(data: bytes) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ExtractError("PDF 已加密，无法在本地解析。")
        parts = [(page.extract_text() or "").strip() for page in reader.pages]
    except ExtractError:
        raise
    except Exception as exc:  # pypdf 对损坏文件会抛各种异常
        raise ExtractError(f"PDF 解析失败：{type(exc).__name__}") from exc
    return "\n\n".join(part for part in parts if part)


def _extract_docx(data: bytes) -> str:
    import docx

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise ExtractError(f"DOCX 解析失败：{type(exc).__name__}") from exc

    lines: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            lines.append(text)
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def _extract_xlsx(data: bytes) -> str:
    from openpyxl import load_workbook

    try:
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:
        raise ExtractError(f"XLSX 解析失败：{type(exc).__name__}") from exc

    blocks: list[str] = []
    try:
        for sheet in workbook.worksheets:
            rows: list[str] = []
            for row in sheet.iter_rows(values_only=True):
                cells = ["" if cell is None else str(cell).strip() for cell in row]
                if any(cells):
                    rows.append("\t".join(cells))
            if rows:
                blocks.append(f"## {sheet.title}\n" + "\n".join(rows))
    finally:
        workbook.close()
    return "\n\n".join(blocks)
