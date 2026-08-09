"""多格式文档文本提取（txt/md/pdf/docx/pptx/xlsx），解析异常统一抛 ValueError。"""
import logging
from io import BytesIO
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_EXTS = {".txt", ".md", ".pdf", ".docx", ".pptx", ".xlsx"}


def extract_text(filename: str, raw: bytes) -> str:
    """按扩展名提取纯文本；未知后缀或解析异常抛 ValueError（中文错误信息，含文件名）。"""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(
            f"不支持的文件类型: {ext or '(无扩展名)'}，文件名: {filename}，"
            f"仅支持 {sorted(SUPPORTED_EXTS)}"
        )
    try:
        if ext in (".txt", ".md"):
            # 编码回退：先 utf-8 strict，失败再 gbk（replace 兜底），与 datasets.py 一致
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError:
                return raw.decode("gbk", errors="replace")
        if ext == ".pdf":
            return _extract_pdf(raw)
        if ext == ".docx":
            return _extract_docx(raw)
        if ext == ".pptx":
            return _extract_pptx(raw)
        return _extract_xlsx(raw)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"文件解析失败: {filename} - {exc}") from exc


def _extract_pdf(raw: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(raw))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _extract_docx(raw: bytes) -> str:
    from docx import Document

    doc = Document(BytesIO(raw))
    parts = [p.text for p in doc.paragraphs if p.text]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def _extract_pptx(raw: bytes) -> str:
    from pptx import Presentation

    pres = Presentation(BytesIO(raw))
    parts = []
    for slide in pres.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                text = "\n".join(p.text for p in shape.text_frame.paragraphs)
                if text:
                    parts.append(text)
            if shape.has_table:
                for row in shape.table.rows:
                    parts.append("\t".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def _extract_xlsx(raw: bytes) -> str:
    from openpyxl import load_workbook

    wb = load_workbook(BytesIO(raw), read_only=True)
    try:
        parts = []
        for ws in wb.worksheets:
            for row in ws.iter_rows():
                cells = ["" if cell.value is None else str(cell.value) for cell in row]
                if any(cells):
                    parts.append("\t".join(cells))
        return "\n".join(parts)
    finally:
        wb.close()


def has_meaningful_text(text: str, threshold: float = 0.5) -> bool:
    """过滤空白与替换符（\ufffd）后有效字符占比；过低判定为扫描件/乱码。"""
    if not text:
        return False
    meaningful = sum(1 for ch in text if not ch.isspace() and ch != "\ufffd")
    return meaningful / len(text) >= threshold
