"""Zero-dependency Office & Productivity engine for Windows desktop automation.

Supports:
- Native reading of .txt, .md, .csv, .tsv, .json, .yaml, .docx, .xlsx, .pptx
- Native creation of valid Office Open XML (.docx, .xlsx), Excel-friendly UTF-8-SIG .csv, and .md reports
- Deterministic tabular data statistics (sum, avg, min, max, filtering, group summaries)
- Local file search (by name/extension/age) and safe non-destructive folder organization preview
- Safe AST arithmetic calculator (no eval injection)
"""
from __future__ import annotations

import ast
import csv
import datetime as dt
import io
import math
import operator
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Sequence
from xml.sax.saxutils import escape as xml_escape

from .paths import data

# ---------------------------------------------------------------- Helpers

_WORD_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
_XLSX_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_PPTX_NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}

_TEXT_EXTS = frozenset({
    ".txt", ".md", ".log", ".json", ".yaml", ".yml", ".ini", ".cfg", ".py", ".js", ".ts", ".html", ".xml", ".sql",
})

_FILE_CATEGORIES: dict[str, tuple[str, ...]] = {
    "文档": (".doc", ".docx", ".pdf", ".txt", ".md", ".rtf", ".wps"),
    "表格": (".xls", ".xlsx", ".csv", ".tsv", ".et"),
    "演示文稿": (".ppt", ".pptx", ".dps"),
    "图片": (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg", ".ico"),
    "音视频": (".mp4", ".mkv", ".avi", ".mov", ".mp3", ".wav", ".flac"),
    "压缩包": (".zip", ".rar", ".7z", ".tar", ".gz"),
    "安装包与程序": (".exe", ".msi", ".msix", ".bat", ".cmd", ".ps1"),
    "代码与配置": (".py", ".js", ".ts", ".json", ".yaml", ".yml", ".html", ".css", ".sql"),
}


def _read_text_auto(path: Path, max_bytes: int = 512_000) -> str:
    raw = path.read_bytes()[:max_bytes]
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _col_letters_to_index(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha()).upper()
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def _index_to_col_letters(idx: int) -> str:
    n = idx + 1
    chars: list[str] = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def _resolve_user_path(raw: str) -> Path:
    text = str(raw or "").strip().strip('"').strip("'").strip("「」“”")
    aliases = {
        "桌面": Path.home() / "Desktop",
        "desktop": Path.home() / "Desktop",
        "文档": Path.home() / "Documents",
        "documents": Path.home() / "Documents",
        "下载": Path.home() / "Downloads",
        "downloads": Path.home() / "Downloads",
    }
    low = text.casefold()
    if low in aliases:
        return aliases[low]
    for prefix, base in aliases.items():
        if low.startswith(prefix + "/") or low.startswith(prefix + "\\"):
            return base / text[len(prefix) + 1:]
    p = Path(text).expanduser()
    if not p.is_absolute():
        for root in (Path.cwd(), Path.home() / "Desktop", Path.home() / "Documents", Path.home() / "Downloads"):
            cand = root / p
            if cand.exists():
                return cand
    return p


# ---------------------------------------------------------------- Readers

def read_docx(path: Path) -> str:
    """Extract paragraphs and tables from a .docx file using stdlib zipfile + XML."""
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("不是有效的 .docx 文档（缺少 word/document.xml）")
        root = ET.fromstring(zf.read("word/document.xml"))

    body = root.find("w:body", _WORD_NS)
    if body is None:
        return ""
    blocks: list[str] = []
    for child in body:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            txt = "".join(t.text or "" for t in child.findall(".//w:t", _WORD_NS)).strip()
            if txt:
                blocks.append(txt)
        elif tag == "tbl":
            for tr in child.findall(".//w:tr", _WORD_NS):
                cells = []
                for tc in tr.findall("./w:tc", _WORD_NS):
                    c_txt = "".join(t.text or "" for t in tc.findall(".//w:t", _WORD_NS)).strip()
                    cells.append(c_txt)
                if any(cells):
                    blocks.append(" | ".join(cells))
    return "\n".join(blocks)


def read_xlsx_rows(path: Path, *, sheet_name: str = "") -> tuple[str, list[list[str]]]:
    """Read rows from the selected (or first) worksheet of an .xlsx file."""
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            sst = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst.findall(".//s:si", _XLSX_NS):
                shared.append("".join(t.text or "" for t in si.findall(".//s:t", _XLSX_NS)))

        sheet_entries: list[tuple[str, str]] = []
        if "xl/workbook.xml" in names:
            wb = ET.fromstring(zf.read("xl/workbook.xml"))
            rels_map: dict[str, str] = {}
            if "xl/_rels/workbook.xml.rels" in names:
                rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
                for rel in rels:
                    rid = rel.attrib.get("Id", "")
                    tgt = rel.attrib.get("Target", "").lstrip("/")
                    if rid and tgt:
                        rels_map[rid] = tgt if tgt.startswith("xl/") else f"xl/{tgt}"
            for i, sh in enumerate(wb.findall(".//s:sheet", _XLSX_NS), 1):
                nm = sh.attrib.get("name", f"Sheet{i}")
                rid = next((v for k, v in sh.attrib.items() if k.endswith("}id") or k == "r:id"), "")
                target = rels_map.get(rid, f"xl/worksheets/sheet{i}.xml")
                if target in names:
                    sheet_entries.append((nm, target))

        if not sheet_entries:
            ws_files = sorted(n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
            sheet_entries = [(Path(w).stem, w) for w in ws_files]
        if not sheet_entries:
            raise ValueError("不是有效的 .xlsx 文件（未找到工作表）")

        chosen_name, chosen_path = sheet_entries[0]
        if sheet_name:
            for nm, sp in sheet_entries:
                if nm.casefold() == sheet_name.strip().casefold():
                    chosen_name, chosen_path = nm, sp
                    break

        ws_root = ET.fromstring(zf.read(chosen_path))
        rows: list[list[str]] = []
        for row_el in ws_root.findall(".//s:sheetData/s:row", _XLSX_NS):
            row_vals: list[str] = []
            for c_el in row_el.findall("./s:c", _XLSX_NS):
                ref = c_el.attrib.get("r", "")
                col_idx = _col_letters_to_index(ref) if ref else len(row_vals)
                while len(row_vals) < col_idx:
                    row_vals.append("")
                ctype = c_el.attrib.get("t", "")
                val = ""
                if ctype == "s":
                    v_el = c_el.find("./s:v", _XLSX_NS)
                    if v_el is not None and (v_el.text or "").isdigit():
                        sidx = int(v_el.text)
                        val = shared[sidx] if 0 <= sidx < len(shared) else ""
                elif ctype == "inlineStr":
                    val = "".join(t.text or "" for t in c_el.findall(".//s:t", _XLSX_NS))
                else:
                    v_el = c_el.find("./s:v", _XLSX_NS)
                    if v_el is not None and v_el.text is not None:
                        val = v_el.text
                    else:
                        f_el = c_el.find("./s:f", _XLSX_NS)
                        if f_el is not None and f_el.text:
                            val = "=" + f_el.text
                row_vals.append(val.strip())
            if any(cell != "" for cell in row_vals):
                rows.append(row_vals)
        return chosen_name, rows


def read_pptx(path: Path) -> str:
    """Extract slide-by-slide text from a .pptx deck."""
    with zipfile.ZipFile(path, "r") as zf:
        slides = sorted(
            (n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
            key=lambda s: int(re.search(r"slide(\d+)\.xml$", s).group(1)),
        )
        if not slides:
            raise ValueError("不是有效的 .pptx 文件（未找到幻灯片）")
        out: list[str] = []
        for idx, sname in enumerate(slides, 1):
            root = ET.fromstring(zf.read(sname))
            texts = [t.text.strip() for t in root.findall(".//a:t", _PPTX_NS) if (t.text or "").strip()]
            if texts:
                out.append(f"【第 {idx} 页】" + " ｜ ".join(texts))
        return "\n".join(out)


def read_csv_rows(path: Path) -> list[list[str]]:
    raw = _read_text_auto(path)
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    reader = csv.reader(io.StringIO(raw), delimiter=delimiter)
    return [[c.strip() for c in r] for r in reader if any(c.strip() for c in r)]


def read_document(path_str: str, *, max_chars: int = 3500) -> str:
    """Read a local office/text document and return a clean Chinese preview."""
    p = _resolve_user_path(path_str)
    if not p.exists() or not p.is_file():
        raise ValueError(f"找不到文件：{p}")
    ext = p.suffix.lower()
    if ext == ".docx":
        body = read_docx(p)
        header = f"【Word 文档】{p.name}（{len(body)} 字）"
    elif ext == ".xlsx":
        sheet, rows = read_xlsx_rows(p)
        preview = "\n".join(" | ".join(r) for r in rows[:40])
        body = f"工作表：{sheet}，共 {len(rows)} 行\n{preview}"
        header = f"【Excel 表格】{p.name}"
    elif ext == ".pptx":
        body = read_pptx(p)
        header = f"【PPT 演示文稿】{p.name}"
    elif ext in (".csv", ".tsv"):
        rows = read_csv_rows(p)
        preview = "\n".join(" | ".join(r) for r in rows[:40])
        body = f"共 {len(rows)} 行\n{preview}"
        header = f"【表格文件】{p.name}"
    elif ext in _TEXT_EXTS:
        body = _read_text_auto(p)
        header = f"【文本文档】{p.name}（{len(body)} 字）"
    else:
        raise ValueError(f"暂不支持直接解析 {ext or '无后缀'} 格式；支持 txt/md/csv/docx/xlsx/pptx")

    trimmed = body[:max_chars]
    suffix = "\n…（内容较长，已截断）" if len(body) > max_chars else ""
    return f"{header}\n{trimmed}{suffix}".strip()


# ---------------------------------------------------------------- Table Analysis

def _to_number(cell: str) -> float | None:
    s = str(cell or "").strip().replace(",", "").replace("￥", "").replace("$", "").replace("¥", "")
    if not s:
        return None
    pct = s.endswith("%")
    if pct:
        s = s[:-1].strip()
    try:
        val = float(s)
        return val / 100.0 if pct else val
    except ValueError:
        return None


def analyze_table(path_str: str, *, keyword: str = "", sheet_name: str = "") -> str:
    """Compute deterministic statistics (sum, avg, min, max, filter) on a CSV or XLSX file."""
    p = _resolve_user_path(path_str)
    if not p.exists() or not p.is_file():
        raise ValueError(f"找不到表格文件：{p}")
    ext = p.suffix.lower()
    if ext == ".xlsx":
        sh, rows = read_xlsx_rows(p, sheet_name=sheet_name)
        label = f"{p.name} [{sh}]"
    elif ext in (".csv", ".tsv"):
        rows = read_csv_rows(p)
        label = p.name
    else:
        raise ValueError("表格分析仅支持 .xlsx / .csv / .tsv 文件")

    if not rows:
        return f"【表格分析：{label}】表格为空。"

    headers = rows[0]
    data_rows = rows[1:]
    if keyword.strip():
        kw = keyword.strip().casefold()
        data_rows = [r for r in data_rows if any(kw in c.casefold() for c in r)]

    ncols = max(len(headers), max((len(r) for r in data_rows), default=0))
    headers = [headers[i] if i < len(headers) and headers[i] else f"列{i + 1}" for i in range(ncols)]

    lines = [
        f"【表格分析：{label}】",
        f"- 表头（{ncols} 列）：{' ｜ '.join(headers)}",
        f"- 数据行数：{len(data_rows)}" + (f"（按关键词「{keyword}」筛选）" if keyword.strip() else ""),
    ]

    num_stats: list[str] = []
    for col_i, h in enumerate(headers):
        vals = []
        for r in data_rows:
            if col_i < len(r):
                num = _to_number(r[col_i])
                if num is not None:
                    vals.append(num)
        if vals and len(vals) >= max(1, len(data_rows) // 3):
            total = sum(vals)
            avg = total / len(vals)
            num_stats.append(
                f"  • {h}（{len(vals)} 项）：合计={total:,.2f}，均值={avg:,.2f}，最小={min(vals):,.2f}，最大={max(vals):,.2f}"
            )
    if num_stats:
        lines.append("- 数值列统计：")
        lines.extend(num_stats)

    if data_rows:
        lines.append("- 前 5 行预览：")
        for idx, r in enumerate(data_rows[:5], 1):
            lines.append(f"  {idx}. " + " | ".join(r))
    return "\n".join(lines)


# ---------------------------------------------------------------- Writers (Valid OOXML)

def create_docx(path: str | Path, title: str, paragraphs: Sequence[str], *, table: Sequence[Sequence[str]] | None = None) -> Path:
    """Write a valid Microsoft Word / WPS compatible .docx document with zero third-party deps."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    body_parts: list[str] = []
    if title.strip():
        body_parts.append(
            "<w:p><w:pPr><w:pStyle w:val=\"Heading1\"/></w:pPr>"
            f"<w:r><w:rPr><w:b/><w:sz w:val=\"32\"/></w:rPr><w:t xml:space=\"preserve\">{xml_escape(title.strip())}</w:t></w:r></w:p>"
        )
    for para in paragraphs:
        text = str(para or "")
        body_parts.append(
            f"<w:p><w:r><w:t xml:space=\"preserve\">{xml_escape(text)}</w:t></w:r></w:p>"
        )
    if table:
        rows_xml = []
        for row in table:
            cells_xml = "".join(
                f"<w:tc><w:p><w:r><w:t xml:space=\"preserve\">{xml_escape(str(cell))}</w:t></w:r></w:p></w:tc>"
                for cell in row
            )
            rows_xml.append(f"<w:tr>{cells_xml}</w:tr>")
        body_parts.append("<w:tbl>" + "".join(rows_xml) + "</w:tbl>")

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body_parts)}<w:sectPr/></w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("word/document.xml", document_xml)
    return out


def create_xlsx(path: str | Path, rows: Sequence[Sequence[Any]], *, sheet_name: str = "Sheet1") -> Path:
    """Write a valid Excel/WPS compatible .xlsx workbook (numbers, strings, and '=...' formulas)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    safe_sheet = re.sub(r"[\[\]:*?/\\]", "_", sheet_name).strip()[:31] or "Sheet1"

    row_xml_parts: list[str] = []
    for r_idx, row in enumerate(rows, 1):
        cell_xmls: list[str] = []
        for c_idx, val in enumerate(row):
            coord = f"{_index_to_col_letters(c_idx)}{r_idx}"
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                cell_xmls.append(f'<c r="{coord}"><v>{val}</v></c>')
            else:
                s = str(val if val is not None else "")
                if s.startswith("=") and len(s) > 1:
                    cell_xmls.append(f'<c r="{coord}"><f>{xml_escape(s[1:])}</f></c>')
                else:
                    cell_xmls.append(
                        f'<c r="{coord}" t="inlineStr"><is><t xml:space="preserve">{xml_escape(s)}</t></is></c>'
                    )
        row_xml_parts.append(f'<row r="{r_idx}">{"".join(cell_xmls)}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{''.join(row_xml_parts)}</sheetData></worksheet>"
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{xml_escape(safe_sheet)}" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        "</Types>"
    )
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return out


def _eval_simple_xlsx_formula(formula: str, rows: list[list[str]]) -> float | None:
    """Evaluate common single-range Excel formulas (SUM/AVERAGE/MIN/MAX/COUNT) for cached <v>."""
    m = re.fullmatch(
        r"\s*(SUM|AVERAGE|AVG|MIN|MAX|COUNT)\s*\(\s*([A-Za-z]+)(\d+)\s*:\s*([A-Za-z]+)(\d+)\s*\)\s*",
        str(formula or "").lstrip("="),
        re.IGNORECASE,
    )
    if not m:
        return None
    fn, c1_s, r1_s, c2_s, r2_s = m.group(1).upper(), m.group(2), int(m.group(3)), m.group(4), int(m.group(5))
    c1, c2 = sorted((_col_letters_to_index(c1_s), _col_letters_to_index(c2_s)))
    r1, r2 = sorted((r1_s, r2_s))
    nums: list[float] = []
    for r_i in range(max(1, r1), min(len(rows), r2) + 1):
        row = rows[r_i - 1]
        for c_i in range(c1, min(len(row) - 1, c2) + 1):
            num = _to_number(row[c_i])
            if num is not None:
                nums.append(num)
    if fn == "COUNT":
        return float(len(nums))
    if not nums:
        return 0.0
    if fn == "SUM":
        return sum(nums)
    if fn in ("AVERAGE", "AVG"):
        return sum(nums) / len(nums)
    if fn == "MIN":
        return min(nums)
    if fn == "MAX":
        return max(nums)
    return None


def set_xlsx_cells(
    path: str | Path,
    updates: dict[str, Any],
    *,
    sheet_name: str = "",
) -> dict[str, Any]:
    """In-place zero-dependency .xlsx cell & formula updater preserving styles and other sheets.

    Example: `set_xlsx_cells("report.xlsx", {"A11": "=SUM(A1:A10)"})` writes both `<f>SUM(A1:A10)</f>`
    and the computed cached `<v>` value in Excel-compliant ascending row/column XML order.
    """
    p = _resolve_user_path(str(path))
    if not p.exists() or not p.is_file():
        raise ValueError(f"找不到工作簿文件：{p}")

    chosen_name, existing_rows = read_xlsx_rows(p, sheet_name=sheet_name)
    ns_uri = _XLSX_NS["s"]
    ET.register_namespace("", ns_uri)

    with zipfile.ZipFile(p, "r") as zin:
        entries = {name: zin.read(name) for name in zin.namelist()}

    # Locate target worksheet path inside ZIP
    target_ws = ""
    if "xl/workbook.xml" in entries:
        wb = ET.fromstring(entries["xl/workbook.xml"])
        rels_map: dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in entries:
            for rel in ET.fromstring(entries["xl/_rels/workbook.xml.rels"]):
                rid = rel.attrib.get("Id", "")
                tgt = rel.attrib.get("Target", "").lstrip("/")
                if rid and tgt:
                    rels_map[rid] = tgt if tgt.startswith("xl/") else f"xl/{tgt}"
        for i, sh in enumerate(wb.findall(".//s:sheet", _XLSX_NS), 1):
            nm = sh.attrib.get("name", f"Sheet{i}")
            rid = next((v for k, v in sh.attrib.items() if k.endswith("}id") or k == "r:id"), "")
            sp = rels_map.get(rid, f"xl/worksheets/sheet{i}.xml")
            if nm == chosen_name and sp in entries:
                target_ws = sp
                break
    if not target_ws:
        ws_files = sorted(n for n in entries if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
        if not ws_files:
            raise ValueError("不是有效的 .xlsx 文件（未找到工作表 XML）")
        target_ws = ws_files[0]

    ws_root = ET.fromstring(entries[target_ws])
    sheet_data = ws_root.find(f"{{{ns_uri}}}sheetData")
    if sheet_data is None:
        sheet_data = ET.SubElement(ws_root, f"{{{ns_uri}}}sheetData")

    row_map: dict[int, ET.Element] = {}
    for row_el in list(sheet_data.findall(f"{{{ns_uri}}}row")):
        r_attr = row_el.attrib.get("r", "")
        if r_attr.isdigit():
            row_map[int(r_attr)] = row_el

    computed_out: dict[str, Any] = {}
    for raw_ref, raw_val in updates.items():
        m_ref = re.fullmatch(r"\s*([A-Za-z]+)(\d+)\s*", str(raw_ref or ""))
        if not m_ref:
            raise ValueError(f"无效的单元格地址：{raw_ref}")
        col_str, row_num = m_ref.group(1).upper(), int(m_ref.group(2))
        coord = f"{col_str}{row_num}"
        col_idx = _col_letters_to_index(col_str)

        row_el = row_map.get(row_num)
        if row_el is None:
            row_el = ET.Element(f"{{{ns_uri}}}row", {"r": str(row_num)})
            row_map[row_num] = row_el
            inserted = False
            for i, existing_r in enumerate(list(sheet_data)):
                er = int(existing_r.attrib.get("r", "0") or 0)
                if er > row_num:
                    sheet_data.insert(i, row_el)
                    inserted = True
                    break
            if not inserted:
                sheet_data.append(row_el)

        # Find or create cell in ascending column order (preserving style attribute `s` if present)
        c_el = None
        for child in list(row_el):
            if child.attrib.get("r", "").upper() == coord:
                c_el = child
                break
        if c_el is None:
            c_el = ET.Element(f"{{{ns_uri}}}c", {"r": coord})
            inserted_c = False
            for i, child in enumerate(list(row_el)):
                if _col_letters_to_index(child.attrib.get("r", "")) > col_idx:
                    row_el.insert(i, c_el)
                    inserted_c = True
                    break
            if not inserted_c:
                row_el.append(c_el)
        else:
            style = c_el.attrib.get("s")
            c_el.clear()
            c_el.attrib["r"] = coord
            if style is not None:
                c_el.attrib["s"] = style

        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool) and math.isfinite(raw_val):
            v_el = ET.SubElement(c_el, f"{{{ns_uri}}}v")
            v_el.text = str(raw_val)
            computed_out[coord] = raw_val
        else:
            s_val = str(raw_val if raw_val is not None else "")
            if s_val.startswith("=") and len(s_val) > 1:
                expr = s_val[1:].strip()
                f_el = ET.SubElement(c_el, f"{{{ns_uri}}}f")
                f_el.text = expr
                calc = _eval_simple_xlsx_formula(expr, existing_rows)
                if calc is not None:
                    v_el = ET.SubElement(c_el, f"{{{ns_uri}}}v")
                    v_el.text = str(int(calc) if float(calc).is_integer() else round(calc, 6))
                    computed_out[coord] = {"formula": f"={expr}", "value": int(calc) if float(calc).is_integer() else round(calc, 6)}
                else:
                    computed_out[coord] = {"formula": f"={expr}", "value": None}
            else:
                c_el.attrib["t"] = "inlineStr"
                is_el = ET.SubElement(c_el, f"{{{ns_uri}}}is")
                t_el = ET.SubElement(is_el, f"{{{ns_uri}}}t")
                t_el.text = s_val
                computed_out[coord] = s_val

    entries[target_ws] = ET.tostring(ws_root, encoding="utf-8", xml_declaration=True)
    tmp_out = p.with_suffix(p.suffix + ".tmp")
    with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data_bytes in entries.items():
            zout.writestr(name, data_bytes)
    tmp_out.replace(p)
    return {"path": str(p.resolve()), "sheet": chosen_name, "updated": computed_out}


def create_csv(path: str | Path, rows: Sequence[Sequence[Any]]) -> Path:
    """Write UTF-8-SIG CSV so Chinese text opens cleanly in Excel."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        for row in rows:
            writer.writerow(["" if v is None else str(v) for v in row])
    return out


def create_office_report(
    kind: str,
    content: str,
    *,
    title: str = "",
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a structured weekly report / meeting minutes / summary in both .docx and .md."""
    raw = str(content or "").strip()
    if not raw:
        raise ValueError("请提供报告或会议纪要的核心要点")
    today = dt.date.today().isoformat()
    kind_label = {"weekly": "工作周报", "meeting": "会议纪要", "daily": "工作日报"}.get(kind, "办公文档")
    doc_title = title.strip() or f"{kind_label}（{today}）"

    items = [seg.strip(" -•*0123456789.、") for seg in re.split(r"[\n；;]+", raw) if seg.strip()]
    if kind == "meeting":
        paragraphs = [
            f"日期：{today}",
            "一、会议要点与结论：",
            *[f"  {i}. {it}" for i, it in enumerate(items, 1)],
            "二、后续待办与跟进：",
            "  • 请核对各事项负责人及截止时间。",
        ]
    elif kind == "weekly":
        paragraphs = [
            f"汇报日期：{today}",
            "一、本周完成事项：",
            *[f"  {i}. {it}" for i, it in enumerate(items, 1)],
            "二、下周工作计划：",
            "  • 持续推进重点项目并闭环遗留问题。",
        ]
    else:
        paragraphs = [f"日期：{today}", *[f"{i}. {it}" for i, it in enumerate(items, 1)]]

    out_dir = Path(output_dir) if output_dir else data("logs", "desktop", "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    stem = f"{kind}_{stamp}"
    docx_path = create_docx(out_dir / f"{stem}.docx", doc_title, paragraphs)
    md_path = out_dir / f"{stem}.md"
    md_path.write_text(f"# {doc_title}\n\n" + "\n".join(paragraphs) + "\n", encoding="utf-8-sig")
    return {
        "title": doc_title,
        "docx_path": str(docx_path),
        "md_path": str(md_path),
        "items": items,
    }


# ---------------------------------------------------------------- Local File Search & Organizer

def find_files(
    keyword: str = "",
    *,
    directory: str = "",
    ext: str = "",
    older_than_days: float | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Search files under user folders (Desktop/Documents/Downloads or target dir) safely."""
    roots: list[Path]
    if directory.strip():
        r = _resolve_user_path(directory)
        roots = [r] if r.exists() else []
    else:
        roots = [p for p in (Path.home() / "Desktop", Path.home() / "Documents", Path.home() / "Downloads") if p.exists()]

    kw = keyword.strip().casefold()
    ext_norm = ("." + ext.lstrip(".").casefold()) if ext.strip() else ""
    now_ts = time.time()
    hits: list[dict[str, Any]] = []

    for root in roots:
        try:
            for dirpath, dirnames, filenames in os.walk(root):
                # Keep walk responsive by skipping deep hidden/node_modules/git trees
                dirnames[:] = [d for d in dirnames if not d.startswith(".") and d.lower() not in {"node_modules", "__pycache__", ".venv"}]
                rel_depth = len(Path(dirpath).relative_to(root).parts)
                if rel_depth > 3:
                    dirnames[:] = []
                for fname in filenames:
                    if kw and kw not in fname.casefold():
                        continue
                    fp = Path(dirpath) / fname
                    if ext_norm and fp.suffix.lower() != ext_norm:
                        continue
                    try:
                        st = fp.stat()
                    except OSError:
                        continue
                    age_days = (now_ts - st.st_mtime) / 86400.0
                    if older_than_days is not None and age_days < older_than_days:
                        continue
                    hits.append({
                        "name": fname,
                        "path": str(fp),
                        "size": st.st_size,
                        "modified": dt.datetime.fromtimestamp(st.st_mtime, tz=dt.timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M"),
                        "age_days": round(age_days, 1),
                    })
                    if len(hits) >= limit * 3:
                        break
                if len(hits) >= limit * 3:
                    break
        except OSError:
            continue

    hits.sort(key=lambda r: r["modified"], reverse=True)
    return hits[:limit]


def organize_folder_preview(directory: str) -> str:
    """Produce a safe, read-only grouping plan for files in a folder (does NOT move/delete anything)."""
    root = _resolve_user_path(directory)
    if not root.exists() or not root.is_dir():
        raise ValueError(f"找不到文件夹：{root}")
    groups: dict[str, list[str]] = {}
    for entry in sorted(root.iterdir(), key=lambda p: p.name.casefold()):
        if not entry.is_file():
            continue
        ext = entry.suffix.lower()
        cat = "其他"
        for cname, exts in _FILE_CATEGORIES.items():
            if ext in exts:
                cat = cname
                break
        groups.setdefault(cat, []).append(entry.name)
    if not groups:
        return f"【目录整理预览：{root}】该目录下没有散落文件。"
    total = sum(len(v) for v in groups.values())
    lines = [f"【目录整理预览：{root}】共扫描 {total} 个文件（仅预览，未移动任何文件）："]
    for cname, files in sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True):
        sample = "、".join(files[:5]) + ("…" if len(files) > 5 else "")
        lines.append(f"- {cname}（{len(files)} 个）：{sample}")
    return "\n".join(lines)


# ---------------------------------------------------------------- Safe Calculator

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": lambda *xs: sum(xs),
    "avg": lambda *xs: sum(xs) / max(1, len(xs)),
    "sqrt": math.sqrt,
}


def safe_eval_math(expression: str) -> str:
    """Evaluate an arithmetic expression safely via AST (no eval/exec)."""
    raw = str(expression or "").strip()
    if not raw:
        raise ValueError("请输入要计算的算式")
    expr = (
        raw.replace("×", "*")
        .replace("÷", "/")
        .replace("（", "(")
        .replace("）", ")")
        .replace("，", ",")
        .replace("=", "")
        .strip()
    )
    expr = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100)", expr)
    if len(expr) > 200:
        raise ValueError("算式过长")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("幂指数过大")
            return float(_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            args = [_eval(a) for a in node.args]
            return float(_SAFE_FUNCS[node.func.id](*args))
        raise ValueError("包含不支持的运算符号")

    try:
        tree = ast.parse(expr, mode="eval")
        val = _eval(tree)
    except ZeroDivisionError as exc:
        raise ValueError("除数不能为 0") from exc
    except Exception as exc:
        raise ValueError(f"无法计算表达式「{raw}」：{exc}") from exc

    if math.isfinite(val) and abs(val - round(val)) < 1e-9:
        formatted = f"{int(round(val)):,}"
    else:
        formatted = f"{val:,.6f}".rstrip("0").rstrip(".")
    return f"{raw} = {formatted}"
