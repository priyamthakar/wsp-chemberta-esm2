"""Build Elsevier Computational Biology and Chemistry (CB&C) submission DOCX bundle.

Applies uniform manuscript typography and embeds native Microsoft Word Zotero
CSL citation fields (ADDIN ZOTERO_ITEM CSL_CITATION), a live Zotero bibliography
(ADDIN ZOTERO_BIBL), and ZOTERO_PREF_1 configured for Elsevier Harvard style:
- A4 page (210 x 297 mm), 2.54 cm margins, 1.25 cm header/footer.
- Times New Roman 12 pt black everywhere (no theme fonts, no blue headings,
  no empty spacer paragraphs).
- Justified 1.5 line spacing body (1.15 Abstract), 0 pt before / 6 pt after.
- Inline tables with bold caption above, 100% width Table Grid (0.5 pt borders,
  no shading), repeated bold header row, bold-italic Table note below.
- Embedded 300-dpi PNG figures with bold title + regular description below.
- Generates:
    * paper/cbc/CBC_Manuscript.docx (with native Zotero citation fields + ZOTERO_BIBL)
    * paper/cbc/CBC_Highlights.docx (asserts <= 85 chars per bullet)
    * paper/cbc/CBC_Supporting_Information.docx (Tables S1-S7)
    * paper/cbc/CBC_Cover_Letter.docx
"""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
CBC = Path(__file__).resolve().parent

BLACK = RGBColor(0x00, 0x00, 0x00)
INLINE_TOKEN_RE = re.compile(
    r"(\*\*\*[^*\n]+?\*\*\*|\*\*[^*\n]+?\*\*|\*[^*\n]+?\*|`[^`\n]+?`|\^[a-zA-Z0-9])"
)
PAREN_CITE_RE = re.compile(r"\(([^()]*,\s*(?:19|20)\d{2}[^()]*)\)")
NARR_CITE_RE = re.compile(
    r"\b([A-Z][A-Za-zÀ-ÿ\-]+(?:\s+and\s+[A-Z][A-Za-zÀ-ÿ\-]+|\s+et\s+al\.)?)\s*\(((?:19|20)\d{2})\)"
)


def load_zotero_db() -> tuple[dict[str, dict], dict[tuple[str, str], str]]:
    """Load real Zotero item keys/URIs & CSL itemData from paper/cbc/zotero_item_map.json."""
    zpath = CBC / "zotero_item_map.json"
    if not zpath.exists():
        return {}, {}
    items = json.loads(zpath.read_text(encoding="utf-8"))["items"]
    lookup: dict[tuple[str, str], str] = {}
    for bk, info in items.items():
        item = info["itemData"]
        yr = str(item["issued"]["date-parts"][0][0])
        fam = item["author"][0].get("family") or item["author"][0].get("literal")
        lookup[(fam.lower(), yr)] = bk
    return items, lookup


ZOTERO_ITEMS, ZOTERO_LOOKUP = load_zotero_db()
ZOTERO_CITE_COUNTER = 0
ZOTERO_CITED_KEYS: set[str] = set()


def _set_run_font(run, *, bold=None, italic=None, size_pt=12, superscript=False):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.font.color.rgb = BLACK
    if superscript:
        run.font.superscript = True
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), "Times New Roman")
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if qn(attr) in rFonts.attrib:
            del rFonts.attrib[qn(attr)]
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def _append_fld_char(p, fld_type: str):
    r = p.add_run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), fld_type)
    r._r.append(fld)


def _append_instr_text(p, instr: str):
    r = p.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = instr
    r._r.append(it)


def _append_zotero_cite_field(
    p,
    keys: list[str],
    display_text: str,
    *,
    suppress_author: bool = False,
    base_bold=False,
    base_italic=False,
    size_pt=12,
):
    """Emit a native Word complex field carrying ADDIN ZOTERO_ITEM CSL_CITATION metadata."""
    global ZOTERO_CITE_COUNTER
    ZOTERO_CITE_COUNTER += 1
    ZOTERO_CITED_KEYS.update(keys)

    citation_items = []
    for k in keys:
        zinfo = ZOTERO_ITEMS[k]
        ci: dict = {
            "id": zinfo["zotero_key"],
            "uris": [zinfo["uri"]],
            "itemData": zinfo["itemData"],
        }
        if suppress_author:
            ci["suppress-author"] = True
        citation_items.append(ci)

    cid = hashlib.md5(f"{','.join(keys)}:{ZOTERO_CITE_COUNTER}:{display_text}".encode()).hexdigest()[:10]
    payload = {
        "citationID": cid,
        "properties": {
            "formattedCitation": display_text,
            "plainCitation": display_text,
            "noteIndex": 0,
        },
        "citationItems": citation_items,
        "schema": "https://github.com/citation-style-language/schema/raw/master/csl-citation.json",
    }
    instr = " ADDIN ZOTERO_ITEM CSL_CITATION " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + " "
    _append_fld_char(p, "begin")
    _append_instr_text(p, instr)
    _append_fld_char(p, "separate")
    r = p.add_run(display_text)
    _set_run_font(r, bold=base_bold, italic=base_italic, size_pt=size_pt)
    _append_fld_char(p, "end")


def _add_plain_with_zotero(p, text: str, *, enable_zotero: bool, base_bold=False, base_italic=False, size_pt=12):
    if not enable_zotero or not ZOTERO_LOOKUP:
        if text:
            r = p.add_run(text)
            _set_run_font(r, bold=base_bold, italic=base_italic, size_pt=size_pt)
        return

    # Collect non-overlapping parenthetical and narrative citation spans
    spans: list[tuple[int, int, list[str], str, bool]] = []
    for m in PAREN_CITE_RE.finditer(text):
        parts = [part.strip() for part in m.group(1).split(";")]
        keys = []
        ok = True
        for part in parts:
            cm = re.match(
                r"^([A-Z][A-Za-zÀ-ÿ\-]+)(?:\s+and\s+[A-Z][A-Za-zÀ-ÿ\-]+|\s+et\s+al\.)?,\s*((?:19|20)\d{2})$",
                part,
            )
            if not cm:
                ok = False
                break
            k = ZOTERO_LOOKUP.get((cm.group(1).lower(), cm.group(2)))
            if not k:
                ok = False
                break
            keys.append(k)
        if ok and keys:
            spans.append((m.start(), m.end(), keys, m.group(0), False))

    for m in NARR_CITE_RE.finditer(text):
        # Skip if already inside a parenthetical span
        if any(s <= m.start() < e for s, e, *_ in spans):
            continue
        first_surname = re.split(r"\s+", m.group(1))[0].lower()
        k = ZOTERO_LOOKUP.get((first_surname, m.group(2)))
        if k:
            # Keep author text outside; turn "(YYYY)" into a suppress-author Zotero field
            yr_start = m.start(2) - 1
            yr_end = m.end(2) + 1
            spans.append((yr_start, yr_end, [k], f"({m.group(2)})", True))

    spans.sort(key=lambda x: x[0])
    pos = 0
    for s, e, keys, disp, sup_auth in spans:
        if s < pos:
            continue
        if s > pos:
            r = p.add_run(text[pos:s])
            _set_run_font(r, bold=base_bold, italic=base_italic, size_pt=size_pt)
        _append_zotero_cite_field(
            p,
            keys,
            disp,
            suppress_author=sup_auth,
            base_bold=base_bold,
            base_italic=base_italic,
            size_pt=size_pt,
        )
        pos = e
    if pos < len(text):
        r = p.add_run(text[pos:])
        _set_run_font(r, bold=base_bold, italic=base_italic, size_pt=size_pt)


def add_formatted_runs(p, text: str, *, base_bold=False, base_italic=False, size_pt=12, enable_zotero=False):
    """Parse lightweight markdown (**bold**, *italic*, ***bold-italic***, `code`, ^a superscripts) recursively + optional Zotero fields."""
    pos = 0
    for m in INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            _add_plain_with_zotero(
                p,
                text[pos:m.start()],
                enable_zotero=enable_zotero,
                base_bold=base_bold,
                base_italic=base_italic,
                size_pt=size_pt,
            )
        tok = m.group(0)
        if tok.startswith("***") and tok.endswith("***"):
            add_formatted_runs(p, tok[3:-3], base_bold=True, base_italic=True, size_pt=size_pt, enable_zotero=enable_zotero)
        elif tok.startswith("**") and tok.endswith("**"):
            add_formatted_runs(p, tok[2:-2], base_bold=True, base_italic=base_italic, size_pt=size_pt, enable_zotero=enable_zotero)
        elif tok.startswith("*") and tok.endswith("*"):
            add_formatted_runs(p, tok[1:-1], base_bold=base_bold, base_italic=True, size_pt=size_pt, enable_zotero=enable_zotero)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            _set_run_font(r, bold=base_bold, italic=base_italic, size_pt=size_pt)
        elif tok.startswith("^") and len(tok) == 2:
            r = p.add_run(tok[1])
            _set_run_font(r, bold=base_bold, italic=base_italic, size_pt=size_pt, superscript=True)
        pos = m.end()
    if pos < len(text):
        _add_plain_with_zotero(
            p,
            text[pos:],
            enable_zotero=enable_zotero,
            base_bold=base_bold,
            base_italic=base_italic,
            size_pt=size_pt,
        )


def init_house_doc() -> Document:
    """Create A4 document with uniform Times New Roman 12 pt black style sheet."""
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)
    sec.header_distance = Cm(1.25)
    sec.footer_distance = Cm(1.25)

    for style_name in ("Normal", "Heading 1", "Heading 2", "Heading 3", "List Bullet"):
        if style_name not in doc.styles:
            continue
        st = doc.styles[style_name]
        st.font.name = "Times New Roman"
        st.font.size = Pt(12)
        st.font.color.rgb = BLACK
        rPr = st._element.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts")
            rPr.insert(0, rFonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rFonts.set(qn(attr), "Times New Roman")
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            if qn(attr) in rFonts.attrib:
                del rFonts.attrib[qn(attr)]

    norm = doc.styles["Normal"].paragraph_format
    norm.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    norm.line_spacing = 1.5
    norm.space_before = Pt(0)
    norm.space_after = Pt(6)
    norm.first_line_indent = Pt(0)

    h1 = doc.styles["Heading 1"]
    h1.font.bold = True
    h1.font.italic = False
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h1.paragraph_format.space_before = Pt(18)
    h1.paragraph_format.space_after = Pt(4)
    h1.paragraph_format.line_spacing = 1.5
    h1.paragraph_format.keep_with_next = True

    h2 = doc.styles["Heading 2"]
    h2.font.bold = True
    h2.font.italic = False
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2.paragraph_format.space_before = Pt(12)
    h2.paragraph_format.space_after = Pt(3)
    h2.paragraph_format.line_spacing = 1.5
    h2.paragraph_format.keep_with_next = True

    h3 = doc.styles["Heading 3"]
    h3.font.bold = True
    h3.font.italic = True
    h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h3.paragraph_format.space_before = Pt(12)
    h3.paragraph_format.space_after = Pt(3)
    h3.paragraph_format.line_spacing = 1.5
    h3.paragraph_format.keep_with_next = True

    return doc


def set_table_grid_and_width(table, ncols: int):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tblPr = table._tbl.tblPr
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), "5000")
    tblW.set(qn("w:type"), "pct")
    tblPr.append(tblW)
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def add_markdown_table(doc: Document, caption: str, table_md: str, note: str | None = None, *, enable_zotero=False):
    p_cap = doc.add_paragraph(style="Normal")
    p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_cap.paragraph_format.space_before = Pt(5)
    p_cap.paragraph_format.space_after = Pt(3)
    p_cap.paragraph_format.line_spacing = 1.15
    p_cap.paragraph_format.keep_with_next = True
    clean_cap = caption.replace("**", "")
    add_formatted_runs(p_cap, clean_cap, base_bold=True, size_pt=12, enable_zotero=False)

    lines = [ln.strip() for ln in table_md.splitlines() if ln.strip()]
    headers = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]
    ncols = len(headers)

    tbl = doc.add_table(rows=1 + len(rows), cols=ncols)
    set_table_grid_and_width(tbl, ncols)

    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))

    for c_idx, htext in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        add_formatted_runs(p, htext, base_bold=True, size_pt=12, enable_zotero=False)

    for r_idx, rdata in enumerate(rows, start=1):
        tbl.rows[r_idx]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for c_idx in range(ncols):
            val = rdata[c_idx] if c_idx < len(rdata) else ""
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2)
            add_formatted_runs(p, val, base_bold=False, size_pt=12, enable_zotero=enable_zotero)

    if note:
        p_note = doc.add_paragraph(style="Normal")
        p_note.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_note.paragraph_format.space_before = Pt(5)
        p_note.paragraph_format.space_after = Pt(3)
        p_note.paragraph_format.line_spacing = 1.15
        clean_note = note.strip()
        if clean_note.startswith("*") and clean_note.endswith("*"):
            clean_note = clean_note[1:-1]
        add_formatted_runs(p_note, clean_note, base_bold=True, base_italic=True, size_pt=12, enable_zotero=False)


def inject_zotero_document_prefs(docx_path: Path):
    """Inject ZOTERO_PREF_1 (Elsevier Harvard CSL style) into docProps/custom.xml."""
    zotero_pref_xml = (
        '<data data-version="3" zotero-version="7.0.0">'
        '<session id="lnpdbwsp01"/>'
        '<style id="http://www.zotero.org/styles/elsevier-harvard" locale="en-US" hasBibliography="1" bibliographyStyleHasBeenSet="1"/>'
        '<prefs>'
        '<pref name="fieldType" value="Field"/>'
        '<pref name="automaticJournalAbbreviations" value="true"/>'
        '</prefs>'
        '</data>'
    )
    custom_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/custom-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
        '<property fmtid="{D5CDD505-2E9C-101B-9397-08002B2CF9AE}" pid="2" name="ZOTERO_PREF_1">'
        f'<vt:lpwstr>{xml_escape(zotero_pref_xml)}</vt:lpwstr>'
        '</property>'
        '</Properties>'
    )
    tmp = docx_path.with_suffix(".docx.tmp")
    with zipfile.ZipFile(docx_path, "r") as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "docProps/custom.xml":
                continue
            if item.filename == "[Content_Types].xml":
                ct = data.decode("utf-8")
                if "/docProps/custom.xml" not in ct:
                    ct = ct.replace(
                        "</Types>",
                        '<Override PartName="/docProps/custom.xml" '
                        'ContentType="application/vnd.openxmlformats-officedocument.custom-properties+xml"/></Types>',
                    )
                data = ct.encode("utf-8")
            elif item.filename == "_rels/.rels":
                rels = data.decode("utf-8")
                if "docProps/custom.xml" not in rels:
                    rels = rels.replace(
                        "</Relationships>",
                        '<Relationship Id="rIdZoteroPref" '
                        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/custom-properties" '
                        'Target="docProps/custom.xml"/></Relationships>',
                    )
                data = rels.encode("utf-8")
            zout.writestr(item, data)
        zout.writestr("docProps/custom.xml", custom_xml.encode("utf-8"))
    tmp.replace(docx_path)


def build_manuscript_docx():
    global ZOTERO_CITE_COUNTER, ZOTERO_CITED_KEYS
    ZOTERO_CITE_COUNTER = 0
    ZOTERO_CITED_KEYS = set()

    md = (CBC / "CBC_Manuscript.md").read_text(encoding="utf-8")
    body_md, refs_md = md.split("\n## References\n")
    ref_blocks = [b.strip() for b in re.split(r"\n\s*\n", refs_md.strip()) if b.strip()]

    doc = init_house_doc()
    blocks = [b.strip() for b in re.split(r"\n\s*\n", body_md.strip()) if b.strip()]

    in_abstract = False
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if b.startswith("# "):
            p = doc.add_paragraph(style="Normal")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.15
            add_formatted_runs(p, b[2:].strip(), base_bold=True, size_pt=12)
            i += 1
            continue
        if i <= 3 and b.startswith("[Author"):
            p = doc.add_paragraph(style="Normal")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(10)
            add_formatted_runs(p, b, base_bold=True, size_pt=12)
            i += 1
            continue
        if b.startswith("## "):
            heading = b[3:].strip()
            in_abstract = heading.lower() == "abstract"
            p = doc.add_paragraph(style="Heading 1")
            add_formatted_runs(p, heading, base_bold=True, size_pt=12)
            i += 1
            continue
        if b.startswith("### "):
            in_abstract = False
            p = doc.add_paragraph(style="Heading 2")
            add_formatted_runs(p, b[4:].strip(), base_bold=True, size_pt=12)
            i += 1
            continue
        if b.startswith("**Table "):
            table_md = blocks[i + 1]
            assert table_md.startswith("|"), f"Expected table after {b[:40]}"
            note = None
            step = 2
            if i + 2 < len(blocks) and blocks[i + 2].startswith("*Table note."):
                note = blocks[i + 2]
                step = 3
            add_markdown_table(doc, b, table_md, note, enable_zotero=True)
            i += step
            continue
        if b.startswith("!["):
            m = re.match(r"!\[[^\]]*\]\(([^)]+)\)", b)
            img_path = CBC / m.group(1)
            cap = blocks[i + 1]
            assert cap.startswith("**Figure "), f"Expected caption after {b}"
            p_img = doc.add_paragraph(style="Normal")
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(6)
            p_img.paragraph_format.space_after = Pt(4)
            p_img.paragraph_format.keep_with_next = True
            width_in = 4.6 if "collateral" in img_path.name else 6.1
            p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

            p_cap = doc.add_paragraph(style="Normal")
            p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p_cap.paragraph_format.space_before = Pt(0)
            p_cap.paragraph_format.space_after = Pt(8)
            add_formatted_runs(p_cap, cap, size_pt=12, enable_zotero=False)
            i += 2
            continue

        p = doc.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.15 if in_abstract else 1.5
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6)
        add_formatted_runs(p, b, size_pt=12, enable_zotero=(not in_abstract))
        if b.startswith("**Keywords:**"):
            in_abstract = False
        i += 1

    # Emit References heading + live ADDIN ZOTERO_BIBL field wrapping the reference entries
    p_rh = doc.add_paragraph(style="Heading 1")
    add_formatted_runs(p_rh, "References", base_bold=True, size_pt=12)

    bibl_instr = ' ADDIN ZOTERO_BIBL {"uncited":[],"omitted":[],"custom":[]} CSL_BIBLIOGRAPHY '
    for r_idx, rb in enumerate(ref_blocks):
        p = doc.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.35)
        if r_idx == 0 and ZOTERO_ITEMS:
            _append_fld_char(p, "begin")
            _append_instr_text(p, bibl_instr)
            _append_fld_char(p, "separate")
        add_formatted_runs(p, rb, size_pt=12, enable_zotero=False)
        if r_idx == len(ref_blocks) - 1 and ZOTERO_ITEMS:
            _append_fld_char(p, "end")

    out = CBC / "CBC_Manuscript.docx"
    doc.save(out)
    if ZOTERO_ITEMS:
        inject_zotero_document_prefs(out)
    print(
        f"wrote {out} ({out.stat().st_size / 1024:.1f} KB; "
        f"{ZOTERO_CITE_COUNTER} live Zotero citation fields, {len(ZOTERO_CITED_KEYS)}/{len(ZOTERO_ITEMS)} unique refs + ZOTERO_BIBL)"
    )


def build_highlights_docx():
    md = (CBC / "CBC_Highlights.md").read_text(encoding="utf-8")
    bullets = [ln[2:].strip() for ln in md.splitlines() if ln.startswith("- ")]
    assert 3 <= len(bullets) <= 5, f"Expected 3-5 highlights, got {len(bullets)}"
    for b in bullets:
        assert len(b) <= 85, f"Highlight exceeds 85 chars ({len(b)}): {b}"

    doc = init_house_doc()
    p_h = doc.add_paragraph(style="Heading 1")
    add_formatted_runs(p_h, "Highlights", base_bold=True, size_pt=12)
    for b in bullets:
        p = doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(4)
        add_formatted_runs(p, b, size_pt=12)
    out = CBC / "CBC_Highlights.docx"
    doc.save(out)
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KB; {len(bullets)} bullets, max {max(len(b) for b in bullets)} chars)")


def build_cover_letter_docx():
    md = (CBC / "CBC_Cover_Letter.md").read_text(encoding="utf-8")
    doc = init_house_doc()
    blocks = [b.strip() for b in re.split(r"\n\s*\n", md.strip()) if b.strip()]
    for b in blocks:
        lines = [ln.rstrip() for ln in b.splitlines()]
        if all(re.match(r"^\d+\.\s+", ln) for ln in lines):
            for ln in lines:
                p = doc.add_paragraph(style="Normal")
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.left_indent = Inches(0.25)
                p.paragraph_format.space_after = Pt(4)
                add_formatted_runs(p, ln, size_pt=12)
        else:
            p = doc.add_paragraph(style="Normal")
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if len(lines) > 1 else WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(6)
            for idx, ln in enumerate(lines):
                if idx > 0:
                    p.add_run("\n")
                add_formatted_runs(p, ln.rstrip(" "), size_pt=12)
    out = CBC / "CBC_Cover_Letter.docx"
    doc.save(out)
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


def _latex_math_to_unicode(text: str) -> str:
    """Convert inline $...$ LaTeX expressions in SI markdown to clean Unicode typography."""
    sub_map = str.maketrans("0123456789.,", "₀₁₂₃₄₅₆₇₈₉.,")
    sup_map = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")

    def _conv(m: re.Match[str]) -> str:
        s = m.group(1)
        s = s.replace(r"\mathrm{WB}", "WB").replace(r"\mathrm{col,195}", "col,195")
        s = s.replace(r"\mathrm{col}", "col").replace(r"\mathrm{hyd}", "hyd")
        s = s.replace(r"\mathrm{MAE}", "MAE")
        s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
        s = s.replace(r"\times", "×").replace(r"\Delta", "Δ").replace(r"\rho", "ρ")
        s = s.replace(r"\alpha", "α").replace(r"\lambda", "λ").replace(r"\ell", "ℓ")
        s = s.replace(r"\in", "∈").replace(r"\log", "log").replace(r"\|", "‖")
        # Handle _2^2 or _{...} and ^{...}
        s = re.sub(r"_\{([0-9.,]+)\}", lambda x: x.group(1).translate(sub_map), s)
        s = re.sub(r"_\{([^}]+)\}", r"_\1", s)
        s = re.sub(r"_([0-9])", lambda x: x.group(1).translate(sub_map), s)
        s = re.sub(r"\^\{([0-9+\-]+)\}", lambda x: x.group(1).translate(sup_map), s)
        s = re.sub(r"\^([0-9])", lambda x: x.group(1).translate(sup_map), s)
        return s

    return re.sub(r"\$([^$\n]+)\$", _conv, text)


def build_si_md_and_docx():
    si_md_out = CBC / "CBC_Supporting_Information.md"
    adapted = _latex_math_to_unicode(si_md_out.read_text(encoding="utf-8"))

    doc = init_house_doc()
    blocks = [b.strip() for b in re.split(r"\n\s*\n", adapted.strip()) if b.strip()]
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if b == "---":
            i += 1
            continue
        if b.startswith("# "):
            p = doc.add_paragraph(style="Normal")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_formatted_runs(p, b[2:].strip(), base_bold=True, size_pt=12)
            i += 1
            continue
        if b.startswith("## "):
            p = doc.add_paragraph(style="Heading 1")
            add_formatted_runs(p, b[3:].strip(), base_bold=True, size_pt=12)
            i += 1
            continue
        if b.startswith("### "):
            p = doc.add_paragraph(style="Heading 2")
            add_formatted_runs(p, b[4:].strip(), base_bold=True, size_pt=12)
            i += 1
            continue
        if b.startswith("|"):
            lines = [ln.strip() for ln in b.splitlines() if ln.strip()]
            headers = [c.strip() for c in lines[0].strip("|").split("|")]
            rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]
            tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
            set_table_grid_and_width(tbl, len(headers))
            trPr = tbl.rows[0]._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:tblHeader"))
            trPr.append(OxmlElement("w:cantSplit"))
            for c_idx, htext in enumerate(headers):
                cell = tbl.cell(0, c_idx)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(1)
                add_formatted_runs(p, htext, base_bold=True, size_pt=9)
            for r_idx, rdata in enumerate(rows, start=1):
                tbl.rows[r_idx]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
                for c_idx in range(len(headers)):
                    val = rdata[c_idx] if c_idx < len(rdata) else ""
                    cell = tbl.cell(r_idx, c_idx)
                    p = cell.paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.space_after = Pt(1)
                    add_formatted_runs(p, val, base_bold=False, size_pt=9)
            i += 1
            continue
        lines_b = [ln.strip() for ln in b.splitlines() if ln.strip()]
        if any(ln.startswith("- ") for ln in lines_b):
            for ln in lines_b:
                if ln.startswith("- "):
                    p = doc.add_paragraph(style="List Bullet")
                    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    p.paragraph_format.line_spacing = 1.15
                    p.paragraph_format.space_after = Pt(3)
                    add_formatted_runs(p, ln[2:].strip(), size_pt=12)
                else:
                    p = doc.add_paragraph(style="Normal")
                    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    p.paragraph_format.line_spacing = 1.15
                    p.paragraph_format.space_after = Pt(4)
                    add_formatted_runs(p, ln, size_pt=12)
            i += 1
            continue
        p = doc.add_paragraph(style="Normal")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(5)
        add_formatted_runs(p, b, size_pt=12)
        i += 1

    si_docx_out = CBC / "CBC_Supporting_Information.docx"
    doc.save(si_docx_out)
    print(f"read {si_md_out} ({si_md_out.stat().st_size / 1024:.1f} KB)")
    print(f"wrote {si_docx_out} ({si_docx_out.stat().st_size / 1024:.1f} KB)")


def main():
    build_manuscript_docx()
    build_highlights_docx()
    build_cover_letter_docx()
    build_si_md_and_docx()


if __name__ == "__main__":
    main()
