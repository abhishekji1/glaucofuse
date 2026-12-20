"""Build the project's Word documentation from docs/DOCUMENTATION.md.

Copy to <project>/scripts/build_docx.py. Needs `python-docx` (pip install python-docx) in the project venv.

    python scripts/build_docx.py                          # docs/DOCUMENTATION.md -> docs/<Title>_Documentation.docx
    python scripts/build_docx.py --src docs/DOCUMENTATION.md --out docs/MyApp_Documentation.docx

DOCUMENTATION.md is the source of truth; never edit the .docx by hand (it is regenerated). Front matter at the top:

    ---
    title: AutoClaim AI
    subtitle: Vehicle damage detection and repair cost estimation
    version: 1.2.0
    date: 2026-12-18
    author: K. Abhishek
    header: Documentation          # optional: the label after the title in the page header
    ---

Supported Markdown: # to #### headings, paragraphs, - and * bullets (nested by 2 or 4 spaces), 1. numbered lists,
pipe tables, ``` code blocks, > notes, ![caption](relative/path.png) images, [text](url) links, **bold**, *italic*,
`code`, and a line with only `\\pagebreak` for a page break. A quote block that starts with `> [!KIND] Optional title`
becomes a shaded box: NOTE, TIP, READ ("Read this first"), SAY ("Say it like this"), WARNING, LAYMAN ("In plain words"). The build refuses to write a file that contains
something that looks like an API key or token.
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

try:
    from docx import Document
    from docx.enum.section import WD_ORIENT  # noqa: F401
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor, Twips
except ImportError:
    sys.exit("python-docx is missing: run  pip install python-docx  in the project environment.")

FONT, MONO = "Calibri", "Consolas"
ACCENT = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x59, 0x59, 0x59)
HEADER_FILL, CODE_FILL, BORDER = "DCE3EE", "F2F2F2", "BFBFBF"
SECRET_PATTERNS = [
    (r"gsk_[A-Za-z0-9]{20,}", "Groq key"), (r"\bsk-[A-Za-z0-9_\-]{20,}", "OpenAI-style key"),
    (r"\bhf_[A-Za-z0-9]{20,}", "Hugging Face token"), (r"\bAKIA[0-9A-Z]{16}\b", "AWS access key"),
    (r"\bgh[pousr]_[A-Za-z0-9]{30,}", "GitHub token"), (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "private key"),
    (r"(?i)\b(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{24,}", "credential assignment"),
]
INLINE_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|(?<![\w*])\*[^*\s][^*]*\*(?!\w))")


# ---------------------------------------------------------------------------------------------- helpers
PPR_AFTER_SHD = ("tabs", "suppressAutoHyphens", "kinsoku", "wordWrap", "overflowPunct", "topLinePunct", "autoSpaceDE",
                 "autoSpaceDN", "bidi", "adjustRightInd", "snapToGrid", "spacing", "ind", "contextualSpacing",
                 "mirrorIndents", "suppressOverlap", "jc", "textDirection", "textAlignment", "textboxTightWrap",
                 "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr", "pPrChange")
TBLPR_AFTER_BORDERS = ("shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription", "tblPrChange")
SETTINGS_AFTER_UPDATEFIELDS = ("hdrShapeDefaults", "footnotePr", "endnotePr", "compat", "docVars", "rsids", "mathPr",
                               "attachedSchema", "themeFontLang", "clrSchemeMapping", "doNotIncludeSubdocsInStats",
                               "doNotAutoCompressPictures", "forceUpgrade", "captions", "readModeInkLockDown",
                               "smartTagType", "schemaLibrary", "shapeDefaults", "doNotEmbedSmartTags",
                               "decimalSymbol", "listSeparator")


def insert_in_order(parent, child, successors):
    """Insert child before the first existing element whose local name is in successors (schema order)."""
    for el in parent:
        tag = el.tag.split("}")[-1]
        if tag in successors:
            el.addprevious(child)
            return child
    parent.append(child)
    return child


def front_matter(text: str):
    meta = {}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            for line in text[3:end].strip().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip().lower()] = v.strip().strip('"')
            text = text[end + 4:].lstrip("\n")
    return meta, text


def scan_secrets(text: str):
    hits = []
    for pat, what in SECRET_PATTERNS:
        for m in re.finditer(pat, text):
            line = text.count("\n", 0, m.start()) + 1
            hits.append(f"line {line}: looks like a {what}")
    return hits


def set_cell_fill(cell, hex_fill: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def set_paragraph_fill(par, hex_fill: str):
    pPr = par._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    insert_in_order(pPr, shd, PPR_AFTER_SHD)


def add_field(par, instr: str, placeholder: str = ""):
    """Insert a Word field (PAGE, NUMPAGES, TOC ...)."""
    run = par.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    begin.set(qn("w:dirty"), "true")
    run._r.append(begin)
    run = par.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    run._r.append(it)
    run = par.add_run()
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    run._r.append(sep)
    if placeholder:
        par.add_run(placeholder)
    run = par.add_run()
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(end)


def add_hyperlink(par, text: str, url: str):
    r_id = par.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                              is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rs = OxmlElement("w:rStyle")
    rs.set(qn("w:val"), "Hyperlink")
    rpr.append(rs)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    rpr.append(color)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rpr.append(u)
    run.append(rpr)
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = text
    run.append(t)
    link.append(run)
    par._p.append(link)


def add_inline(par, text: str, base_bold=False):
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            r = par.add_run(text[pos:m.start()])
            r.bold = base_bold or None
        tok = m.group(0)
        if tok.startswith("**"):
            par.add_run(tok[2:-2]).bold = True
        elif tok.startswith("`"):
            r = par.add_run(tok[1:-1])
            r.font.name = MONO
            r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), MONO)
            r.font.size = Pt(9.5)
            r.bold = base_bold or None
        elif tok.startswith("["):
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", tok).groups()
            if re.match(r"^(https?|mailto):", url):
                add_hyperlink(par, label, url)
            else:
                par.add_run(f"{label} ({url})")
        else:
            r = par.add_run(tok[1:-1])
            r.italic = True
            r.bold = base_bold or None
        pos = m.end()
    if pos < len(text):
        r = par.add_run(text[pos:])
        r.bold = base_bold or None


class NumberingRestarter:
    """python-docx continues 'List Number' across lists; give each new list its own w:num that restarts at 1."""

    def __init__(self, doc):
        self.doc = doc
        self.numbering = doc.part.numbering_part.element
        style = doc.styles["List Number"]
        num_pr = style.element.pPr.numPr if style.element.pPr is not None else None
        self.base_num_id = int(num_pr.numId.val) if num_pr is not None else None
        self.abstract_id = None
        if self.base_num_id is not None:
            for num in self.numbering.findall(qn("w:num")):
                if int(num.get(qn("w:numId"))) == self.base_num_id:
                    self.abstract_id = num.find(qn("w:abstractNumId")).get(qn("w:val"))

    def new_list(self) -> int | None:
        if self.abstract_id is None:
            return None
        ids = [int(n.get(qn("w:numId"))) for n in self.numbering.findall(qn("w:num"))]
        nid = max(ids) + 1
        num = OxmlElement("w:num")
        num.set(qn("w:numId"), str(nid))
        a = OxmlElement("w:abstractNumId")
        a.set(qn("w:val"), self.abstract_id)
        num.append(a)
        ov = OxmlElement("w:lvlOverride")
        ov.set(qn("w:ilvl"), "0")
        so = OxmlElement("w:startOverride")
        so.set(qn("w:val"), "1")
        ov.append(so)
        num.append(ov)
        self.numbering.append(num)
        return nid

    @staticmethod
    def apply(par, num_id):
        if num_id is None:
            return
        pPr = par._p.get_or_add_pPr()
        numPr = OxmlElement("w:numPr")
        ilvl = OxmlElement("w:ilvl")
        ilvl.set(qn("w:val"), "0")
        nid = OxmlElement("w:numId")
        nid.set(qn("w:val"), str(num_id))
        numPr.append(ilvl)
        numPr.append(nid)
        pPr.append(numPr)


# ---------------------------------------------------------------------------------------------- document
def setup_document(meta):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)        # A4
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.54))
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name, normal.font.size = FONT, Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    sizes = {"Title": 28, "Subtitle": 14, "Heading 1": 16, "Heading 2": 13, "Heading 3": 12, "Heading 4": 11}
    for name, size in sizes.items():
        st = styles[name]
        st.font.name, st.font.size = FONT, Pt(size)
        st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
        st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:ascii"), FONT)
        st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:hAnsi"), FONT)
        st.font.color.rgb = ACCENT if name != "Subtitle" else GREY
        st.font.bold = name.startswith("Heading") or name == "Title"
        st.font.italic = False
        pf = st.paragraph_format
        pf.keep_with_next = True
        pf.space_before = Pt({"Title": 0, "Subtitle": 0, "Heading 1": 18, "Heading 2": 14, "Heading 3": 10, "Heading 4": 8}[name])
        pf.space_after = Pt({"Title": 6, "Subtitle": 18, "Heading 1": 8, "Heading 2": 6, "Heading 3": 4, "Heading 4": 4}[name])
    # Ask Word to refresh fields (TOC, page counts) when the file opens.
    settings = doc.settings.element
    upd = OxmlElement("w:updateFields")
    upd.set(qn("w:val"), "true")
    insert_in_order(settings, upd, SETTINGS_AFTER_UPDATEFIELDS)
    zoom = settings.find(qn("w:zoom"))
    if zoom is not None and zoom.get(qn("w:percent")) is None:
        zoom.set(qn("w:percent"), "100")
    core = doc.core_properties
    core.title = meta.get("title", "Project documentation")
    core.subject = meta.get("subtitle", "")
    core.author = meta.get("author", "")
    core.version = meta.get("version", "")
    return doc


def header_footer(doc, meta):
    sec = doc.sections[0]
    sec.different_first_page_header_footer = True
    hp = sec.header.paragraphs[0]
    hp.text = f"{meta.get('title', '')}  |  {meta.get('header', 'Documentation')}"
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for r in hp.runs:
        r.font.size, r.font.color.rgb = Pt(9), GREY
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run(f"Version {meta.get('version', '-')}   |   Page ")
    add_field(fp, "PAGE", "1")
    fp.add_run(" of ")
    add_field(fp, "NUMPAGES", "1")
    for r in fp.runs:
        r.font.size, r.font.color.rgb = Pt(9), GREY


def toc_style(doc, level: int):
    name = f"TOC {level}"
    try:
        return doc.styles[name]
    except KeyError:
        from docx.enum.style import WD_STYLE_TYPE
        st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = doc.styles["Normal"]
        st.paragraph_format.left_indent = Cm(0.6 * (level - 1))
        st.paragraph_format.space_after = Pt(3)
        return st


def collect_headings(body: str, max_level: int = 2):
    out, in_code = [], False
    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", line.strip())
        if m and not in_code and len(m.group(1)) <= max_level:
            out.append((len(m.group(1)), m.group(2).strip()))
    return out


def add_toc(doc, headings):
    """A real TOC field whose current result is the heading list, so the contents read correctly even in viewers
    that never update fields. Word replaces it with page numbers and links when it refreshes fields on open."""
    if not headings:
        add_field(doc.add_paragraph(), 'TOC \\o "1-3" \\h \\z \\u', "Contents appear when fields are updated.")
        return
    def fld(par, kind, instr=None):
        r = par.add_run()
        if instr is None:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), kind)
            if kind == "begin":
                fc.set(qn("w:dirty"), "true")
            r._r.append(fc)
        else:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = instr
            r._r.append(it)
    for i, (level, text) in enumerate(headings):
        par = doc.add_paragraph(style=toc_style(doc, level))
        if i == 0:
            fld(par, "begin")
            fld(par, None, ' TOC \\o "1-3" \\h \\z \\u ')
            fld(par, "separate")
        par.add_run(re.sub(r"[*`]", "", text))
        if i == len(headings) - 1:
            fld(par, "end")


def title_page(doc, meta, headings=None):
    for _ in range(6):
        doc.add_paragraph()
    doc.add_paragraph(meta.get("title", "Project documentation"), style="Title")
    if meta.get("subtitle"):
        doc.add_paragraph(meta["subtitle"], style="Subtitle")
    info = doc.add_paragraph()
    for label, key in (("Version", "version"), ("Date", "date"), ("Author", "author")):
        if meta.get(key):
            r = info.add_run(f"{label}: ")
            r.bold = True
            info.add_run(meta[key])
            info.add_run().add_break()
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)
    doc.add_paragraph("Contents", style="Heading 1")
    add_toc(doc, headings or [])
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)


def add_table(doc, rows):
    ncols = max(len(r) for r in rows)
    rows = [r + [""] * (ncols - len(r)) for r in rows]
    text_width = 9026                                           # A4 minus 2 x 2.54 cm, in twips
    # Minimum width per column = its longest unbreakable word (code is wider per character), so nothing breaks
    # mid-word; the rest of the page width is shared in proportion to how much text each column holds.
    mins, wants = [], []
    for c in range(ncols):
        longest, amount = 0, 0
        for r in rows:
            cell = r[c]
            for tok in re.findall(r"`[^`]+`|\S+", cell):
                code = tok.startswith("`")
                n = len(re.sub(r"[*`]", "", tok))
                longest = max(longest, int(n * (112 if code else 100)))
            amount = max(amount, min(len(re.sub(r"[*`]", "", cell)), 70))
        mins.append(min(longest + 240, int(text_width * 0.45)))
        wants.append(amount + 4)
    if sum(mins) >= text_width:
        widths = [int(m * text_width / sum(mins)) for m in mins]
    else:
        spare = text_width - sum(mins)
        widths = [m + int(spare * w / sum(wants)) for m, w in zip(mins, wants)]
    widths[-1] += text_width - sum(widths)
    t = doc.add_table(rows=len(rows), cols=ncols)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement(f"w:{edge}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:color"), BORDER)
        borders.append(b)
    insert_in_order(tblPr, borders, TBLPR_AFTER_BORDERS)
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:w"), str(text_width))
    tblW.set(qn("w:type"), "dxa")
    for i, gc in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(widths[i]))
    for ri, row in enumerate(rows):
        tr = t.rows[ri]
        trPr = tr._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        cs.set(qn("w:val"), "true")
        trPr.append(cs)                                         # keep each row on one page
        if ri == 0:
            th = OxmlElement("w:tblHeader")
            th.set(qn("w:val"), "true")
            trPr.append(th)
        for ci, val in enumerate(row):
            cell = tr.cells[ci]
            cell.width = Twips(widths[ci])
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(2)
            add_inline(par, val.strip(), base_bold=(ri == 0))
            for r in par.runs:
                r.font.size = Pt(10)
            if ri == 0:
                set_cell_fill(cell, HEADER_FILL)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


CALLOUTS = {"NOTE": ("Note", "E8EEF7"), "TIP": ("Tip", "E8F5E9"), "READ": ("Read this first", "FFF4D6"),
            "SAY": ("Say it like this", "E8F5E9"), "WARNING": ("Warning", "FDECEA"), "LAYMAN": ("In plain words", "F3E8FD")}
CALLOUT_RE = re.compile(r"^>\s*\[!([A-Za-z]+)\]\s*(.*)$")


def add_callout(doc, kind: str, title: str, lines):
    label, fill = CALLOUTS.get(kind.upper(), (kind.title(), "EEEEEE"))
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = t.rows[0].cells[0]
    set_cell_fill(cell, fill)
    head = cell.paragraphs[0]
    head.paragraph_format.space_after = Pt(3)
    r = head.add_run(title or label)
    r.bold, r.font.color.rgb = True, ACCENT
    for line in lines:
        par = cell.add_paragraph()
        par.paragraph_format.space_after = Pt(3)
        m = re.match(r"^([-*]|\d+\.)\s+(.*)", line)
        add_inline(par, ("\u2022 " + m.group(2)) if m and not m.group(1)[0].isdigit() else line)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_code(doc, lines):
    par = doc.add_paragraph()
    pf = par.paragraph_format
    pf.left_indent, pf.space_before, pf.space_after, pf.line_spacing = Cm(0.3), Pt(4), Pt(8), 1.0
    set_paragraph_fill(par, CODE_FILL)
    for i, line in enumerate(lines):
        r = par.add_run(line if line else " ")
        r.font.name, r.font.size = MONO, Pt(9)
        r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), MONO)
        if i < len(lines) - 1:
            r.add_break()


def add_image(doc, src_dir: Path, alt: str, rel: str):
    path = (src_dir / rel).resolve()
    if not path.is_file():
        p = doc.add_paragraph()
        p.add_run(f"[Missing image: {rel}]").italic = True
        return
    doc.add_picture(str(path), width=Cm(15.5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if alt:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(alt)
        r.italic, r.font.size, r.font.color.rgb = True, Pt(9.5), GREY


def render_body(doc, body: str, src_dir: Path):
    numbering = NumberingRestarter(doc)
    lines = body.splitlines()
    i, para_buf, list_num_id = 0, [], None

    def flush():
        nonlocal para_buf, list_num_id
        if para_buf:
            list_num_id = None
            p = doc.add_paragraph()
            add_inline(p, " ".join(s.strip() for s in para_buf))
            para_buf = []

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            flush()
            i += 1
            continue
        if s.startswith("```"):
            flush()
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i].rstrip())
                i += 1
            add_code(doc, code)
            i += 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            flush()
            list_num_id = None
            doc.add_paragraph(m.group(2).strip(), style=f"Heading {len(m.group(1))}")
            i += 1
            continue
        if s == "\\pagebreak":
            flush()
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            i += 1
            continue
        if s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.match(r"^:?-{2,}:?$", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            if rows:
                add_table(doc, rows)
            list_num_id = None
            continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m:
            flush()
            add_image(doc, src_dir, m.group(1), m.group(2))
            list_num_id = None
            i += 1
            continue
        m = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        if m:
            flush()
            depth = min(len(m.group(1).replace("\t", "    ")) // 2, 2)
            style = "List Bullet" if depth == 0 else f"List Bullet {depth + 1}"
            p = doc.add_paragraph(style=style)
            add_inline(p, m.group(2))
            p.paragraph_format.space_after = Pt(2)
            i += 1
            continue
        m = re.match(r"^\s*\d+\.\s+(.*)$", line)
        if m:
            flush()
            if list_num_id is None:
                list_num_id = numbering.new_list()
            p = doc.add_paragraph(style="List Number")
            NumberingRestarter.apply(p, list_num_id)
            add_inline(p, m.group(1))
            p.paragraph_format.space_after = Pt(2)
            i += 1
            continue
        cm = CALLOUT_RE.match(s)
        if cm:
            flush()
            box, i = [], i + 1
            while i < len(lines) and lines[i].strip().startswith(">"):
                box.append(lines[i].strip()[1:].strip())
                i += 1
            add_callout(doc, cm.group(1), cm.group(2).strip(), [b for b in box if b])
            continue
        if s.startswith(">"):
            flush()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            add_inline(p, s.lstrip("> ").strip())
            for r in p.runs:
                r.italic = True
                r.font.color.rgb = GREY
            i += 1
            continue
        para_buf.append(s)
        i += 1
    flush()


def build(src: Path, out: Path | None) -> Path:
    raw = src.read_text(encoding="utf-8")
    hits = scan_secrets(raw)
    if hits:
        sys.exit("Refusing to build: possible secrets in " + str(src) + "\n  " + "\n  ".join(hits))
    meta, body = front_matter(raw)
    meta.setdefault("date", date.today().isoformat())
    if out is None:
        slug = re.sub(r"[^A-Za-z0-9]+", "_", meta.get("title", "Project")).strip("_") or "Project"
        out = src.parent / f"{slug}_Documentation.docx"
    doc = setup_document(meta)
    header_footer(doc, meta)
    title_page(doc, meta, collect_headings(body))
    render_body(doc, body, src.parent)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return out


def main():
    ap = argparse.ArgumentParser(description="Build Word documentation from docs/DOCUMENTATION.md")
    ap.add_argument("--src", default="docs/DOCUMENTATION.md")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    src = Path(a.src)
    if not src.is_file():
        sys.exit(f"Not found: {src}")
    out = build(src, Path(a.out) if a.out else None)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
