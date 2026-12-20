"""Build the project's PDF documentation pack into Documentations/.

Copy to <project>/scripts/build_pdf.py. Needs `reportlab` (pip install reportlab) in the project venv;
add it to dev requirements, not to the app's runtime requirements.

    python scripts/build_pdf.py                         # every docs/pdf-source/*.md with a `doc:` field -> Documentations/
    python scripts/build_pdf.py --only BLUEPRINT.md     # one document
    python scripts/build_pdf.py --src-dir docs/pdf-source --out-dir Documentations

The Markdown files are the source of truth; never edit a PDF (it is regenerated). Front matter:

    ---
    doc: Project Blueprint          # document type; also the file name and page header
    order: 1                        # optional; prefixes the file name (01_...)
    title: AutoClaim AI
    subtitle: Vehicle damage detection and repair cost estimation
    version: 1.2.0
    date: 2026-12-18
    author: K. Abhishek
    status: success                 # success | partial | failed | draft | resolved (title-page badge)
    ---

Markdown without a `doc:` field is a fragment: it is not built on its own, but another file can pull it in with
a line `<!-- include: samples_local.md -->`. Other HTML comments are dropped.

Supported: # to #### headings (# and ## go into the contents page and the PDF bookmarks), paragraphs, - and *
bullets (nested by 2 spaces), 1. numbered lists, pipe tables, ``` code blocks, > quotes, GitHub-style callouts
(> [!NOTE], > [!TIP], > [!WARNING], > [!IMPORTANT], and > [!LAYMAN] for plain-language explanations),
![caption](relative/path.png) images (PNG or JPG), [text](url) links, **bold**, *italic*, `code`, <br> inside
table cells, and a line with only `\\pagebreak`. The build refuses to write a file that contains something that
looks like an API key or token.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

try:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, NextPageTemplate, PageBreak,
                                    PageTemplate, Paragraph, Preformatted, Spacer, Table, TableStyle)
    from reportlab.platypus.tableofcontents import TableOfContents
except ImportError:
    sys.exit("reportlab is missing: run  pip install reportlab  in the project environment.")

PAGE_W, PAGE_H = A4
MARGIN = 2.0 * cm
AVAIL = PAGE_W - 2 * MARGIN
ACCENT = colors.HexColor("#1F3A5F")
GREY = colors.HexColor("#595959")
LIGHT = colors.HexColor("#DCE3EE")
CODE_BG = colors.HexColor("#F2F2F2")
BORDER = colors.HexColor("#BFBFBF")
LINK = "#0563C1"
STATUS = {
    "success": ("COMPLETED", "#2E7D32"), "completed": ("COMPLETED", "#2E7D32"), "deployed": ("DEPLOYED", "#2E7D32"),
    "partial": ("PARTIALLY COMPLETED", "#EF6C00"), "failed": ("FAILED", "#C62828"),
    "draft": ("DRAFT", "#546E7A"), "resolved": ("RESOLVED", "#00796B"),
}
CALLOUTS = {
    "NOTE": ("Note", "#1F6FB2", "#EAF2FB"), "TIP": ("Tip", "#2E7D32", "#EAF6EC"),
    "IMPORTANT": ("Important", "#6A1B9A", "#F3EAF8"), "WARNING": ("Warning", "#C62828", "#FDECEA"),
    "CAUTION": ("Caution", "#C62828", "#FDECEA"), "LAYMAN": ("In plain words", "#00796B", "#E6F4F1"),
    "QUOTE": ("", "#8C9BB0", "#F5F7FA"),
}
SECRET_PATTERNS = [
    (r"gsk_[A-Za-z0-9]{20,}", "Groq key"), (r"\bsk-[A-Za-z0-9_\-]{20,}", "OpenAI-style key"),
    (r"\bhf_[A-Za-z0-9]{20,}", "Hugging Face token"), (r"\bAKIA[0-9A-Z]{16}\b", "AWS access key"),
    (r"\bgh[pousr]_[A-Za-z0-9]{30,}", "GitHub token"), (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "private key"),
    (r"\bAIza[0-9A-Za-z_\-]{30,}", "Google API key"),
    (r"(?i)\b(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{24,}", "credential assignment"),
]
INLINE_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|(?<![\w*])\*[^*\s][^*]*\*(?!\w))")
ASCII_FALLBACK = {
    "\u2192": "->", "\u2190": "<-", "\u2194": "<->", "\u21d2": "=>", "\u2713": "OK", "\u2714": "OK", "\u2705": "OK",
    "\u2717": "X", "\u2718": "X", "\u274c": "X", "\u2022": "-", "\u2026": "...", "\u2014": "-", "\u2013": "-",
    "\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'", "\u2265": ">=", "\u2264": "<=", "\u00d7": "x",
    "\u3010": "[", "\u3011": "]", "\u2248": "~", "\u26a0": "!", "\u00a0": " ", "\u2212": "-",
}

# --------------------------------------------------------------------------------------------------- fonts
FONT_SETS = [
    # (regular, bold, italic, bold-italic) candidates; first complete set wins.
    ("C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/calibrib.ttf", "C:/Windows/Fonts/calibrii.ttf", "C:/Windows/Fonts/calibriz.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/ariali.ttf", "C:/Windows/Fonts/arialbi.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"),
    ("/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
     "/usr/share/fonts/dejavu/DejaVuSans-Oblique.ttf", "/usr/share/fonts/dejavu/DejaVuSans-BoldOblique.ttf"),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
     "/System/Library/Fonts/Supplemental/Arial Italic.ttf", "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf"),
]
MONO_FONTS = ["C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
              "/usr/share/fonts/dejavu/DejaVuSansMono.ttf", "/System/Library/Fonts/Menlo.ttc"]
BODY, BODY_B, BODY_I, BODY_BI, MONO = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Helvetica-BoldOblique", "Courier"


def register_fonts():
    """Use a Unicode TrueType family where one exists (Windows, Linux, macOS, then reportlab's bundled Vera)."""
    global BODY, BODY_B, BODY_I, BODY_BI, MONO
    import reportlab
    vera = Path(reportlab.__file__).parent / "fonts"
    sets = FONT_SETS + [tuple(str(vera / f) for f in ("Vera.ttf", "VeraBd.ttf", "VeraIt.ttf", "VeraBI.ttf"))]
    for paths in sets:
        if all(os.path.isfile(p) for p in paths):
            try:
                for name, p in zip(("Doc", "Doc-Bold", "Doc-Italic", "Doc-BoldItalic"), paths):
                    pdfmetrics.registerFont(TTFont(name, p))
                pdfmetrics.registerFontFamily("Doc", normal="Doc", bold="Doc-Bold", italic="Doc-Italic", boldItalic="Doc-BoldItalic")
                BODY, BODY_B, BODY_I, BODY_BI = "Doc", "Doc-Bold", "Doc-Italic", "Doc-BoldItalic"
                break
            except Exception:
                continue
    for p in MONO_FONTS:
        if os.path.isfile(p) and p.endswith(".ttf"):
            try:
                pdfmetrics.registerFont(TTFont("DocMono", p))
                MONO = "DocMono"
                break
            except Exception:
                continue


def _has_glyph(font_name: str, ch: str) -> bool:
    font = pdfmetrics.getFont(font_name)
    face = getattr(font, "face", None)
    cmap = getattr(face, "charToGlyph", None)
    if isinstance(cmap, dict):
        return ord(ch) in cmap
    try:
        ch.encode("cp1252")
        return True
    except UnicodeEncodeError:
        return False


_glyph_cache: dict = {}


def safe(text: str, font_name: str | None = None) -> str:
    """Replace characters the font cannot draw (arrows, ticks, emoji) instead of printing black boxes."""
    font_name = font_name or BODY
    out = []
    for ch in text:
        if ch in "\n\t" or ord(ch) < 128:
            out.append(ch)
            continue
        key = (font_name, ch)
        if key not in _glyph_cache:
            _glyph_cache[key] = _has_glyph(font_name, ch)
        out.append(ch if _glyph_cache[key] else ASCII_FALLBACK.get(ch, "" if ord(ch) > 0xFFFF or 0x2600 <= ord(ch) < 0x2800 else "?"))
    return "".join(out)


# --------------------------------------------------------------------------------------------------- styles
def make_styles():
    s = {}
    base = dict(fontName=BODY, fontSize=10.5, leading=14.5, textColor=colors.black, spaceAfter=5)
    s["body"] = ParagraphStyle("body", **base)
    s["cell"] = ParagraphStyle("cell", fontName=BODY, fontSize=9, leading=11.5)
    s["cellh"] = ParagraphStyle("cellh", fontName=BODY_B, fontSize=9, leading=11.5, textColor=ACCENT)
    for lvl, (size, before, after) in {1: (16, 14, 7), 2: (13, 11, 5), 3: (11.5, 8, 4), 4: (10.5, 6, 3)}.items():
        s[f"h{lvl}"] = ParagraphStyle(f"h{lvl}", fontName=BODY_B, fontSize=size, leading=size * 1.25, textColor=ACCENT,
                                      spaceBefore=before, spaceAfter=after, keepWithNext=1)
    s["bullet"] = ParagraphStyle("bullet", parent=s["body"], spaceAfter=2, bulletFontName=BODY)
    s["code"] = ParagraphStyle("code", fontName=MONO, fontSize=8, leading=10)
    s["caption"] = ParagraphStyle("caption", parent=s["body"], fontName=BODY_I, fontSize=9, textColor=GREY, alignment=TA_CENTER)
    s["callout"] = ParagraphStyle("callout", parent=s["body"], spaceAfter=0)
    s["toc_title"] = ParagraphStyle("toc_title", parent=s["h1"])
    return s


def inline(text: str) -> str:
    """Markdown inline syntax -> reportlab paragraph markup, escaping everything else."""
    text = re.sub(r"(?i)<br\s*/?>", "\x00", text)
    out, pos = [], 0
    for m in INLINE_RE.finditer(text):
        out.append(escape(safe(text[pos:m.start()])))
        tok = m.group(0)
        if tok.startswith("**"):
            out.append(f"<b>{inline(tok[2:-2])}</b>")
        elif tok.startswith("`"):
            out.append(f'<font name="{MONO}" size="8.5" backColor="#EEF1F5">{escape(safe(tok[1:-1], MONO))}</font>')
        elif tok.startswith("["):
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", tok).groups()
            if re.match(r"^(https?|mailto):", url):
                out.append(f'<a href="{escape(url, {chr(34): "&quot;"})}" color="{LINK}"><u>{escape(safe(label))}</u></a>')
            else:
                out.append(f"{escape(safe(label))} ({escape(safe(url))})")
        else:
            out.append(f"<i>{escape(safe(tok[1:-1]))}</i>")
        pos = m.end()
    out.append(escape(safe(text[pos:])))
    return "".join(out).replace("\x00", "<br/>")


# --------------------------------------------------------------------------------------------------- helpers
def front_matter(text: str):
    meta = {}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            for line in text[3:end].strip().splitlines():
                line = re.sub(r"\s+#.*$", "", line)
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip().lower()] = v.strip().strip('"')
            text = text[end + 4:].lstrip("\n")
    return meta, text


def scan_secrets(text: str, where: str):
    hits = []
    for pat, what in SECRET_PATTERNS:
        for m in re.finditer(pat, text):
            hits.append(f"{where} line {text.count(chr(10), 0, m.start()) + 1}: looks like a {what}")
    return hits


def expand_includes(text: str, src_dir: Path, depth: int = 0) -> str:
    def repl(m):
        rel = m.group(1).strip()
        path = (src_dir / rel)
        if depth > 3 or not path.is_file():
            return f"> [!WARNING]\n> Missing include: {rel}\n"
        inc = path.read_text(encoding="utf-8")
        _, inc = front_matter(inc)
        return "\n\n" + expand_includes(inc, path.parent, depth + 1) + "\n\n"   # never runs into a paragraph
    text = re.sub(r"(?m)^\s*<!--\s*include:\s*(.+?)\s*-->\s*$", repl, text)
    return re.sub(r"(?s)<!--.*?-->", "", text)


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_") or "Document"


# --------------------------------------------------------------------------------------------------- blocks
def table_flowable(rows, st):
    ncols = max(len(r) for r in rows)
    rows = [r + [""] * (ncols - len(r)) for r in rows]
    mins, wants = [], []
    for c in range(ncols):
        longest, amount = 0, 0
        for r in rows:
            cell = r[c]
            for tok in re.findall(r"`[^`]+`|\S+", cell):
                n = len(re.sub(r"[*`]", "", tok))
                longest = max(longest, n * (5.1 if tok.startswith("`") else 4.7))
            amount = max(amount, min(len(re.sub(r"[*`]", "", cell)), 70))
        mins.append(min(longest + 12, AVAIL * 0.45))
        wants.append(amount + 4)
    if sum(mins) >= AVAIL:
        widths = [m * AVAIL / sum(mins) for m in mins]
    else:
        spare = AVAIL - sum(mins)
        widths = [m + spare * w / sum(wants) for m, w in zip(mins, wants)]
    data = [[Paragraph(inline(v.strip()), st["cellh"] if ri == 0 else st["cell"]) for v in row] for ri, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER), ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def code_flowable(code_lines, st):
    """Code as a one-column table, one row per wrapped line: grey background and it can split across pages."""
    width = int((AVAIL - 18) / (8 * 0.55))
    wrapped = []
    for line in code_lines or [""]:
        line = safe(line.expandtabs(4), MONO)
        first = True
        while len(line) > width:
            cut = line.rfind(" ", int(width * 0.6), width)
            cut = cut if cut > 0 else width
            wrapped.append(line[:cut] if first else "  " + line[:cut])
            line, first = line[cut:].lstrip(), False
        wrapped.append(line if first else "  " + line)
    rows = [[Preformatted(l or " ", st["code"])] for l in wrapped]
    t = Table(rows, colWidths=[AVAIL], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CODE_BG), ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, 0), 6), ("BOTTOMPADDING", (0, -1), (-1, -1), 6),
    ]))
    return t


def callout_flowable(kind: str, lines, st):
    title, edge, fill = CALLOUTS.get(kind, CALLOUTS["QUOTE"])
    text = inline(" ".join(lines).strip()) if lines else ""
    head = f'<font color="{edge}"><b>{escape(title)}:</b></font> ' if title else ""
    t = Table([[Paragraph(head + text, st["callout"])]], colWidths=[AVAIL])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(fill)), ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(edge)),
        ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return [t, Spacer(1, 7)]


def image_flowables(src_dir: Path, alt: str, rel: str, st):
    path = (src_dir / rel).resolve()
    if not path.is_file() or path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".gif", ".bmp"):
        why = "missing" if not path.is_file() else "not PNG/JPG (render it to PNG first)"
        return [Paragraph(f"<i>[Image {escape(why)}: {escape(rel)}]</i>", st["caption"])]
    iw, ih = ImageReader(str(path)).getSize()
    scale = min(AVAIL / iw, (PAGE_H * 0.55) / ih, 1.0 if iw < AVAIL * 0.5 else 99)
    out = [Spacer(1, 4), Image(str(path), width=iw * scale, height=ih * scale)]
    if alt:
        out.append(Paragraph(inline(alt), st["caption"]))
    out.append(Spacer(1, 6))
    return out


def render_body(body: str, src_dir: Path, st):
    story, lines = [], body.splitlines()
    i, para_buf, num = 0, [], 0

    def flush():
        nonlocal para_buf
        if para_buf:
            story.append(Paragraph(inline(" ".join(s.strip() for s in para_buf)), st["body"]))
            para_buf = []

    while i < len(lines):
        line, s = lines[i], lines[i].strip()
        if not s:
            flush()
            i += 1
            continue
        if s.startswith("```"):
            flush()
            code, i = [], i + 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i].rstrip())
                i += 1
            story += [code_flowable(code, st), Spacer(1, 9)]
            i += 1
            num = 0
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            flush()
            level = len(m.group(1))
            if level <= 2:
                story.append(CondPageBreak(3 * cm))
            story.append(Paragraph(inline(m.group(2).strip()), st[f"h{level}"]))
            i += 1
            num = 0
            continue
        if s == "\\pagebreak":
            flush()
            story.append(PageBreak())
            i += 1
            continue
        if s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in re.split(r"(?<!\\)\|", lines[i].strip().strip("|"))]
                cells = [c.replace("\\|", "|") for c in cells]
                if not all(re.match(r"^:?-{2,}:?$", c) for c in cells if c):
                    rows.append(cells)
                i += 1
            if rows:
                story += [table_flowable(rows, st), Spacer(1, 8)]
            num = 0
            continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m:
            flush()
            story += image_flowables(src_dir, m.group(1), m.group(2), st)
            i += 1
            continue
        m = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        if m:
            flush()
            depth = min(len(m.group(1).replace("\t", "    ")) // 2, 3)
            style = ParagraphStyle(f"b{depth}", parent=st["bullet"], leftIndent=14 + 14 * depth, bulletIndent=4 + 14 * depth)
            story.append(Paragraph(inline(m.group(2)), style, bulletText="\u2022" if _has_glyph(BODY, "\u2022") else "-"))
            i += 1
            continue
        m = re.match(r"^\s*(\d+)\.\s+(.*)$", line)
        if m:
            flush()
            num += 1
            style = ParagraphStyle("num", parent=st["bullet"], leftIndent=18, bulletIndent=2)
            story.append(Paragraph(inline(m.group(2)), style, bulletText=f"{num}."))
            i += 1
            continue
        if s.startswith(">"):
            flush()
            block = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                block.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            kind = "QUOTE"
            m2 = re.match(r"^\[!([A-Za-z]+)\]\s*(.*)$", block[0]) if block else None
            if m2:
                kind = m2.group(1).upper()
                block = ([m2.group(2)] if m2.group(2) else []) + block[1:]
            story += callout_flowable(kind, block, st)
            num = 0
            continue
        num = 0 if not para_buf else num
        para_buf.append(s)
        i += 1
    flush()
    return story


# --------------------------------------------------------------------------------------------------- document
class DocTemplate(BaseDocTemplate):
    def __init__(self, filename, meta, **kw):
        super().__init__(filename, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN + 0.4 * cm,
                         bottomMargin=MARGIN, title=meta.get("title", ""), author=meta.get("author", ""),
                         subject=meta.get("doc", ""), creator="OmniAgent build_pdf.py", **kw)
        self.meta = meta
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("Title", [frame], onPage=draw_title_page),
                               PageTemplate("Body", [frame])])
        self._outline_level = -1
        self._seq = 0

    def afterFlowable(self, flowable):
        if not isinstance(flowable, Paragraph):
            return
        name = flowable.style.name
        if name not in ("h1", "h2"):
            return
        level = 0 if name == "h1" else 1
        text = flowable.getPlainText()
        self._seq += 1
        key = f"h{self._seq}"
        self.canv.bookmarkPage(key)
        level = min(level, self._outline_level + 1)
        self.canv.addOutlineEntry(text, key, level=level, closed=level > 0)
        self._outline_level = level
        self.notify("TOCEntry", (level, escape(text), self.page, key))

    def handle_documentBegin(self):
        self._outline_level = -1
        self._seq = 0
        super().handle_documentBegin()


def draw_title_page(canv, doc):
    m = doc.meta
    canv.saveState()
    canv.setFillColor(ACCENT)
    canv.rect(0, PAGE_H - 7.2 * cm, PAGE_W, 7.2 * cm, stroke=0, fill=1)
    canv.setFillColor(colors.white)
    canv.setFont(BODY_B, 12)
    canv.drawString(MARGIN, PAGE_H - 2.6 * cm, safe(m.get("doc", "Documentation")).upper())
    canv.setFont(BODY_B, 28)
    y = PAGE_H - 4.3 * cm
    for chunk in _wrap(safe(m.get("title", "Project")), BODY_B, 28, AVAIL)[:2]:
        canv.drawString(MARGIN, y, chunk)
        y -= 1.1 * cm
    canv.setFillColor(GREY)
    canv.setFont(BODY, 13)
    y = PAGE_H - 8.6 * cm
    for chunk in _wrap(safe(m.get("subtitle", "")), BODY, 13, AVAIL)[:3]:
        canv.drawString(MARGIN, y, chunk)
        y -= 0.62 * cm
    status = m.get("status", "").lower()
    if status in STATUS:
        label, col = STATUS[status]
        y -= 0.6 * cm
        w = pdfmetrics.stringWidth(label, BODY_B, 11) + 0.9 * cm
        canv.setFillColor(colors.HexColor(col))
        canv.roundRect(MARGIN, y - 0.25 * cm, w, 0.85 * cm, 4, stroke=0, fill=1)
        canv.setFillColor(colors.white)
        canv.setFont(BODY_B, 11)
        canv.drawString(MARGIN + 0.45 * cm, y, label)
        y -= 0.6 * cm
    y -= 1.0 * cm
    canv.setFillColor(colors.black)
    for label, key in (("Version", "version"), ("Date", "date"), ("Author", "author"), ("Project", "project")):
        if m.get(key):
            canv.setFont(BODY_B, 11)
            canv.drawString(MARGIN, y, f"{label}:")
            canv.setFont(BODY, 11)
            canv.drawString(MARGIN + 2.4 * cm, y, safe(m[key]))
            y -= 0.6 * cm
    canv.setStrokeColor(LIGHT)
    canv.setLineWidth(1)
    canv.line(MARGIN, 2.6 * cm, PAGE_W - MARGIN, 2.6 * cm)
    canv.setFont(BODY, 8.5)
    canv.setFillColor(GREY)
    canv.drawString(MARGIN, 2.0 * cm, "Generated from Markdown sources in docs/pdf-source/. Edit those, not this PDF.")
    canv.restoreState()


def _wrap(text, font, size, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if pdfmetrics.stringWidth(trial, font, size) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def make_canvas(meta):
    header = safe(f"{meta.get('title', '')}  |  {meta.get('doc', 'Documentation')}")
    footer = safe(f"Version {meta.get('version', '-')}")

    class NumberedCanvas(rl_canvas.Canvas):
        """Two-pass page numbers: 'Page n of N' needs the total, known only at save time."""

        def __init__(self, *a, **k):
            k.setdefault("initialFontName", BODY)
            super().__init__(*a, **k)
            self._pages = []

        def showPage(self):
            self._pages.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total = len(self._pages)
            for state in self._pages:
                self.__dict__.update(state)
                if self._pageNumber > 1:
                    self.saveState()
                    self.setFont(BODY, 8.5)
                    self.setFillColor(GREY)
                    self.drawRightString(PAGE_W - MARGIN, PAGE_H - 1.3 * cm, header)
                    self.setStrokeColor(LIGHT)
                    self.line(MARGIN, PAGE_H - 1.45 * cm, PAGE_W - MARGIN, PAGE_H - 1.45 * cm)
                    self.drawString(MARGIN, 1.2 * cm, footer)
                    self.drawRightString(PAGE_W - MARGIN, 1.2 * cm, f"Page {self._pageNumber} of {total}")
                    self.restoreState()
                super().showPage()
            super().save()

    return NumberedCanvas


def build(src: Path, out_dir: Path) -> Path:
    raw = src.read_text(encoding="utf-8")
    meta, body = front_matter(raw)
    body = expand_includes(body, src.parent)
    hits = scan_secrets(raw, src.name) + scan_secrets(body, src.name + " (with includes)")
    if hits:
        sys.exit("Refusing to build: possible secrets\n  " + "\n  ".join(dict.fromkeys(hits)))
    meta.setdefault("date", date.today().isoformat())
    meta.setdefault("doc", "Documentation")
    name = f"{slug(meta.get('title', 'Project'))}_{slug(meta['doc'])}.pdf"
    if meta.get("order", "").isdigit():
        name = f"{int(meta['order']):02d}_{name}"
    out = out_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)

    st = make_styles()
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle("toc1", fontName=BODY_B, fontSize=10.5, leading=15, leftIndent=0, firstLineIndent=0),
        ParagraphStyle("toc2", fontName=BODY, fontSize=9.5, leading=13, leftIndent=14, firstLineIndent=0, textColor=GREY),
    ]
    story = [Spacer(1, 1), NextPageTemplate("Body"), PageBreak(),
             Paragraph("Contents", st["toc_title"]), toc, PageBreak()]
    story += render_body(body, src.parent, st)
    doc = DocTemplate(str(out), meta)
    doc.multiBuild(story, canvasmaker=make_canvas(meta))
    return out


def sources(src_dir: Path, only):
    files = [src_dir / o for o in only] if only else sorted(src_dir.glob("*.md"))
    out = []
    for f in files:
        if not f.is_file():
            sys.exit(f"Not found: {f}")
        meta, _ = front_matter(f.read_text(encoding="utf-8"))
        if meta.get("doc"):
            out.append(f)
        elif only:
            sys.exit(f"{f} has no `doc:` field in its front matter; it is a fragment, not a document")
    return out


def main():
    ap = argparse.ArgumentParser(description="Build the PDF documentation pack from docs/pdf-source/*.md")
    ap.add_argument("--src-dir", default="docs/pdf-source")
    ap.add_argument("--out-dir", default="Documentations")
    ap.add_argument("--only", nargs="*", help="file names inside --src-dir to build (default: every document)")
    a = ap.parse_args()
    src_dir, out_dir = Path(a.src_dir), Path(a.out_dir)
    if not src_dir.is_dir():
        sys.exit(f"Not found: {src_dir}")
    register_fonts()
    docs = sources(src_dir, a.only)
    if not docs:
        sys.exit(f"No documents in {src_dir} (a document is a .md file whose front matter has a `doc:` field)")
    for f in docs:
        print(f"Wrote {build(f, out_dir)}")
    strays = [p.name for p in out_dir.iterdir() if p.is_file() and p.suffix.lower() != ".pdf"]
    if strays:
        print(f"Note: {out_dir} should hold PDFs only; also found: {', '.join(strays)}")


if __name__ == "__main__":
    main()
