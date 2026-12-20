"""Render Word files to page images so they can be looked at before delivery.

Copy to <project>/scripts/render_docx.py. Standard library only; uses what the host has:
  .docx -> PDF : LibreOffice (soffice --headless), else Microsoft Word through PowerShell COM (Windows)
  PDF  -> PNG  : pdftoppm (Poppler, also shipped with MiKTeX), else PyMuPDF

    python scripts/render_docx.py docs/MyApp_Documentation.docx               # pages 1-3
    python scripts/render_docx.py ../Description/X_Description/*.docx --pages 2-5

Images and PDFs go to a temporary folder (never into the project or the Description folder); their paths are
printed. Open them with the Read tool. Word may refresh the contents page and page numbers while exporting.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SOFFICE = [r"C:\Program Files\LibreOffice\program\soffice.exe", "/Applications/LibreOffice.app/Contents/MacOS/soffice"]
PDFTOPPM = [r"D:\Program_Files_D\MiKTeX\miktex\bin\x64\pdftoppm.exe", r"C:\Program Files\MiKTeX\miktex\bin\x64\pdftoppm.exe"]


def first(names, paths):
    for n in names:
        if shutil.which(n):
            return shutil.which(n)
    return next((p for p in paths if Path(p).is_file()), None)


def to_pdf(docx: Path, out_dir: Path) -> Path:
    pdf = out_dir / (docx.stem + ".pdf")
    soffice = first(["soffice", "libreoffice"], SOFFICE)
    if soffice:
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(out_dir), str(docx)],
                       check=True, capture_output=True, timeout=180)
        return pdf
    if os.name == "nt":
        ps = ("$w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0; "
              "try { $d = $w.Documents.Open($env:RD_SRC, $false, $true); $d.ExportAsFixedFormat($env:RD_PDF, 17); "
              "$d.Close(0) } finally { $w.Quit() }")
        env = {**os.environ, "RD_SRC": str(docx.resolve()), "RD_PDF": str(pdf.resolve())}
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], env=env,
                           capture_output=True, text=True, timeout=240)
        if r.returncode == 0 and pdf.is_file():
            return pdf
        sys.exit(f"Word could not export {docx.name}: {r.stderr.strip()[-600:]}")
    sys.exit("No renderer: install LibreOffice (Windows: winget install TheDocumentFoundation.LibreOffice)")


def to_png(pdf: Path, out_dir: Path, first_page: int, last_page: int, dpi: int):
    tool = first(["pdftoppm"], PDFTOPPM)
    prefix = out_dir / pdf.stem
    if tool:
        subprocess.run([tool, "-r", str(dpi), "-png", "-f", str(first_page), "-l", str(last_page), str(pdf), str(prefix)],
                       check=True, capture_output=True, timeout=120)
        return sorted(out_dir.glob(pdf.stem + "-*.png"))
    try:
        import fitz  # PyMuPDF
    except ImportError:
        sys.exit("No PDF rasteriser: install Poppler (pdftoppm) or pip install pymupdf")
    doc, pngs = fitz.open(pdf), []
    for i in range(first_page - 1, min(last_page, doc.page_count)):
        f = out_dir / f"{pdf.stem}-{i + 1}.png"
        doc[i].get_pixmap(dpi=dpi).save(str(f))
        pngs.append(f)
    return pngs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+", help=".docx files (globs allowed)")
    ap.add_argument("--pages", default="1-3", help="page range, for example 2-5")
    ap.add_argument("--dpi", type=int, default=60)
    a = ap.parse_args()
    lo, _, hi = a.pages.partition("-")
    lo, hi = int(lo), int(hi or lo)
    out_dir = Path(tempfile.mkdtemp(prefix="omni-render-"))
    files = [Path(f) for pat in a.files for f in (glob.glob(pat) or [pat])]
    for docx in files:
        if not docx.is_file():
            sys.exit(f"Not found: {docx}")
        pdf = to_pdf(docx, out_dir)
        for png in to_png(pdf, out_dir, lo, hi, a.dpi):
            print(png)


if __name__ == "__main__":
    main()
