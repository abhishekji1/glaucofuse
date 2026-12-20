"""Build the project's Description pack: architecture PNG, Interview Guide and Project Documentation (Word).

Copy to <project>/scripts/build_description.py, next to build_architecture.py and build_docx.py.
Needs matplotlib and python-docx (dev dependencies).

    python scripts/build_description.py --where     # say where the pack goes, and why; builds nothing
    python scripts/build_description.py             # build all three into that folder

Sources (private; the script adds them to .gitignore) in .description/: architecture.json, INTERVIEW_GUIDE.md, PROJECT_DOCUMENTATION.md.

Where the pack goes, first match wins:
  1. --dest <folder>
  2. a "Description" folder named by the OMNI_DESCRIPTION_DIR environment variable
  3. a "Description" folder next to the project (its parent folder), or one level higher
     -> inside it, the existing "<Name>_Description" folder of this project (matched loosely: AutoClaim_Description
        belongs to AutoClaimAI), or a new "<Title>_Description"
  4. otherwise <project>/Description/<Title>_Description, added to .gitignore (the Interview Guide is personal)

Files written (only these three are replaced; nothing else in the folder is touched):
  <Title>_Architecture.png   <Title>_Interview_Guide.docx   <Title>_Project_Documentation.docx
The PNG is also copied to docs/images/architecture.png and docs/pdf-source/images/architecture.png, where the
Word documentation and the Project Blueprint include it.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "docs"):          # project: scripts/; plugin: templates/description + templates/docs
    if (p / "build_docx.py").is_file() or (p / "build_architecture.py").is_file():
        sys.path.insert(0, str(p))
SUFFIX = "_Description"


def key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def slug(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_") or "Project"


def front_title(*files: Path) -> str | None:
    for f in files:
        if f.is_file():
            m = re.search(r"^title:\s*(.+)$", f.read_text(encoding="utf-8").split("\n---", 1)[0], re.M)
            if m and "<" not in m.group(1):
                return m.group(1).strip().strip('"')
    return None


def find_description_root(project: Path):
    env = os.environ.get("OMNI_DESCRIPTION_DIR", "").strip().strip('"')
    if env:
        return Path(env), "OMNI_DESCRIPTION_DIR"
    for parent in (project.parent, project.parent.parent):
        for name in ("Description", "description"):
            if (parent / name).is_dir():
                return parent / name, f"existing folder next to the project ({parent / name})"
    return None, None


def match_existing(root: Path, project: Path, title: str):
    wanted = {key(project.name), key(title), key(slug(title))}
    hits = []
    for d in root.iterdir():
        if d.is_dir() and d.name.lower().endswith(SUFFIX.lower()):
            base = key(d.name[: -len(SUFFIX)])
            if len(base) >= 4 and any(w == base or w.startswith(base) or base.startswith(w) for w in wanted if w):
                hits.append((base in wanted, len(base), d))
    if not hits:
        return None, None
    hits.sort(key=lambda h: (h[0], h[1]), reverse=True)
    if len(hits) > 1 and hits[0][:2] == hits[1][:2]:
        return None, f"several folders could belong to this project: {', '.join(h[2].name for h in hits)}; pass --dest"
    return hits[0][2], None


def resolve(project: Path, title: str, dest: str | None):
    if dest:
        return Path(dest), "--dest", False
    root, why = find_description_root(project)
    if root:
        found, problem = match_existing(root, project, title)
        if problem:
            sys.exit(problem)
        if found:
            return found, f"{why}; this project's existing folder", False
        return root / f"{slug(title)}{SUFFIX}", f"{why}; new folder for this project", False
    return project / "Description" / f"{slug(title)}{SUFFIX}", "no Description folder found; inside the project, gitignored", True


def ensure_gitignored(project: Path, paths):
    """Add each path to the project's .gitignore unless Git already ignores it (works when the project is a repo
    or sits inside one); the sources and the guide are personal."""
    top = subprocess.run(["git", "-C", str(project), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if top.returncode != 0:
        return
    root = Path(top.stdout.strip()).resolve()
    for rel in paths:
        probe = (project / rel.strip("/") / "x").resolve().relative_to(root).as_posix()
        if subprocess.run(["git", "-C", str(root), "check-ignore", "-q", probe], capture_output=True).returncode != 0:
            with open(project / ".gitignore", "a", encoding="utf-8") as f:
                f.write(f"\n# Description pack sources and output (personal interview guide): never committed\n{rel}\n")
            print(f"Added {rel} to {project / '.gitignore'}")


def refuse_if_tracked(dest: Path):
    """The pack is for the owner only: stop if the destination sits in a Git work tree that does not ignore it."""
    probe = dest
    while not probe.exists():
        probe = probe.parent
    top = subprocess.run(["git", "-C", str(probe), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if top.returncode != 0:
        return                                   # not inside any repo: nothing can upload it
    rel = (dest / "x").resolve().relative_to(Path(top.stdout.strip()).resolve()).as_posix()
    if subprocess.run(["git", "-C", top.stdout.strip(), "check-ignore", "-q", rel], capture_output=True).returncode != 0:
        sys.exit(f"Refusing: {dest} is inside the Git repo {top.stdout.strip()} and not ignored. The Description pack "
                 "never goes to GitHub: add it to that repo's .gitignore or pass --dest outside the repo.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--project", default=".")
    ap.add_argument("--src", default=".description", help="folder with the three sources")
    ap.add_argument("--title", help="project title (default: title in docs/DOCUMENTATION.md)")
    ap.add_argument("--dest", help="folder to write the pack into (skips the search)")
    ap.add_argument("--where", action="store_true", help="print the destination and exit")
    a = ap.parse_args()

    project = Path(a.project).resolve()
    src = (project / a.src) if not Path(a.src).is_absolute() else Path(a.src)
    title = a.title or front_title(project / "docs/DOCUMENTATION.md", src / "PROJECT_DOCUMENTATION.md") or project.name
    dest, why, inside = resolve(project, title, a.dest)
    print(f"Description pack: {dest}\n  because: {why}")
    if a.where:
        return

    missing = [n for n in ("architecture.json", "INTERVIEW_GUIDE.md", "PROJECT_DOCUMENTATION.md") if not (src / n).is_file()]
    if missing:
        sys.exit(f"Missing sources in {src}: {', '.join(missing)} (copy them from templates/description/)")
    from build_architecture import draw
    import json
    from build_docx import build as build_docx

    ensure_gitignored(project, ["/" + src.relative_to(project).as_posix() + "/"] if src.is_relative_to(project) else [])
    if inside:
        ensure_gitignored(project, ["/Description/"])
    refuse_if_tracked(dest)
    dest.mkdir(parents=True, exist_ok=True)
    s = slug(title)
    png = draw(json.loads((src / "architecture.json").read_text(encoding="utf-8")), src / "architecture.png", 110)
    out = {"png": dest / f"{s}_Architecture.png",
           "guide": dest / f"{s}_Interview_Guide.docx",
           "doc": dest / f"{s}_Project_Documentation.docx"}
    shutil.copy2(png, out["png"])
    for rel in ("docs/images/architecture.png", "docs/pdf-source/images/architecture.png"):
        target = project / rel
        if target.parent.parent.is_dir():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(png, target)
    build_docx(src / "INTERVIEW_GUIDE.md", out["guide"])
    build_docx(src / "PROJECT_DOCUMENTATION.md", out["doc"])
    for f in out.values():
        print(f"  wrote {f.name} ({f.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
