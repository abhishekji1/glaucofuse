"""Deploy a project to a Hugging Face Space (default: Gradio SDK on free ZeroGPU hardware).

Copy to <project>/scripts/deploy_space.py. Examples:
  python scripts/deploy_space.py --space OWNER/NAME --secrets-from "D:/keys/.env" --secret-keys "LLM_*,HF_TOKEN"
  python scripts/deploy_space.py --space OWNER/NAME            # CI: HF_TOKEN env, secrets already set

Auth: HF_TOKEN env var (CI) or the cached `hf auth login` token (local). The token's account must own
the Space namespace (check `HfApi(token=...).whoami()`), or the upload fails.
Only an explicit allow-list (--include) is uploaded, so .env/.venv/.git never leave the machine.
The Space card (front matter + short text) is deploy/hf/README.md, uploaded as the Space's README.md, so the
GitHub README.md stays free of front matter (GitHub would render it as a table above the demo GIF).
Without deploy/hf/README.md the root README.md is uploaded as before. --dry-run lists the files and exits.
Secret values are read from the dotenv file and sent straight to the Space; they are never printed.
Facts (2026-12): free accounts get 402 for Docker/Gradio on cpu-basic; Gradio on zero-a10g is free
(up to 2 ZeroGPU Spaces; account >30 days, verified email). Static Spaces are free.
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import time
from pathlib import Path

DEFAULT_INCLUDE = ["glaucofuse/*.py", "app/*", "samples/*", "gradio_app.py", "requirements.txt"]
DEFAULT_CARD = "deploy/hf/README.md"
NEVER = {".git", ".venv", "venv", "__pycache__", "node_modules", ".omni", "Description", ".description",  # owner-only
         ".weights", ".github", "ACCESS.md", ".env", "data"}


def collect(folder: Path, patterns: list[str]) -> list[str]:
    """Relative POSIX paths under folder that match any allow pattern (fnmatch, like upload_folder)."""
    pats = [p + "*" if p.endswith("/") else p for p in patterns]
    found = []
    for f in sorted(folder.rglob("*")):
        rel = f.relative_to(folder).as_posix()
        if f.is_file() and not NEVER.intersection(rel.split("/")) and not f.name.startswith(".env"):
            if any(fnmatch.fnmatchcase(rel, p) for p in pats):
                found.append(rel)
    return found


def plan_upload(folder: Path, patterns: list[str], card: str | None) -> list[tuple[str, Path]]:
    """(path in the Space, local file) pairs. A Space card replaces the root README.md."""
    files = [(rel, folder / rel) for rel in collect(folder, patterns)]
    card_path = folder / card if card else None
    if card_path and card_path.is_file():
        files = [(r, f) for r, f in files if r != "README.md" and f != card_path]
        files.append(("README.md", card_path))
    elif (folder / "README.md").is_file() and not (folder / "README.md").read_text(encoding="utf-8").startswith("---"):
        print(f"WARNING: README.md has no Space front matter and {card or DEFAULT_CARD} does not exist; "
              "the Space will not build. Write the Space card there (templates/hf/SPACE_README.template.md).")
    return files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default=os.getenv("HF_SPACE"), required=os.getenv("HF_SPACE") is None)
    ap.add_argument("--folder", default=str(Path(__file__).resolve().parent.parent), help="project root")
    ap.add_argument("--sdk", default="gradio", choices=["gradio", "docker", "static"])
    ap.add_argument("--hardware", default="zero-a10g", help="zero-a10g (free, Gradio only), cpu-basic (PRO)...")
    ap.add_argument("--private", action="store_true", help="private Space (default public)")
    ap.add_argument("--secrets-from", help="dotenv file to read secret values from")
    ap.add_argument("--secret-keys", default="", help="comma-separated names or patterns (e.g. LLM_*) to copy into Space secrets")
    ap.add_argument("--include", action="append", help="glob to upload (repeatable); default: common app files")
    ap.add_argument("--card", default=DEFAULT_CARD, help="Space card uploaded as README.md (default: deploy/hf/README.md if present)")
    ap.add_argument("--wait", action="store_true", help="poll until the Space is RUNNING (or errors)")
    ap.add_argument("--prune", action="store_true", help="delete Space files that are not in the allow-list")
    ap.add_argument("--var", action="append", default=[], help="Space variable NAME=VALUE (repeatable)")
    ap.add_argument("--dry-run", action="store_true", help="list what would be uploaded, then exit (no network)")
    args = ap.parse_args()

    files = plan_upload(Path(args.folder), args.include or DEFAULT_INCLUDE, args.card)
    if not files:
        raise SystemExit("Nothing matches the include patterns; nothing to upload")
    if args.dry_run:
        for in_repo, local in files:
            print(f"{in_repo}" + (f"  <- {local.relative_to(args.folder).as_posix()}" if Path(in_repo) != local.relative_to(args.folder) else ""))
        if args.prune and os.getenv("HF_TOKEN"):   # read-only listing of what --prune would delete
            from huggingface_hub import HfApi
            keep = {r for r, _ in files} | {".gitattributes"}
            stale = [p for p in HfApi(token=os.getenv("HF_TOKEN")).list_repo_files(args.space, repo_type="space") if p not in keep]
            print("would delete:", ", ".join(stale) or "nothing")
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    if not api.repo_exists(args.space, repo_type="space"):   # never re-request hardware for an existing Space
        api.create_repo(
            args.space, repo_type="space", space_sdk=args.sdk,
            space_hardware=args.hardware if args.sdk != "static" else None,
            private=args.private, exist_ok=True,
        )
    print(f"Space ready: {args.space}")

    if args.secrets_from and args.secret_keys:
        from dotenv import dotenv_values

        values = dotenv_values(args.secrets_from.strip().strip('"'))
        wanted = []
        for pat in [k.strip() for k in args.secret_keys.split(",") if k.strip()]:
            hits = [n for n in values if fnmatch.fnmatchcase(n, pat)] if any(c in pat for c in "*?[") else [pat]
            if not hits:
                print(f"WARNING: no key matches {pat}")
            wanted += [h for h in hits if h not in wanted]
        for key in wanted:
            if values.get(key):
                api.add_space_secret(args.space, key, values[key])
                print(f"Secret set: {key}")
            else:
                print(f"WARNING: {key} not found in {args.secrets_from}")

    from huggingface_hub import CommitOperationDelete
    keep = {r for r, _ in files} | {".gitattributes"}
    stale = [p for p in api.list_repo_files(args.space, repo_type="space") if p not in keep] if args.prune else []
    if stale:
        print(f"Removing files no longer in the allow-list: {', '.join(stale)}")
    for kv in args.var:
        k, v = kv.split("=", 1); api.add_space_variable(args.space, k, v); print(f"Variable set: {k}={v}")
    commit = api.create_commit(
        repo_id=args.space, repo_type="space",
        operations=[CommitOperationAdd(path_in_repo=r, path_or_fileobj=str(f)) for r, f in files]
        + [CommitOperationDelete(path_in_repo=p) for p in stale],
        commit_message=os.getenv("DEPLOY_MESSAGE", "Deploy"),
    )
    print(f"Files: {len(files)} ({', '.join(r for r, _ in files[:8])}{', ...' if len(files) > 8 else ''})")
    print(f"Uploaded: {getattr(commit, 'commit_url', commit)}")
    print(f"Space page: https://huggingface.co/spaces/{args.space}")

    if args.wait:
        last = None
        for _ in range(60):
            rt = api.get_space_runtime(args.space)
            if rt.stage != last:
                print(f"stage={rt.stage} hardware={rt.hardware}", flush=True)
                last = rt.stage
            if rt.stage in ("RUNNING", "RUNTIME_ERROR", "BUILD_ERROR", "CONFIG_ERROR", "NO_APP_FILE"):
                if rt.raw.get("errorMessage"):
                    print("error:", rt.raw["errorMessage"][:2000])
                raise SystemExit(0 if rt.stage == "RUNNING" else 1)
            time.sleep(10)
        raise SystemExit("Timed out waiting for the Space")


if __name__ == "__main__":
    main()
