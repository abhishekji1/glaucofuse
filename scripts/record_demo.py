"""Record the README demo from the running app: a full MP4, a looping hero GIF, a poster and a social card.

Copy to <project>/scripts/record_demo.py. Needs Playwright with Chromium and an ffmpeg binary, in the
project venv as dev dependencies (never in the app's runtime requirements):

    pip install playwright imageio-ffmpeg && python -m playwright install chromium

    python scripts/record_demo.py --check                                   # tools only, records nothing
    python scripts/record_demo.py                                           # base_url from docs/media/demo.json
    python scripts/record_demo.py --base-url https://<owner>-<space>.hf.space --environment live
    python scripts/record_demo.py --from-video docs/media/demo.mp4       # vhs or screen recording: GIF, poster, card

The journey lives in docs/media/demo.json (start from templates/demo/demo.template.json). Each step is one
action; targets are CSS or Playwright selectors ("#ask", "text=Ask") or a dict:
{"role": "button", "name": "Ask"}, {"label": "Question"}, {"placeholder": "..."}, {"text": "..."}, {"testid": "..."}.

    {"id": "open",   "goto": "/", "caption": "Open the app"}
    {"id": "ask",    "fill": {"label": "Question"}, "text": "What is the refund window?"}
    {"id": "send",   "click": {"role": "button", "name": "Ask"}}
    {"id": "answer", "wait_for": {"text": "[1]"}, "timeout": 90, "caption": "A cited answer"}
    {"upload": "input[type=file]", "files": ["samples/policy.txt"]}
    {"press": "Enter"}   {"hover": "#chip-1"}   {"scroll": "bottom"}   {"pause": 2.5}
    {"screenshot": "answer.png"}          -> docs/pdf-source/images/answer.png (for the User Manual)

Every step may carry "caption" (shown at the bottom of the video until the next caption) and "wait"
(seconds to hold afterwards; default "step_pause"). A wait_for that times out fails the recording: a demo
that does not show the real result is never written.

Safety: header values may name an environment variable as $env:NAME; they are sent, never written out.
A fill text may use $env:NAME only when the target is a password field, so a secret never appears on screen.
"blur" lists selectors blurred in every frame (emails, account names). Record with a demo account only.

Outputs (in --out, default docs/media): demo.mp4 (full, H.264), demo.gif (hero clip, looping),
demo-poster.png, social-preview.png (1280x640, for the repo's social preview) and demo_report.json.
Frames for a visual check are written to a temporary folder and their paths printed: look at them.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ENV_RE = re.compile(r"\$env:([A-Za-z_][A-Za-z0-9_]*)")
SECRET_RE = re.compile(r"(gsk_[A-Za-z0-9]{20,}|\bsk-[A-Za-z0-9_\-]{20,}|\bhf_[A-Za-z0-9]{20,}|\bAKIA[0-9A-Z]{16}\b|"
                       r"\bgh[pousr]_[A-Za-z0-9]{30,}|\bAIza[0-9A-Za-z_\-]{30,})")
ACTIONS = ("goto", "click", "fill", "press", "upload", "wait_for", "hover", "scroll", "pause", "screenshot")

OVERLAY_JS = r"""
(() => {
  const cfg = %s;
  const install = () => {
    if (document.getElementById('__omni_cursor')) return;
    const root = document.documentElement;
    const c = document.createElement('div');
    c.id = '__omni_cursor';
    c.style.cssText = 'position:fixed;z-index:2147483647;width:20px;height:20px;margin:-10px 0 0 -10px;' +
      'border-radius:50%%;background:rgba(255,72,72,.55);border:2px solid #fff;box-shadow:0 0 6px rgba(0,0,0,.45);' +
      'pointer-events:none;left:-50px;top:-50px;transition:transform .12s ease';
    root.appendChild(c);
    document.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
    document.addEventListener('mousedown', () => { c.style.transform = 'scale(.6)'; }, true);
    document.addEventListener('mouseup', () => { c.style.transform = 'scale(1)'; }, true);
    if (cfg.blur.length) {
      const s = document.createElement('style');
      s.textContent = cfg.blur.map(sel => sel + '{filter:blur(8px)!important}').join('\n');
      root.appendChild(s);
    }
  };
  window.__omniCaption = (text) => {
    let b = document.getElementById('__omni_caption');
    if (!text) { if (b) b.remove(); return; }
    if (!b) {
      b = document.createElement('div');
      b.id = '__omni_caption';
      b.style.cssText = 'position:fixed;z-index:2147483646;left:50%%;bottom:28px;transform:translateX(-50%%);' +
        'max-width:80%%;padding:10px 22px;border-radius:12px;background:rgba(17,17,17,.82);color:#fff;' +
        'font:600 22px/1.35 system-ui,Segoe UI,Arial,sans-serif;text-align:center;pointer-events:none';
      document.documentElement.appendChild(b);
    }
    b.textContent = text;
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', install); else install();
})();
"""


def find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # bundled static ffmpeg: pip install imageio-ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def check_tools() -> dict:
    found = {"ffmpeg": find_ffmpeg(), "playwright": None, "chromium": None}
    try:
        from playwright.sync_api import sync_playwright
        found["playwright"] = "installed"
        with sync_playwright() as p:
            path = p.chromium.executable_path
            found["chromium"] = path if path and Path(path).exists() else None
    except Exception as e:
        found["playwright"] = found["playwright"] or f"missing ({type(e).__name__})"
    return found


def resolve_env(value: str) -> str:
    def sub(m):
        if m.group(1) not in os.environ:
            raise SystemExit(f"Environment variable {m.group(1)} is not set (named in demo.json)")
        return os.environ[m.group(1)]
    return ENV_RE.sub(sub, value)


def ffmpeg(exe: str, *args: str) -> str:
    proc = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {proc.stderr.strip()[-1500:]}")
    return proc.stderr


def duration_of(exe: str, path: Path) -> float:
    proc = subprocess.run([exe, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0


def locate(page, target):
    if isinstance(target, str):
        return page.locator(target).first
    if not isinstance(target, dict):
        raise ValueError(f"target must be a selector string or a dict, got {target!r}")
    exact = bool(target.get("exact", False))
    if "role" in target:
        return page.get_by_role(target["role"], name=target.get("name"), exact=exact).first
    for key, fn in (("label", page.get_by_label), ("placeholder", page.get_by_placeholder),
                    ("text", page.get_by_text), ("testid", page.get_by_test_id)):
        if key in target:
            return (fn(target[key]) if key == "testid" else fn(target[key], exact=exact)).first
    if "css" in target:
        return page.locator(target["css"]).first
    raise ValueError(f"unknown target {target!r}")


def glide_to(page, loc, timeout_ms):
    loc.scroll_into_view_if_needed(timeout=timeout_ms)
    box = loc.bounding_box()
    if box:
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=18)


def set_caption(page, text):
    try:
        page.evaluate("t => window.__omniCaption && window.__omniCaption(t)", text or "")
    except Exception:
        pass  # page mid-navigation; the next step sets it again


def run_steps(page, cfg, base_url, images_dir: Path, t0: float, log):
    default_wait = float(cfg.get("step_pause", 0.8))
    typing_ms = int(cfg.get("typing_delay_ms", 45))
    caption, marks, first_paint = "", [], None
    for i, step in enumerate(cfg["steps"], 1):
        sid = step.get("id") or f"step{i}"
        action = next((a for a in ACTIONS if a in step), None)
        if not action:
            raise SystemExit(f"step {sid}: needs one of {', '.join(ACTIONS)}")
        timeout_ms = int(float(step.get("timeout", 30)) * 1000)
        marks.append({"id": sid, "action": action, "t": round(time.monotonic() - t0, 2)})
        if "caption" in step:
            caption = step["caption"]
            set_caption(page, caption)
        log(f"  {sid}: {action}")
        try:
            if action == "goto":
                url = step["goto"] if step["goto"].startswith("http") else base_url.rstrip("/") + "/" + step["goto"].lstrip("/")
                page.goto(url, wait_until=step.get("until", "load"), timeout=max(timeout_ms, 60000))
                if first_paint is None:
                    first_paint = time.monotonic() - t0
                set_caption(page, caption)
            elif action == "click":
                loc = locate(page, step["click"])
                glide_to(page, loc, timeout_ms)
                loc.click(timeout=timeout_ms)
            elif action == "fill":
                loc = locate(page, step["fill"])
                text = str(step.get("text", ""))
                if ENV_RE.search(text):
                    if (loc.get_attribute("type", timeout=timeout_ms) or "").lower() != "password":
                        raise SystemExit(f"step {sid}: $env: values may only be typed into password fields")
                    text = resolve_env(text)
                glide_to(page, loc, timeout_ms)
                loc.click(timeout=timeout_ms)
                if step.get("clear", True):
                    loc.fill("", timeout=timeout_ms)
                loc.press_sequentially(text, delay=int(step.get("typing_delay_ms", typing_ms)), timeout=max(timeout_ms, 60000))
            elif action == "press":
                if "target" in step:
                    locate(page, step["target"]).press(step["press"], timeout=timeout_ms)
                else:
                    page.keyboard.press(step["press"])
            elif action == "upload":
                files = [str(Path(f)) for f in step["files"]]
                for f in files:
                    if not Path(f).is_file():
                        raise SystemExit(f"step {sid}: file not found: {f}")
                locate(page, step["upload"]).set_input_files(files, timeout=timeout_ms)
            elif action == "wait_for":
                locate(page, step["wait_for"]).wait_for(state=step.get("state", "visible"), timeout=timeout_ms)
            elif action == "hover":
                loc = locate(page, step["hover"])
                glide_to(page, loc, timeout_ms)
                loc.hover(timeout=timeout_ms)
            elif action == "scroll":
                where = step["scroll"]
                if where in ("bottom", "top"):
                    page.evaluate(f"window.scrollTo({{top: {'document.body.scrollHeight' if where == 'bottom' else 0}, behavior: 'smooth'}})")
                else:
                    locate(page, where).scroll_into_view_if_needed(timeout=timeout_ms)
            elif action == "pause":
                time.sleep(float(step["pause"]))
            elif action == "screenshot":
                images_dir.mkdir(parents=True, exist_ok=True)
                set_caption(page, "")
                page.screenshot(path=str(images_dir / step["screenshot"]))
                set_caption(page, caption)
        except SystemExit:
            raise
        except Exception as e:
            raise SystemExit(f"step {sid} ({action}) failed: {type(e).__name__}: {str(e).splitlines()[0][:300]}")
        if action != "pause":
            time.sleep(float(step.get("wait", default_wait)))
    set_caption(page, caption)
    time.sleep(float(cfg.get("end_hold", 2.0)))
    return marks, first_paint or 0.0


def make_gif(exe, src: Path, out: Path, start: float, seconds: float, speed: float, width: int, fps: int, max_mb: float, log):
    tries = [(width, fps), (int(width * 0.85), fps), (int(width * 0.85), max(8, fps - 2)), (int(width * 0.7), 8), (640, 8)]
    for w, f in tries:
        vf = (f"setpts=PTS/{speed},fps={f},scale={w}:-2:flags=lanczos,split[a][b];"
              f"[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle")
        ffmpeg(exe, "-ss", f"{start:.2f}", "-t", f"{seconds * speed:.2f}", "-i", str(src), "-vf", vf, "-loop", "0", str(out))
        mb = out.stat().st_size / 1e6
        log(f"  demo.gif {w}px {f} fps: {mb:.1f} MB")
        if mb <= max_mb:
            return {"width": w, "fps": f, "mb": round(mb, 2)}
    return {"width": w, "fps": f, "mb": round(mb, 2), "over_budget": True}


def record(cfg, base_url, vw, vh, headers, tmp: Path, images: Path, headed: bool, log):
    """Run the journey in Chromium with video on. Returns (raw video, step marks, seconds to trim at the start)."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not headed)
        ctx = browser.new_context(viewport={"width": vw, "height": vh}, record_video_dir=str(tmp),
                                  record_video_size={"width": vw, "height": vh}, extra_http_headers=headers or None,
                                  color_scheme=cfg.get("color_scheme", "light"), locale=cfg.get("locale", "en-US"))
        ctx.add_init_script(OVERLAY_JS % json.dumps({"blur": cfg.get("blur", [])}))
        page = ctx.new_page()
        t0 = time.monotonic()
        try:
            marks, first_paint = run_steps(page, cfg, base_url, images, t0, log)
        except BaseException:
            ctx.close()
            browser.close()
            shutil.rmtree(tmp, ignore_errors=True)  # a failed journey leaves no video behind
            raise
        video = page.video
        ctx.close()
        browser.close()
        return Path(video.path()), marks, max(0.0, first_paint - 0.3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="docs/media/demo.json")
    ap.add_argument("--base-url", help="overrides base_url in the config (use the live URL after deploying)")
    ap.add_argument("--environment", default=None, help="local or live (written to demo_report.json)")
    ap.add_argument("--out", default="docs/media")
    ap.add_argument("--images", default="docs/pdf-source/images", help="where screenshot steps write PNGs")
    ap.add_argument("--headed", action="store_true", help="show the browser (debugging the journey)")
    ap.add_argument("--keep-raw", action="store_true", help="keep Playwright's raw .webm next to the outputs")
    ap.add_argument("--check", action="store_true", help="report Playwright, Chromium and ffmpeg, then exit")
    ap.add_argument("--from-video", help="skip the browser: build the outputs from an existing recording (vhs, screen capture)")
    args = ap.parse_args()

    tools = check_tools()
    if args.check:
        for k, v in tools.items():
            print(f"{k:<11} {v or 'MISSING'}")
        if not tools["chromium"]:
            print("fix: pip install playwright && python -m playwright install chromium")
        if not tools["ffmpeg"]:
            print("fix: pip install imageio-ffmpeg (or put ffmpeg on PATH)")
        raise SystemExit(0 if all(tools.values()) else 1)
    if not tools["ffmpeg"]:
        raise SystemExit("No ffmpeg: pip install imageio-ffmpeg (or put ffmpeg on PATH)")
    if not tools["chromium"] and not args.from_video:
        raise SystemExit("No Playwright Chromium: pip install playwright && python -m playwright install chromium")
    exe = tools["ffmpeg"]

    cfg_path = Path(args.config)
    cfg = {} if args.from_video and not cfg_path.is_file() else json.loads(cfg_path.read_text(encoding="utf-8"))
    base_url = (args.base_url or cfg.get("base_url", "")).rstrip("/")
    if not base_url and not args.from_video:
        raise SystemExit("No base_url in the config and no --base-url")
    env_name = args.environment or ("recording" if args.from_video else
                                    "local" if re.search(r"//(127\.0\.0\.1|localhost)", base_url) else "live")
    vw, vh = int(cfg.get("viewport", {}).get("width", 1280)), int(cfg.get("viewport", {}).get("height", 720))
    headers = {k: resolve_env(str(v)) for k, v in cfg.get("headers", {}).items()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="omni-demo-"))
    log = lambda s: print(s, flush=True)

    if args.from_video:
        src = Path(args.from_video)
        if not src.is_file():
            raise SystemExit(f"Not found: {src}")
        raw = tmp / f"source{src.suffix}"
        shutil.copy2(src, raw)  # the source may be docs/media/demo.mp4 itself, which is rewritten below
        marks, trim = [], float(cfg.get("trim_start", 0))
        log(f"Building the demo outputs from {src}")
    else:
        log(f"Recording {base_url} ({env_name}) at {vw}x{vh}")
        raw, marks, trim = record(cfg, base_url, vw, vh, headers, tmp, Path(args.images), args.headed, log)

    mp4 = out / "demo.mp4"
    mp4_w = int(cfg.get("mp4", {}).get("width", vw))
    ffmpeg(exe, "-ss", f"{trim:.2f}", "-i", str(raw), "-vf", f"fps=30,scale={mp4_w}:-2:flags=lanczos",
           "-c:v", "libx264", "-preset", "slow", "-crf", str(cfg.get("mp4", {}).get("crf", 26)),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(mp4))
    total = duration_of(exe, mp4)
    marks = [{**m, "t": round(max(0.0, m["t"] - trim), 2)} for m in marks]
    log(f"  demo.mp4 {total:.1f} s, {mp4.stat().st_size / 1e6:.1f} MB")

    hero = cfg.get("hero", {})
    start = next((m["t"] for m in marks if m["id"] == hero.get("from")), 0.0) if hero.get("from") else float(hero.get("start", 0))
    seconds = min(float(hero.get("seconds", 15)), max(1.0, total - start))
    g = cfg.get("gif", {})
    gif = make_gif(exe, mp4, out / "demo.gif", start, seconds, float(hero.get("speed", 1.0)),
                   int(g.get("width", 960)), int(g.get("fps", 10)), float(g.get("max_mb", 5)), log)

    poster_t = float(hero["poster_at"]) if "poster_at" in hero else total - 1.0  # default: the final result
    ffmpeg(exe, "-ss", f"{max(0.0, poster_t):.2f}", "-i", str(mp4), "-frames:v", "1", str(out / "demo-poster.png"))
    ffmpeg(exe, "-i", str(out / "demo-poster.png"), "-vf",
           "scale=1280:640:force_original_aspect_ratio=increase,crop=1280:640", str(out / "social-preview.png"))

    check_dir = Path(tempfile.mkdtemp(prefix="omni-demo-check-"))
    frames = []
    for k in range(1, 5):
        f = check_dir / f"frame_{k * 20:02d}pct.png"
        ffmpeg(exe, "-ss", f"{total * k / 5:.2f}", "-i", str(mp4), "-frames:v", "1", "-vf", "scale=960:-2", str(f))
        frames.append(str(f))

    warnings = []
    lo, hi = cfg.get("target_seconds", [60, 90])
    if not lo <= total <= hi:
        warnings.append(f"full demo is {total:.0f} s; the target is {lo} to {hi} s (adjust waits, pauses or steps)")
    if gif.get("over_budget"):
        warnings.append(f"demo.gif is {gif['mb']} MB, over the {g.get('max_mb', 5)} MB budget: shorten hero.seconds")
    if args.keep_raw:
        shutil.copy2(raw, out / "demo-raw.webm")
    shutil.rmtree(tmp, ignore_errors=True)

    report = {"recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "environment": env_name,
              "base_url": SECRET_RE.sub("[redacted]", base_url.split("?")[0]), "duration_s": round(total, 1),
              "hero": {"start_s": round(start, 2), "seconds": round(seconds, 1), **gif},
              "files": {f.name: f.stat().st_size for f in sorted(out.iterdir())
                        if f.name in ("demo.mp4", "demo.gif", "demo-poster.png", "social-preview.png")},
              "steps": marks, "warnings": warnings}
    (out / "demo_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {out}/demo.mp4, demo.gif, demo-poster.png, social-preview.png, demo_report.json")
    log("Look at these frames before committing (secrets, personal data, broken layout):")
    for f in frames:
        log(f"  {f}")
    for w in warnings:
        log(f"WARNING: {w}")


if __name__ == "__main__":
    main()
