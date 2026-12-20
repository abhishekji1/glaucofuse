"""Measure the project's performance for the Performance Metrics PDF: pings, load capacity, sleep and cold start,
LLM provider speed, and model evaluation metrics.

Copy to <project>/scripts/measure_performance.py. Python 3 standard library; psutil is optional (CPU and memory of
the app process during the load test).

    python scripts/measure_performance.py                                    # local app, every section in the config
    python scripts/measure_performance.py --base-url https://<live> --environment live --allow-live-load
    python scripts/measure_performance.py --only ping llm metrics            # skip load and sleep

Reads docs/pdf-source/performance.json and writes, next to it:
  performance_<environment>.md    fragment that PERFORMANCE.md pulls in with  <!-- include: performance_local.md -->
  performance_<environment>.json  raw numbers for the record

performance.json (every block is optional):

    {
      "base_url": "http://127.0.0.1:7860",
      "headers": {"Authorization": "Bearer $env:HF_TOKEN"},
      "ping": {"count": 20, "endpoints": [
          {"name": "Health", "method": "GET", "path": "/api/health"},
          {"name": "Home page", "path": "/"},
          {"name": "Ask (calls the LLM)", "method": "POST", "path": "/api/ask", "json": {"question": "Refund period?"},
           "count": 3, "llm": true}]},
      "load": {"endpoint": {"name": "Health", "path": "/api/health"}, "concurrency": [1, 5, 10, 25, 50],
               "step_seconds": 15, "p95_target_ms": 1000, "max_error_rate": 0.01, "live_max_concurrency": 20},
      "sleep": {"hf_space": "owner/space-name", "token_env": "HF_TOKEN"},
      "llm_bench": {"router": "app/llm_router.py", "calls": 3, "max_tokens": 64},
      "metrics_files": [{"name": "Damage classifier", "path": "reports/eval_test.json", "split": "test (1,200 images)"}],
      "process": {"pid_file": "data/app.pid"}
    }

Safety: a load test against anything that is not localhost needs --allow-live-load and is capped at
live_max_concurrency (default 20) and 20 s per step. Endpoints marked "llm": true are never load tested (they spend
provider quota and money) and are pinged at most `count` times (default 3). LLM benchmark calls are capped at 5 per
provider. Header values written as $env:NAME are read from the environment and never written to any output.
"""
from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
import os
import platform
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ENV_RE = re.compile(r"\$env:([A-Za-z_][A-Za-z0-9_]*)")
SECRET_RE = re.compile(r"(gsk_[A-Za-z0-9]{20,}|\bsk-[A-Za-z0-9_\-]{20,}|\bhf_[A-Za-z0-9]{20,}|\bAKIA[0-9A-Z]{16}\b|"
                       r"\bgh[pousr]_[A-Za-z0-9]{30,}|\bAIza[0-9A-Za-z_\-]{30,})")
LIVE_CAP_CONCURRENCY, LIVE_CAP_SECONDS, LLM_PING_CAP, LLM_BENCH_CAP = 20, 20, 5, 5


def scrub(text: str) -> str:
    return SECRET_RE.sub("[redacted]", str(text))


def resolve(headers: dict) -> dict:
    return {k: ENV_RE.sub(lambda m: os.environ.get(m.group(1), ""), str(v)) for k, v in (headers or {}).items()}


def pct(values, p):
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def fmt_ms(x):
    return "-" if x is None else (f"{x:,.0f} ms" if x >= 100 else f"{x:.1f} ms")


def is_local(url: str) -> bool:
    return bool(re.match(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:|/|$)", url))


# --------------------------------------------------------------------------------------------------- HTTP
class Client:
    """One persistent connection (keep-alive), reconnecting after errors. One per thread."""

    def __init__(self, base_url: str, headers: dict, timeout: float):
        u = urllib.parse.urlsplit(base_url)
        self.https, self.host, self.prefix = u.scheme == "https", u.netloc, u.path.rstrip("/")
        self.headers, self.timeout, self.conn = headers, timeout, None

    def _connect(self):
        cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        self.conn = cls(self.host, timeout=self.timeout)

    def request(self, ep: dict):
        method = ep.get("method", "GET").upper()
        body, headers = None, dict(self.headers)
        if "json" in ep:
            body = json.dumps(ep["json"]).encode()
            headers["Content-Type"] = "application/json"
        t0 = time.perf_counter()
        try:
            if self.conn is None:
                self._connect()
            self.conn.request(method, self.prefix + ep.get("path", "/"), body=body, headers=headers)
            resp = self.conn.getresponse()
            data = resp.read()
            ms = (time.perf_counter() - t0) * 1000
            if resp.getheader("Connection", "").lower() == "close":
                self.close()
            return resp.status, ms, len(data), None
        except Exception as e:  # timeouts, resets, refused connections count as errors, not crashes
            self.close()
            return None, (time.perf_counter() - t0) * 1000, 0, type(e).__name__

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
        self.conn = None


def ok_status(status, ep):
    return status == ep.get("expect_status", 200)


# --------------------------------------------------------------------------------------------------- sections
def run_ping(cfg, base_url, headers, timeout):
    rows = []
    for ep in cfg.get("endpoints", []):
        count = int(ep.get("count", cfg.get("count", 20)))
        if ep.get("llm"):
            count = min(count, LLM_PING_CAP)
        client = Client(base_url, headers, timeout)
        times, statuses, errors = [], [], []
        for _ in range(count):
            status, ms, _size, err = client.request(ep)
            statuses.append(status)
            if err or not ok_status(status, ep):
                errors.append(err or f"HTTP {status}")
            else:
                times.append(ms)
        client.close()
        first = None
        if times:
            first = times[0]
        rows.append({"name": ep.get("name", ep.get("path", "/")), "path": ep.get("path", "/"),
                     "method": ep.get("method", "GET").upper(), "llm": bool(ep.get("llm")), "requests": count,
                     "ok": len(times), "first_ms": first, "min_ms": min(times) if times else None,
                     "p50_ms": pct(times, 50), "p95_ms": pct(times, 95), "p99_ms": pct(times, 99),
                     "max_ms": max(times) if times else None,
                     "mean_ms": statistics.fmean(times) if times else None,
                     "errors": sorted(set(errors))[:5]})
        print(f"ping  {rows[-1]['name']:<28} ok {len(times)}/{count}  p50 {fmt_ms(rows[-1]['p50_ms'])}  p95 {fmt_ms(rows[-1]['p95_ms'])}")
    return rows


class Sampler(threading.Thread):
    """CPU and memory of the app process (and its children) while the load test runs. Needs psutil."""

    def __init__(self, pid):
        super().__init__(daemon=True)
        import psutil  # noqa: F401  (ImportError is handled by the caller)
        self.pid, self.stop_flag, self.rss, self.cpu = pid, threading.Event(), [], []

    def run(self):
        import psutil
        try:
            proc = psutil.Process(self.pid)
            procs = [proc] + proc.children(recursive=True)
            for p in procs:
                p.cpu_percent(None)
            while not self.stop_flag.wait(0.5):
                rss = cpu = 0.0
                for p in procs:
                    try:
                        rss += p.memory_info().rss
                        cpu += p.cpu_percent(None)
                    except psutil.Error:
                        pass
                self.rss.append(rss / 2**20)
                self.cpu.append(cpu)
        except Exception:
            pass


def run_load(cfg, base_url, headers, timeout, live, allow_live):
    ep = cfg.get("endpoint") or {"name": "Home page", "path": "/"}
    if ep.get("llm"):
        return {"skipped": "the load endpoint calls the LLM; load tests never spend provider quota. Pick a non-LLM endpoint."}
    if live and not allow_live:
        return {"skipped": "not localhost; rerun with --allow-live-load to load test the deployment (capped)"}
    levels = [int(c) for c in cfg.get("concurrency", [1, 5, 10, 25, 50])]
    seconds = float(cfg.get("step_seconds", 15))
    if live:
        cap = int(cfg.get("live_max_concurrency", LIVE_CAP_CONCURRENCY))
        levels = [c for c in levels if c <= min(cap, LIVE_CAP_CONCURRENCY)] or [1]
        seconds = min(seconds, LIVE_CAP_SECONDS)
    target, max_err = float(cfg.get("p95_target_ms", 1000)), float(cfg.get("max_error_rate", 0.01))
    steps, best, broke = [], None, None
    for c in levels:
        results, lock = [], threading.Lock()
        deadline = time.perf_counter() + seconds

        def worker():
            client, local = Client(base_url, headers, timeout), []
            while time.perf_counter() < deadline:
                local.append(client.request(ep))
            client.close()
            with lock:
                results.extend(local)

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(c)]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join(seconds + timeout + 5)
        wall = time.perf_counter() - t0
        good = [ms for st, ms, _s, err in results if err is None and ok_status(st, ep)]
        limited = sum(1 for st, *_ in results if st == 429)
        errors = len(results) - len(good)
        rate = errors / len(results) if results else 1.0
        p95 = pct(good, 95)
        passed = bool(results) and rate <= max_err and p95 is not None and p95 <= target
        step = {"concurrency": c, "seconds": round(wall, 1), "requests": len(results), "rps": len(good) / wall if wall else 0,
                "p50_ms": pct(good, 50), "p95_ms": p95, "p99_ms": pct(good, 99), "max_ms": max(good) if good else None,
                "errors": errors, "rate_limited": limited, "error_rate": rate, "passed": passed}
        steps.append(step)
        print(f"load  c={c:<4} {step['requests']:>6} req  {step['rps']:7.1f} req/s  p95 {fmt_ms(p95)}  errors {rate:.1%}"
              f"{f'  ({limited} x 429)' if limited else ''}  {'PASS' if passed else 'FAIL'}")
        if passed:
            best = step
        else:
            broke = step
            break                       # stop at the first failing step: no point pushing a server past its limit
    return {"endpoint": ep.get("name", ep.get("path")), "path": ep.get("path", "/"), "p95_target_ms": target,
            "max_error_rate": max_err, "step_seconds": seconds, "steps": steps, "sustained": best, "first_failure": broke,
            "rate_limited": any(s["rate_limited"] for s in steps)}


def run_sleep(cfg, base_url, headers, timeout):
    out = {}
    space = cfg.get("hf_space")
    if space:
        h = {}
        tok = os.environ.get(cfg.get("token_env", "HF_TOKEN"), "")
        if tok:
            h["Authorization"] = f"Bearer {tok}"
        try:
            req = urllib.request.Request(f"https://huggingface.co/api/spaces/{space}/runtime", headers=h)
            with urllib.request.urlopen(req, timeout=30) as r:
                rt = json.loads(r.read().decode())
            hw = rt.get("hardware") or {}
            out.update(space=space, stage=rt.get("stage"), hardware=hw.get("current") or hw.get("requested"),
                       sleep_seconds=rt.get("gcTimeout"), checked=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
        except Exception as e:
            out.update(space=space, error=scrub(f"{type(e).__name__}: {e}"))
    # Wake time: only measured when the app is found asleep. Nothing here puts it to sleep.
    if out.get("stage") in ("SLEEPING",):
        client, t0, status = Client(base_url, headers, timeout), time.perf_counter(), None
        while time.perf_counter() - t0 < 600:
            status, _ms, _s, err = client.request({"path": "/"})
            if status == 200:
                break
            time.sleep(3)
        client.close()
        out["wake_seconds"] = round(time.perf_counter() - t0, 1) if status == 200 else None
        out["wake_note"] = "measured: the Space was asleep at the start of this run" if status == 200 else "did not wake within 10 min"
    elif out.get("stage") == "PAUSED":
        out["wake_note"] = "paused by its owner: it does not wake on a visit until restarted in Settings"
    elif out.get("stage") and out["stage"] != "RUNNING":
        out["wake_note"] = f"stage {out['stage']}: not measured"
    print(f"sleep {json.dumps({k: v for k, v in out.items() if k != 'checked'})}")
    return out


def run_llm_bench(cfg, root):
    path = root / cfg.get("router", "app/llm_router.py")
    if not path.is_file():
        return {"skipped": f"router not found at {path}"}
    spec = importlib.util.spec_from_file_location("llm_router_bench", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                      # dataclasses look the module up while it loads
    spec.loader.exec_module(mod)
    router = mod.LLMRouter.from_env()
    if not hasattr(router, "probe"):
        return {"skipped": "this llm_router.py has no probe(); copy the current template"}
    if not router.entries:
        return {"skipped": "no LLM_<n>_<Name>_API_KEY variables in the environment"}
    calls = min(int(cfg.get("calls", 3)), LLM_BENCH_CAP)
    prompt = cfg.get("prompt", "In two sentences, explain what a search index is.")
    rows = []
    for e in router.entries:
        res = [router.probe(e.priority, messages=[{"role": "user", "content": prompt}],
                            max_tokens=int(cfg.get("max_tokens", 64))) for _ in range(calls)]
        good = [r for r in res if r["ok"]]
        secs = [r["seconds"] for r in good]
        toks = [((r["usage"] or {}).get("completion_tokens") or 0) / r["seconds"] for r in good
                if r["seconds"] and (r["usage"] or {}).get("completion_tokens")]
        rows.append({"priority": e.priority, "provider": e.name, "model": res[0]["model"] if res else None,
                     "calls": calls, "ok": len(good), "p50_s": pct(secs, 50), "max_s": max(secs) if secs else None,
                     "tokens_per_s": statistics.fmean(toks) if toks else None,
                     "errors": sorted({r["error"] for r in res if r["error"]})})
        print(f"llm   #{e.priority} {e.name:<12} {rows[-1]['model']}  ok {len(good)}/{calls}  p50 {rows[-1]['p50_s']}")
    return {"rows": rows, "prompt": prompt, "max_tokens": int(cfg.get("max_tokens", 64))}


def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}{k}." if not isinstance(v, (int, float)) else f"{prefix}{k}"))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[prefix.rstrip(".")] = d
    return out


def run_metrics(files, root):
    rows = []
    for spec in files:
        p = root / spec["path"]
        if not p.is_file():
            rows.append({"name": spec.get("name", spec["path"]), "path": spec["path"], "missing": True})
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        rows.append({"name": spec.get("name", spec["path"]), "path": spec["path"], "split": spec.get("split", ""),
                     "modified": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).strftime("%Y-%m-%d"),
                     "values": flatten(data)})
    return rows


# --------------------------------------------------------------------------------------------------- report
def to_markdown(r):
    L = [f"Measured {r['measured']} against the **{r['environment']}** app at `{r['base_url']}`, from "
         f"{r['client']['os']} ({r['client']['cpus']} CPUs, Python {r['client']['python']}). "
         + ("Live figures include the internet round trip from this machine to the host." if r["environment"] == "live"
            else "Local figures exclude internet latency."), ""]
    if r.get("ping"):
        L += ["### Response times (pings)", "",
              "| Endpoint | Requests | OK | First | p50 | p95 | p99 | Max |", "|---|---|---|---|---|---|---|---|"]
        for x in r["ping"]:
            name = x["name"] + (" (LLM)" if x["llm"] else "")
            L.append(f"| {name} `{x['method']} {x['path']}` | {x['requests']} | {x['ok']} | {fmt_ms(x['first_ms'])} | "
                     f"{fmt_ms(x['p50_ms'])} | {fmt_ms(x['p95_ms'])} | {fmt_ms(x['p99_ms'])} | {fmt_ms(x['max_ms'])} |")
        errs = [f"{x['name']}: {', '.join(x['errors'])}" for x in r["ping"] if x["errors"]]
        L += [""] + ([f"> [!WARNING]\n> Errors: {'; '.join(errs)}", ""] if errs else [])
    ld = r.get("load")
    if ld:
        L += ["### Load capacity", ""]
        if ld.get("skipped"):
            L += [f"Not run: {ld['skipped']}.", ""]
        else:
            L += [f"Endpoint `{ld['path']}` ({ld['endpoint']}), {ld['step_seconds']:.0f} s per step. A step passes when p95 "
                  f"is at most {ld['p95_target_ms']:.0f} ms and at most {ld['max_error_rate']:.0%} of requests fail.", "",
                  "| Concurrent users | Requests | Req/s | p50 | p95 | p99 | Errors | 429s | Result |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for s in ld["steps"]:
                L.append(f"| {s['concurrency']} | {s['requests']:,} | {s['rps']:,.1f} | {fmt_ms(s['p50_ms'])} | {fmt_ms(s['p95_ms'])} | "
                         f"{fmt_ms(s['p99_ms'])} | {s['error_rate']:.1%} | {s['rate_limited']} | {'Pass' if s['passed'] else 'Fail'} |")
            L.append("")
            b, f = ld["sustained"], ld["first_failure"]
            if b:
                L.append(f"**Sustained:** {b['concurrency']} concurrent users at {b['rps']:,.1f} requests per second, p95 "
                         f"{fmt_ms(b['p95_ms'])}." + (f" **First failing step:** {f['concurrency']} users (p95 {fmt_ms(f['p95_ms'])}, "
                                                    f"errors {f['error_rate']:.1%})." if f else " Every step passed; the limit is higher than the largest step."))
            else:
                L.append("**Sustained:** no step passed, not even one user. See the errors above.")
            if ld["rate_limited"]:
                L += ["", "> [!NOTE]\n> The app's own rate limiter answered 429 during the test, so above this level the figure "
                      "measures the limiter (working as intended), not the server. Every request came from one IP address."]
            L.append("")
    r_mem = r.get("resources")
    if r_mem:
        L += ["### Server resources during the load test", "", "| Measure | Value |", "|---|---|"]
        for k, v in r_mem.items():
            L.append(f"| {k} | {v} |")
        L.append("")
    sl = r.get("sleep")
    if sl:
        L += ["### Sleep and cold start", "", "| Item | Value |", "|---|---|"]
        if sl.get("space"):
            L.append(f"| Hugging Face Space | `{sl['space']}` |")
        if sl.get("error"):
            L.append(f"| Runtime check | failed: {sl['error']} |")
        else:
            for label, key in (("Stage when checked", "stage"), ("Hardware", "hardware")):
                if sl.get(key):
                    L.append(f"| {label} | {sl[key]} |")
            if "sleep_seconds" in sl:
                v = sl["sleep_seconds"]
                L.append(f"| Sleeps after | {'never (no sleep time set)' if not v else f'{v / 3600:g} h without visitors ({v:,} s)'} |")
            if sl.get("checked"):
                L.append(f"| Checked | {sl['checked']} (Hugging Face runtime API) |")
        if "wake_seconds" in sl:
            L.append(f"| Wake-up time | {sl['wake_seconds']} s ({sl['wake_note']}) |")
        elif sl.get("wake_note"):
            L.append(f"| Wake-up time | {sl['wake_note']} |")
        elif sl.get("stage"):
            L.append("| Wake-up time | not measured: the Space was awake (it is timed only when found asleep) |")
        L.append("")
    lb = r.get("llm")
    if lb:
        L += ["### LLM providers", ""]
        if lb.get("skipped"):
            L += [f"Not run: {lb['skipped']}.", ""]
        else:
            L += [f"Each provider in the priority list was called directly (no fallback) with the same prompt, "
                  f"max {lb['max_tokens']} output tokens.", "",
                  "| Priority | Provider | Model | Calls OK | p50 latency | Slowest | Output tokens/s | Errors |",
                  "|---|---|---|---|---|---|---|---|"]
            for x in lb["rows"]:
                tps = "-" if x["tokens_per_s"] is None else f"{x['tokens_per_s']:,.0f}"
                p50 = "-" if x["p50_s"] is None else f"{x['p50_s']:.2f} s"
                mx = "-" if x["max_s"] is None else f"{x['max_s']:.2f} s"
                L.append(f"| {x['priority']} | {x['provider']} | `{x['model']}` | {x['ok']} of {x['calls']} | {p50} | {mx} | {tps} | "
                         f"{', '.join(x['errors']) or '-'} |")
            L.append("")
    if r.get("metrics"):
        L += ["### Model evaluation metrics", ""]
        for m in r["metrics"]:
            if m.get("missing"):
                L += [f"> [!WARNING]\n> {m['name']}: metrics file `{m['path']}` not found; run the evaluation first.", ""]
                continue
            L += [f"**{m['name']}**: `{m['path']}` ({m['split'] or 'split not stated'}, file dated {m['modified']})", "",
                  "| Metric | Value |", "|---|---|"]
            for k, v in m["values"].items():
                L.append(f"| {k} | {v:,.4g} |" if isinstance(v, float) else f"| {k} | {v:,} |")
            L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="Measure performance for the Performance Metrics PDF")
    ap.add_argument("--config", default="docs/pdf-source/performance.json")
    ap.add_argument("--base-url")
    ap.add_argument("--environment", help="label: local or live (default: from the URL)")
    ap.add_argument("--only", nargs="*", choices=["ping", "load", "sleep", "llm", "metrics"])
    ap.add_argument("--allow-live-load", action="store_true", help="allow the (capped) load test on a non-local URL")
    ap.add_argument("--pid", type=int, help="app process ID for CPU and memory sampling (needs psutil)")
    ap.add_argument("--timeout", type=float, default=30)
    a = ap.parse_args()
    cfg_path = Path(a.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base_url = (a.base_url or cfg.get("base_url", "http://127.0.0.1:7860")).rstrip("/")
    live = not is_local(base_url)
    env = a.environment or ("live" if live else "local")
    want = set(a.only or ["ping", "load", "sleep", "llm", "metrics"])
    headers = resolve(cfg.get("headers"))
    root = Path.cwd()
    r = {"environment": env, "base_url": base_url, "measured": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
         "client": {"os": f"{platform.system()} {platform.release()}", "cpus": os.cpu_count(), "python": platform.python_version()}}
    if "sleep" in want and cfg.get("sleep") and live:
        r["sleep"] = run_sleep(cfg["sleep"], base_url, headers, a.timeout)      # first, so a sleeping Space is timed waking
    if "ping" in want and cfg.get("ping"):
        r["ping"] = run_ping(cfg["ping"], base_url, headers, a.timeout)
    if "load" in want and cfg.get("load"):
        pid = a.pid
        pid_file = (cfg.get("process") or {}).get("pid_file")
        if pid is None and pid_file and (root / pid_file).is_file():
            pid = int((root / pid_file).read_text().strip())
        sampler = None
        if pid and not live:
            try:
                sampler = Sampler(pid)
                sampler.start()
            except ImportError:
                print("psutil not installed: CPU and memory not sampled")
        r["load"] = run_load(cfg["load"], base_url, headers, a.timeout, live, a.allow_live_load)
        if sampler:
            sampler.stop_flag.set()
            sampler.join(2)
            if sampler.rss:
                r["resources"] = {"Peak memory (RSS, app and children)": f"{max(sampler.rss):,.0f} MB",
                                  "Average CPU": f"{statistics.fmean(sampler.cpu):.0f}% of one core",
                                  "Peak CPU": f"{max(sampler.cpu):.0f}% of one core"}
    if "llm" in want and cfg.get("llm_bench"):
        r["llm"] = run_llm_bench(cfg["llm_bench"], root)
    if "metrics" in want and cfg.get("metrics_files"):
        r["metrics"] = run_metrics(cfg["metrics_files"], root)
    md = cfg_path.parent / f"performance_{env}.md"
    js = cfg_path.parent / f"performance_{env}.json"
    md.write_text(scrub(to_markdown(r)), encoding="utf-8")
    js.write_text(scrub(json.dumps(r, indent=2, default=str)), encoding="utf-8")
    print(f"Wrote {md} and {js}")


if __name__ == "__main__":
    main()
