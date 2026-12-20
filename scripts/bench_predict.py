"""Time the /predict endpoint: sequential latency per input type and a small concurrent burst (fundus only).

  python scripts/bench_predict.py --base-url http://127.0.0.1:7861/ --environment local
Writes docs/pdf-source/predict_<env>.json and predict_<env>.md (included by PERFORMANCE.md).
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gradio_client import Client, handle_file

ROOT = Path(__file__).resolve().parent.parent
S = ROOT / "samples"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True); ap.add_argument("--environment", default="local")
    ap.add_argument("--burst", type=int, default=4); ap.add_argument("--oct-runs", type=int, default=2)
    a = ap.parse_args()
    ex = json.loads((S / "samples.json").read_text(encoding="utf-8")); fg, _, og, _ = ex
    none9 = [None] * 9

    def call(kind, cl=None):
        cl = cl or Client(a.base_url, verbose=False)
        f = handle_file(str(S / fg["fundus"])) if kind == "fundus" else None
        o = handle_file(str(S / og["oct"])) if kind == "oct" else None
        clin = fg["clinical"] if kind == "clinical" else none9
        t = time.perf_counter(); out = cl.predict(f, "Full fundus photo", o, "Auto", *clin, api_name="/predict")
        return time.perf_counter() - t, out[4]["timings_ms"]["total"] / 1000

    cl = Client(a.base_url, verbose=False); cl.predict(api_name="/status")
    rows = {}
    for kind, n in (("clinical", 5), ("fundus", 5), ("oct", a.oct_runs)):
        r = [call(kind, cl) for _ in range(n)]
        rows[kind] = dict(n=n, wall_median_s=round(st.median(x[0] for x in r), 2), wall_max_s=round(max(x[0] for x in r), 2),
                          model_median_s=round(st.median(x[1] for x in r), 2))
        print(kind, rows[kind], flush=True)
    t = time.perf_counter()
    with ThreadPoolExecutor(a.burst) as ex_:
        br = list(ex_.map(lambda _: call("fundus"), range(a.burst)))
    burst = dict(users=a.burst, total_s=round(time.perf_counter() - t, 2), slowest_s=round(max(x[0] for x in br), 2),
                 fastest_s=round(min(x[0] for x in br), 2), errors=0)
    print("burst", burst)
    res = dict(base_url=a.base_url, when=time.strftime("%Y-%m-%d %H:%M"), sequential=rows, burst=burst)
    out = ROOT / "docs/pdf-source"
    (out / f"predict_{a.environment}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    L = [f"Prediction latency, {a.environment} ({a.base_url}, {res['when']}). Wall time includes upload and queueing; "
         "model time is the pipeline's own timer.", "", "| Input | Runs | Wall median (s) | Wall max (s) | Model median (s) |", "|---|---|---|---|---|"]
    for k, v in rows.items():
        L.append(f"| {k} | {v['n']} | {v['wall_median_s']} | {v['wall_max_s']} | {v['model_median_s']} |")
    L += ["", f"Concurrent burst: {burst['users']} fundus requests at once finished in {burst['total_s']} s "
          f"(fastest {burst['fastest_s']} s, slowest {burst['slowest_s']} s; queue concurrency 2), errors {burst['errors']}.", ""]
    (out / f"predict_{a.environment}.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
