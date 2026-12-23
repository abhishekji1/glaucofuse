"""Capture real sample tests from the running app over the Gradio API (file inputs included).

  python scripts/capture_gradio_samples.py --base-url http://127.0.0.1:7861/ --environment local
  python scripts/capture_gradio_samples.py --base-url https://abhishek-1-gglacc-glaucofuse.hf.space/ --environment live

Writes docs/pdf-source/samples_<env>.md and samples_<env>.json. Outputs are never edited by hand.
"""
from __future__ import annotations

import argparse
import os
import json
import time
from pathlib import Path

from gradio_client import Client, handle_file

ROOT = Path(__file__).resolve().parent.parent
S = ROOT / "samples"
PAPILA_RAW = Path(os.environ.get("PAPILA_RAW") or ROOT.parent / "Phase-2/Dataset/PAPILA/PAPILA/FundusImages/RET002OD.jpg")  # not in the repo


def cases():
    ex = json.loads((S / "samples.json").read_text(encoding="utf-8"))
    fg, fn, og, on = ex
    none9 = [None] * 9
    c = [
        ("T1", "Fundus photo only", "PAPILA glaucoma eye (SMDG format)", dict(fundus=S / fg["fundus"], eye=fg["eye"]), "Glaucoma suspected"),
        ("T2", "Fundus photo only", "PAPILA normal eye (SMDG format)", dict(fundus=S / fn["fundus"], eye=fn["eye"]), "No glaucoma detected"),
        ("T3", "Fundus + clinical", "Glaucoma eye with its PAPILA clinical record", dict(fundus=S / fg["fundus"], eye=fg["eye"], clin=fg["clinical"]), "Glaucoma suspected"),
        ("T4", "Clinical values only", "Normal eye's clinical record, no images", dict(clin=fn["clinical"]), "No glaucoma detected"),
        ("T5", "OCT volume", "Maetschke POAG volume (64 x 128 x 64)", dict(oct=S / og["oct"], eye=og["eye"]), "Glaucoma suspected"),
        ("T6", "OCT volume", "Maetschke normal volume", dict(oct=S / on["oct"], eye=on["eye"]), "No glaucoma detected"),
        ("T7", "Edge case: fundus + OCT", "Both modalities together (untested combination, warning expected)", dict(fundus=S / fg["fundus"], oct=S / og["oct"]), "untested"),
        ("T8", "Edge case: disc-crop option", "Normal photo scored with the 'Optic-disc crop' canvas", dict(fundus=S / fn["fundus"], itype="Optic-disc crop"), None),
        ("T9", "Error case: empty request", "No inputs at all", dict(), "Provide at least one input"),
        ("T10", "Error case: wrong OCT file", "A Python file uploaded as the OCT volume", dict(oct=ROOT / "scripts/http_smoke.py"), "npy"),
        ("T11", "Error case: implausible clinical value", "Clinical record with IOP typed as 0", dict(clin=["62", "Male", None, None, None, None, "0", None, None]), "plausible range"),
        ("T12", "Clinical values, partly filled", "Only age and IOP typed; the rest left empty", dict(clin=["62", None, None, None, None, None, "17", None, None]), None),
    ]
    if PAPILA_RAW.exists():
        c.insert(7, ("T7b", "Edge case: raw camera photo", "Full-resolution PAPILA photo RET002OD.jpg (2576 x 1934), auto-cropped", dict(fundus=PAPILA_RAW, eye="OD"), None))
    else:
        print("SKIPPED T7b: raw PAPILA photo not found; set PAPILA_RAW to its path")
    return c, none9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True); ap.add_argument("--environment", default="local")
    ap.add_argument("--token-env", default=None, help="env var holding an HF token for a private Space")
    a = ap.parse_args()
    kw = {"hf_token": os.environ[a.token_env]} if a.token_env else {}
    cl = Client(a.base_url, verbose=False, **kw)
    status = cl.predict(api_name="/status")
    cs, none9 = cases(); res = []
    for cid, feat, desc, inp, expect in cs:
        t = time.perf_counter()
        args = [handle_file(str(inp["fundus"])) if inp.get("fundus") else None, inp.get("itype", "Full fundus photo"),
                handle_file(str(inp["oct"])) if inp.get("oct") else None, inp.get("eye", "Auto"), *(inp.get("clin") or none9)]
        try:
            out = cl.predict(*args, api_name="/predict"); raw = out[4]; ok = True; err = None
        except Exception as e:  # noqa: BLE001
            raw, ok, err = None, False, f"{type(e).__name__}: {e}"
        secs = time.perf_counter() - t
        text = json.dumps(raw) if raw else (err or "")
        error_case = feat.startswith("Error case")   # an error case passes only when it fails with the expected message
        passed = (expect is None or expect in text) and (ok != error_case)
        res.append({"id": cid, "feature": feat, "description": desc,
                    "input": {k: (Path(v).name if k in ("fundus", "oct") else v) for k, v in inp.items()},
                    "seconds": round(secs, 2), "ok": ok, "passed": bool(passed), "expect": expect,
                    "output": raw, "error": err})
        print(f"{cid:4s} {'PASS' if passed else 'FAIL'} {secs:6.1f}s {feat}: {(raw or {}).get('label', err)[:80] if raw else err[:90]}")
    out = ROOT / "docs/pdf-source"; when = time.strftime("%Y-%m-%d %H:%M")
    (out / f"samples_{a.environment}.json").write_text(json.dumps({"base_url": a.base_url, "when": when, "status": status, "results": res}, indent=2), encoding="utf-8")
    L = [f"Captured {when} from `{a.base_url}` ({a.environment}); app status: {json.dumps(status)}.", "",
         "| Test | Feature | Input | Result | Probability | Branches | Time (s) | Pass |", "|---|---|---|---|---|---|---|---|"]
    for r in res:
        o = r["output"] or {}
        inp = ", ".join(f"{k}={v}" for k, v in r["input"].items() if k != "clin") + (" + clinical record" if "clin" in r["input"] else "")
        L.append(f"| {r['id']} | {r['feature']} | {inp or '(nothing)'} | {o.get('label') or (r['error'] or '')[:90]} | "
                 f"{'' if not o else format(o['probability'], '.3f')} | {'+'.join(o.get('branches_used', []))} | {r['seconds']} | {'yes' if r['passed'] else 'NO'} |")
    L += ["", "Biomarkers and warnings returned by each successful test:", ""]
    for r in res:
        o = r["output"]
        if not o:
            continue
        fb, ob = o.get("fundus_biomarkers") or {}, o.get("oct_biomarkers") or {}
        bits = []
        if fb:
            bits.append(f"vCDR {fb.get('vcdr'):.3f}, area CDR {fb.get('acdr'):.3f}, RDR {fb.get('rdr'):.3f}, eye {fb.get('laterality')} ({fb.get('laterality_source')})")
        if ob:
            bits.append(f"RNFL global {ob.get('rnfl_global'):.1f} um, S {ob.get('rnfl_S'):.1f}, I {ob.get('rnfl_I'):.1f}")
        if o.get("gates"):
            bits.append("gates " + ", ".join(f"{k} {v:.2f}" for k, v in o["gates"].items()))
        if o.get("warnings"):
            bits.append("warnings: " + " | ".join(o["warnings"]))
        L.append(f"- **{r['id']}** " + "; ".join(bits) + f" (device {o.get('device')}, model time {o['timings_ms']['total']/1000:.1f} s)")
    (out / f"samples_{a.environment}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"passed {sum(r['passed'] for r in res)}/{len(res)}")


if __name__ == "__main__":
    main()
