"""GlaucoFuse web app (Gradio). Runs locally on CPU and on a Hugging Face ZeroGPU Space.

Weights: GLAUCOFUSE_WEIGHTS=<dir> (local), else downloaded from the HF model repo in WEIGHTS_REPO with HF_TOKEN.
"""
from __future__ import annotations

try:
    import spaces  # must be imported before torch on ZeroGPU
except ImportError:  # running outside Hugging Face
    class spaces:  # noqa: N801
        @staticmethod
        def GPU(*args, **kwargs):
            return (lambda f: f) if not (args and callable(args[0])) else args[0]

import json
import os
import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch

from app.guard import MAX_IMAGE_MB, MAX_OCT_MB, RateLimiter, check_size, client_ip
from app.guard import parse_number as _num
from glaucofuse import models as M
from glaucofuse.bundle import BUNDLE_NAME, RETFOUND_NAME
from glaucofuse.pipeline import GlaucoFuse

HERE = Path(__file__).resolve().parent
VERSION = "1.0.3"
WEIGHTS_REPO = os.getenv("WEIGHTS_REPO", "abhishek-1-gglacc/glaucofuse-weights")
USE_GPU = os.getenv("USE_GPU", "0") == "1"
torch.set_num_threads(int(os.getenv("TORCH_THREADS", str(min(4, os.cpu_count() or 2)))))


def _weights_dir() -> Path:
    local = os.getenv("GLAUCOFUSE_WEIGHTS")
    if local:
        return Path(local)
    from huggingface_hub import hf_hub_download
    tok = os.getenv("HF_TOKEN") or None
    for f in (BUNDLE_NAME, RETFOUND_NAME):
        p = hf_hub_download(WEIGHTS_REPO, f, token=tok)
    return Path(p).parent


t0 = time.perf_counter()
WDIR = _weights_dir()
GF_CPU = GlaucoFuse(WDIR / BUNDLE_NAME, WDIR / RETFOUND_NAME, device="cpu")
GF_GPU = GF_CPU.to("cuda") if USE_GPU else None
LOAD_S = time.perf_counter() - t0
print(f"GlaucoFuse loaded in {LOAD_S:.1f}s from {WDIR} (gpu copy: {GF_GPU is not None})", flush=True)
LIMIT = RateLimiter()


@spaces.GPU(duration=60)
def _predict_gpu(**kw):
    return GF_GPU.predict(**kw)


def _run(**kw):
    if GF_GPU is not None:
        try:
            return _predict_gpu(**kw), "GPU (ZeroGPU)"
        except ValueError:
            raise
        except Exception as e:  # noqa: BLE001  GPU quota used up or queue busy: CPU fallback
            print(f"GPU path failed ({type(e).__name__}: {str(e)[:120]}); using CPU", flush=True)
    return GF_CPU.predict(**kw), "CPU"




def _rnfl_figure(tmap, disc):
    from matplotlib.figure import Figure   # no pyplot: its global state is shared between worker threads
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(3.8, 3.4), dpi=110); FigureCanvasAgg(fig); ax = fig.add_subplot(1, 1, 1)
    im = ax.imshow(tmap, cmap="turbo", vmin=0, vmax=180)
    ax.contour(disc, levels=[0.5], colors="white", linewidths=1)
    ax.set_title("RNFL thickness (um)", fontsize=9); ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); fig.tight_layout()
    fig.canvas.draw(); arr = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    return arr


def _fmt(v, nd=3):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def _report(r, where) -> str:
    risk = r.probability
    band = "high" if risk >= 0.8 else "elevated" if risk >= r.threshold else "low" if risk < 0.2 else "borderline"
    L = [f"### {r.label}  ·  probability {risk:.3f}  ({band})",
         f"Branches used: **{' + '.join(r.branches_used)}**  ·  decision threshold {r.threshold:.2f}  ·  ran on {where} in {r.timings_ms['total']/1000:.1f} s", ""]
    if r.branch_probs:
        L += ["| Branch | Own probability | Gate weight |", "|---|---|---|"]
        for n in r.branches_used:
            L.append(f"| {n} | {_fmt(r.branch_probs.get(n))} | {_fmt(r.gates.get(n))} |")
        L.append("")
    b = r.fundus_biomarkers
    if b:
        L += ["**Optic nerve head (fundus segmenter)**", "",
              f"vertical CDR **{_fmt(b['vcdr'])}** · horizontal CDR {_fmt(b['hcdr'])} · area CDR {_fmt(b['acdr'])} · "
              f"min rim-to-disc ratio {_fmt(b['rdr'])} · rim I/S/N/T {_fmt(b['rim_I'],2)}/{_fmt(b['rim_S'],2)}/{_fmt(b['rim_N'],2)}/{_fmt(b['rim_T'],2)} · "
              f"ISNT rule {'obeyed' if b['isnt_obeyed'] == 1 else 'violated' if b['isnt_obeyed'] == 0 else 'n/a'} · eye {b['laterality'] or 'unknown'} ({b['laterality_source']})", ""]
    o = r.oct_biomarkers
    if o:
        L += ["**Peripapillary RNFL (Vol2Map, 3.46 mm circle)**", "",
              f"global **{_fmt(o['rnfl_global'],1)} um** · S {_fmt(o['rnfl_S'],1)} · I {_fmt(o['rnfl_I'],1)} · N {_fmt(o['rnfl_N'],1)} · "
              f"T {_fmt(o['rnfl_T'],1)} · min S/I sector {_fmt(o['rnfl_SI_min'],1)} · S-I asymmetry {_fmt(o['SI_asym'],1)} · eye {o['eye']} ({o['eye_source']})", ""]
    if r.clinical_imputed is not None:
        L += [f"Clinical values imputed from training medians: {', '.join(r.clinical_imputed) or 'none'}", ""]
    for w in r.warnings:
        L.append(f"> ⚠️ {w}")
    L += ["", "*Research prototype. Not a medical device and not for diagnosis; results need review by an eye-care professional.*"]
    return "\n".join(L)


def analyse(fundus, image_type, oct_file, eye, age, sex, sphere, cylinder, axis, lens, iop, cct, axl, request: gr.Request = None):
    try:
        LIMIT.check(client_ip(request))
        check_size(fundus, MAX_IMAGE_MB, "fundus image")
        oct_path = getattr(oct_file, "name", oct_file) if oct_file is not None else None
        check_size(oct_path, MAX_OCT_MB, "OCT volume")
        if oct_path and not str(oct_path).lower().endswith(".npy"):
            raise ValueError("The OCT volume must be a .npy file (B-scans x depth x A-scans).")
        clinical = {"age": _num(age, "Age"), "gender": {"Male": 0.0, "Female": 1.0}.get(sex),
                    "dioptre_1": _num(sphere, "Refraction sphere"), "dioptre_2": _num(cylinder, "Cylinder"),
                    "astigmatism": _num(axis, "Axis"), "phakic_pseudophakic": {"Phakic": 0.0, "Pseudophakic": 1.0}.get(lens),
                    "iop": _num(iop, "IOP"), "pachymetry": _num(cct, "Central corneal thickness"),
                    "axial_length": _num(axl, "Axial length")}
        r, where = _run(fundus=fundus, oct_volume=oct_path, clinical=clinical, eye=None if eye == "Auto" else eye,
                        disc_crop=image_type == "Optic-disc crop")
    except ValueError as e:
        raise gr.Error(str(e))
    label = {"Glaucoma": r.probability, "No glaucoma": 1 - r.probability}
    fig = _rnfl_figure(r.rnfl_map, r.rnfl_disc) if r.rnfl_map is not None else None
    raw = {"probability": r.probability, "label": r.label, "threshold": r.threshold, "branches_used": r.branches_used,
           "gates": r.gates, "branch_probabilities": r.branch_probs, "device": where, "timings_ms": r.timings_ms,
           "fundus_biomarkers": {k: v for k, v in (r.fundus_biomarkers or {}).items()},
           "oct_biomarkers": {k: v for k, v in (r.oct_biomarkers or {}).items() if k != "sectors"} or None,
           "clinical_imputed": r.clinical_imputed, "warnings": r.warnings, "model_version": "grand fusion v2.3", "app_version": VERSION}
    raw = json.loads(json.dumps(raw, default=lambda x: None if isinstance(x, float) and not np.isfinite(x) else str(x)))
    return label, _report(r, where), r.overlay, fig, raw


def status():
    return {"status": "ok", "app_version": VERSION, "model": "grand fusion v2.3", "branches": M.MOD_NAMES,
            "gpu": GF_GPU is not None, "load_seconds": round(LOAD_S, 1)}


S = HERE / "samples"
EX_CLIN = json.loads((S / "samples.json").read_text(encoding="utf-8")) if (S / "samples.json").exists() else []
EXAMPLES = [[str(S / e["fundus"]) if e.get("fundus") else None, "Full fundus photo",
             str(S / e["oct"]) if e.get("oct") else None, e.get("eye", "Auto"),
             *[f"{v:g}" if isinstance(v, (int, float)) else ("Unknown" if v is None and i in (1, 5) else v)
               for i, v in enumerate(e.get("clinical", [None] * 9))]] for e in EX_CLIN]

INTRO = """# GlaucoFuse — anatomy-grounded gated fusion for glaucoma detection
Upload **any subset** of a colour fundus photo, an OCT optic-nerve-head volume and clinical values. One gated network
combines whatever is present (missing inputs use learned placeholders) and reports the probability of glaucoma together
with the measurements behind it: cup-to-disc ratios and neuroretinal rim from a disc/cup segmenter, and RNFL thickness
from the OCT volume. Model: *grand fusion v2.3* (K. Abhishek, Dr. S. Sudha, CEG, Anna University).

**For academic and research use only; not a medical device.** This website gives access only to the inference front end.
The authors do not have permission to share data, so the training datasets are not provided."""

with gr.Blocks(title="GlaucoFuse — glaucoma detection") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=1):
            fundus = gr.Image(label="Colour fundus photo (optional)", type="filepath", image_mode=None, height=300)
            image_type = gr.Radio(["Full fundus photo", "Optic-disc crop"], value="Full fundus photo", label="Image type")
            oct_file = gr.File(label="OCT volume, .npy (optional; Cirrus ONH cube, 64 x 128 x 64)", file_types=[".npy"])
            eye = gr.Radio(["Auto", "OD", "OS"], value="Auto", label="Eye (OD = right, OS = left)")
            with gr.Accordion("Clinical values (optional; leave a field empty if unknown)", open=False):
                with gr.Row():
                    age = gr.Textbox(label="Age (years)", placeholder="e.g. 62 (empty = unknown)")
                    sex = gr.Radio(["Unknown", "Male", "Female"], value="Unknown", label="Sex")
                with gr.Row():
                    sphere = gr.Textbox(label="Refraction sphere (D)", placeholder="e.g. -1.25")
                    cylinder = gr.Textbox(label="Cylinder (D)", placeholder="e.g. -0.5")
                    axis = gr.Textbox(label="Axis (deg)", placeholder="0 to 180")
                with gr.Row():
                    lens = gr.Radio(["Unknown", "Phakic", "Pseudophakic"], value="Unknown", label="Lens status")
                    iop = gr.Textbox(label="IOP (mmHg)", placeholder="e.g. 17")
                with gr.Row():
                    cct = gr.Textbox(label="Central corneal thickness (um)", placeholder="e.g. 540")
                    axl = gr.Textbox(label="Axial length (mm)", placeholder="e.g. 23.5")
            btn = gr.Button("Analyse", variant="primary")
        with gr.Column(scale=1):
            verdict = gr.Label(label="Glaucoma probability", num_top_classes=2)
            report = gr.Markdown()
            with gr.Row():
                overlay = gr.Image(label="Disc (green) and cup (blue)", height=260)
                rnfl = gr.Image(label="RNFL thickness map", height=260)
            raw = gr.JSON(label="Full result (JSON)")
    inputs = [fundus, image_type, oct_file, eye, age, sex, sphere, cylinder, axis, lens, iop, cct, axl]
    outputs = [verdict, report, overlay, rnfl, raw]
    btn.click(analyse, inputs, outputs, api_name="predict")
    if EXAMPLES:
        gr.Examples(EXAMPLES, inputs, label="Examples (from the public training cohorts, so their scores are optimistic)")
    with gr.Accordion("About the model, data and limits", open=False):
        gr.Markdown((HERE / "app" / "ABOUT.md").read_text(encoding="utf-8") if (HERE / "app" / "ABOUT.md").exists() else "")
    st = gr.JSON(visible=False)
    demo.load(status, None, st, api_name="status")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2, max_size=32).launch(max_file_size="64mb")   # host/port from GRADIO_SERVER_NAME / GRADIO_SERVER_PORT
