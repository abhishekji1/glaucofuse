"""Build the single-file GlaucoFuse bundle from the research outputs (run once, locally).

  python scripts/build_bundle.py --research "../Journal Version_v2" --retfound .weights/retfound/RETFound_mae_natureOCT.pth --out .weights/dist

Writes glaucofuse_v2.3.pt (every trained component, weights_only-loadable) and
retfound_oct_encoder_fp16.pt (RETFound-OCT ViT-L encoder tensors only, fp16), plus MANIFEST.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from glaucofuse import models as M  # noqa: E402
from glaucofuse.bundle import BUNDLE_NAME, RETFOUND_NAME  # noqa: E402

warnings.filterwarnings("ignore")


def sha256(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def t(a):
    return torch.as_tensor(np.asarray(a, dtype=np.float64))


def pipe_scaler(p):
    imp, sc = p.named_steps["simpleimputer"], p.named_steps["standardscaler"]
    return {"median": t(imp.statistics_), "mean": t(sc.mean_), "scale": t(sc.scale_)}


def strip_retfound(path):
    """Same filtering as oct-cache-builder-v1 CELL 3, then fp16."""
    vit = M.build_retfound_oct()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck.get("state_dict", ck))
    skip = ("decoder", "mask_token", "head.", "norm_pix", "fc_norm")
    own = vit.state_dict(); loaded = set()
    for rk, v in sd.items():
        if any(rk.startswith(s) for s in skip):
            continue
        k = rk.removeprefix("encoder.")
        if k in own and own[k].shape == v.shape:
            own[k] = v; loaded.add(k)
    missing = sorted(set(own) - loaded)
    assert not missing, f"{len(missing)} encoder tensors missing, e.g. {missing[:5]}"
    vit.load_state_dict(own, strict=True)
    return {k: v.detach().half().contiguous() for k, v in vit.state_dict().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", required=True, help="Journal Version_v2 folder")
    ap.add_argument("--retfound", help="RETFound_mae_natureOCT.pth (full MAE checkpoint)")
    ap.add_argument("--out", default=".weights/dist")
    a = ap.parse_args()
    R = Path(a.research); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    FE = R / "fundus_comparison_v4/fundus_comparion_v4_merge_v1/fundus_comparison/final_encoders"
    V23 = R / "grand_fusion-2.3_results/fusion_ckpts_v23"
    BMD = R / "fundus_biomarker_v3_results/fundus_biomarkers"
    ORD = R / "oct rnflt biomarker_results/oct_rnflt"
    src = {"f1": FE / "final_F1_G4_FLAIR_SwinT.pth", "f2": FE / "final_F2_OptD_InceptionV3_CAM_CBAM.pth",
           "seg1": BMD / "stage1_disc.pth", "seg2": BMD / "stage2_disc_cup.pth",
           "vol2map0": ORD / "vol2map_seed0.pth", "vol2map1": ORD / "vol2map_seed1.pth",
           "oct_gru": V23 / "oct_full.pt", "clin_net": V23 / "clin_full.pt", "clin": V23 / "clin_full.joblib",
           "bm_scalers": V23 / "bm_scalers_full.joblib", "fusion": V23 / "gated_grand_fulldata.pt",
           "manifest_v23": V23 / "inference_manifest_v23.json", "encoders_json": FE / "final_encoders.json"}
    for k, p in src.items():
        assert p.exists(), f"missing {k}: {p}"
    ld = lambda p: torch.load(p, map_location="cpu", weights_only=True)  # noqa: E731

    clin = joblib.load(src["clin"]); bms = joblib.load(src["bm_scalers"])
    man23 = json.loads(src["manifest_v23"].read_text(encoding="utf-8"))
    enc = json.loads(src["encoders_json"].read_text(encoding="utf-8"))
    assert man23["clinical_schema"]["columns"] == ["age", "gender", "dioptre_1", "dioptre_2", "astigmatism",
                                                   "phakic_pseudophakic", "iop", "pachymetry", "axial_length", "eye_side"]
    assert man23["fbm_cols"] == M.FBM_COLS and man23["obm_cols"] == M.OBM_COLS
    bundle = {
        "meta": {
            "format": "glaucofuse-bundle/1", "version": "2.3", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "title": "Complementary, redundant or counterproductive? Anatomy-grounded biomarkers and deep encoders for glaucoma detection across unpaired cohorts",
            "branches": dict(zip(M.MOD_NAMES, M.DIMS)), "fbm_cols": M.FBM_COLS, "obm_cols": M.OBM_COLS,
            "clinical_columns": man23["clinical_schema"]["columns"],
            "clinical_coding": {"gender": "0 = male, 1 = female (PAPILA)", "phakic_pseudophakic": "0 = phakic, 1 = pseudophakic",
                                "eye_side": "1 = OD (right), 0 = OS (left)", "iop": "mmHg (pneumatic, else Perkins)",
                                "pachymetry": "um", "axial_length": "mm", "astigmatism": "axis, degrees",
                                "dioptre_1": "sphere (D)", "dioptre_2": "cylinder (D)"},
            "encoders": {r: {k: enc[r][k] for k in ("model", "input_px", "cache_px", "feature_dim", "best_epoch", "inner_auc")}
                         for r in ("F1", "F2")},
            "threshold": 0.5,
            "sources": {k: {"file": p.name, "sha256": sha256(p)} for k, p in src.items()},
            "kaggle_notebooks": ["kabhishekk1/fundus-comparion-v4-merge", "kabhishekk1/fundus-biomarker-v3",
                                 "kabhishekk1/oct-rnflt-biomarker", "kabhishekk1/oct-cache-builder-v1",
                                 "kabhishekk1/fusion-v3-2-2", "kabhishekk1/grand-fusion-2-3"],
        },
        "f1": ld(src["f1"]), "f2": ld(src["f2"]), "seg1": ld(src["seg1"]), "seg2": ld(src["seg2"]),
        "vol2map": [ld(src["vol2map0"]), ld(src["vol2map1"])], "oct_gru": ld(src["oct_gru"]),
        "clin_net": ld(src["clin_net"]), "fusion": ld(src["fusion"]),
        "clin": {"imp_median": t(clin["imp"].statistics_), "sc_mean": t(clin["sc"].mean_), "sc_scale": t(clin["sc"].scale_),
                 "lgbm_model": clin["gbm"].booster_.model_to_string(), "n_trees": int(clin["n_trees"]),
                 "raw_dim": int(clin["raw_dim"])},
        "fbm_scaler": pipe_scaler(bms["FBM"]), "obm_scaler": pipe_scaler(bms["OBM"]),
    }
    # parity check: LightGBM text model vs the pickled classifier
    import lightgbm as lgb
    rng = np.random.default_rng(0); Xt = rng.normal(size=(64, int(clin["raw_dim"])))
    a1 = clin["gbm"].predict(Xt, pred_leaf=True); a2 = lgb.Booster(model_str=bundle["clin"]["lgbm_model"]).predict(Xt, pred_leaf=True)
    assert (np.asarray(a1) == np.asarray(a2)).all(), "LightGBM leaf mismatch"
    bp = out / BUNDLE_NAME; torch.save(bundle, bp)
    torch.load(bp, map_location="cpu", weights_only=True)  # must load safely
    files = {BUNDLE_NAME: {"bytes": bp.stat().st_size, "sha256": sha256(bp)}}
    if a.retfound:
        rp = out / RETFOUND_NAME; torch.save(strip_retfound(a.retfound), rp)
        files[RETFOUND_NAME] = {"bytes": rp.stat().st_size, "sha256": sha256(rp), "source_sha256": sha256(a.retfound),
                                "licence": "CC BY-NC 4.0 (RETFound, Zhou et al., Nature 2023)"}
    (out / "MANIFEST.json").write_text(json.dumps({"files": files, "meta": bundle["meta"]}, indent=2), encoding="utf-8")
    for k, v in files.items():
        print(f"{k:34s} {v['bytes']/1e6:8.1f} MB  sha256 {v['sha256'][:16]}")


if __name__ == "__main__":
    main()
