"""Check that the consolidated pipeline reproduces the research notebooks' cached outputs.

  python scripts/validate_parity.py --research "../Journal Version_v2" --smdg "../Phase-2/Dataset/SMDG-19" \
      --oct "../Phase-2/Dataset/glaucoma_detection_oct" --weights .weights/dist --n 24

Reference outputs (all produced on Kaggle by the original notebooks):
  fusion_cache_v22/holdout_fundus_feats.npz   F1/F2 features + probabilities per hold-out image
  fundus_biomarkers/fundus_biomarkers.csv     disc/cup biomarkers per image (segmenter v3)
  oct_cache/oct_vit_cache.npy                 RETFound-OCT CLS features per volume (64 x 1024)
  oct_rnflt/biomarkers_maet_pred.csv          Vol2Map RNFL biomarkers per Maetschke volume
Writes docs/pdf-source/parity.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from glaucofuse import models as M  # noqa: E402
from glaucofuse.pipeline import load_default, standardise_fundus, read_image, fundus_biomarkers, rnfl_biomarkers, ROI_OUT  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", required=True); ap.add_argument("--smdg", required=True)
    ap.add_argument("--oct", required=True); ap.add_argument("--weights", default=".weights/dist")
    ap.add_argument("--n", type=int, default=24); ap.add_argument("--out", default="docs/pdf-source/parity.json")
    a = ap.parse_args()
    R = Path(a.research); torch.set_num_threads(max(1, torch.get_num_threads()))
    gf = load_default(a.weights, device="cpu"); rep = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "n": a.n}
    rng = np.random.default_rng(7)

    # ---------------- fundus encoders + biomarkers
    z = np.load(R / "grand_fusion-2.3_results/fusion_cache_v22/holdout_fundus_feats.npz", allow_pickle=True)
    names = z["names"]; idx = rng.choice(len(names), a.n, replace=False)
    bm = pd.read_csv(R / "fundus_biomarker_v3_results/fundus_biomarkers/fundus_biomarkers.csv").drop_duplicates("name").set_index("name")
    imgdir = Path(a.smdg) / "full-fundus" / "full-fundus"
    rows = []
    for i in idx:
        nm = names[i]; p = imgdir / f"{nm}.png"
        if not p.exists():
            continue
        im = read_image(p)
        for mode in ("raw", "autocrop"):
            img = standardise_fundus(im, autocrop=(mode == "autocrop"))
            d = gf._fundus_deep(img)
            r = {"name": nm, "mode": mode,
                 "p1_ref": float(z["p1"][i]), "p1": d["F1"][1], "p2_ref": float(z["p2"][i]), "p2": d["F2"][1],
                 "f1_cos": float(np.dot(d["F1"][0], z["f1"][i]) / (np.linalg.norm(d["F1"][0]) * np.linalg.norm(z["f1"][i]) + 1e-12)),
                 "f2_cos": float(np.dot(d["F2"][0], z["f2"][i]) / (np.linalg.norm(d["F2"][0]) * np.linalg.norm(z["f2"][i]) + 1e-12))}
            if mode == "raw" and nm in bm.index:
                rd, rc, box, *_ = gf._segment(img)
                lat = bm.at[nm, "laterality"] if isinstance(bm.at[nm, "laterality"], str) else None
                o = fundus_biomarkers(rd, rc, lat, box[2] / ROI_OUT)
                for c in ("vcdr", "acdr", "rdr", "rim_I", "rim_S"):
                    r[f"{c}_ref"], r[c] = float(bm.at[nm, c]), float(o[c])
            rows.append(r)
    df = pd.DataFrame(rows)
    for mode in ("raw", "autocrop"):
        s = df[df["mode"] == mode]
        rep[f"fundus_{mode}"] = {"images": int(len(s)),
                                 "F1_prob_max_abs_diff": float((s.p1 - s.p1_ref).abs().max()),
                                 "F2_prob_max_abs_diff": float((s.p2 - s.p2_ref).abs().max()),
                                 "F1_feature_min_cosine": float(s.f1_cos.min()), "F2_feature_min_cosine": float(s.f2_cos.min())}
    s = df[(df["mode"] == "raw") & df.get("vcdr_ref", pd.Series(dtype=float)).notna()]
    rep["fundus_biomarkers"] = {c: {"median_abs_diff": float((s[c] - s[f"{c}_ref"]).abs().median()),
                                    "max_abs_diff": float((s[c] - s[f"{c}_ref"]).abs().max())} for c in ("vcdr", "acdr", "rdr", "rim_I", "rim_S")}
    rep["fundus_biomarkers"]["images"] = int(len(s))

    # ---------------- OCT: RETFound features + RNFL biomarkers
    files = sorted(Path(a.oct).rglob("*.npy"))
    cache = np.load(R / "oct cache builder-v1/oct_cache/oct_vit_cache.npy", mmap_mode="r")
    assert len(files) == cache.shape[0] == 1110
    obm = pd.read_csv(R / "oct rnflt biomarker_results/oct_rnflt/biomarkers_maet_pred.csv").drop_duplicates("file").set_index("file")
    oi = rng.choice(len(files), min(a.n, 8), replace=False); orows = []
    for j in oi:
        f = files[j]; vol = np.load(f)
        r = {"file": f.stem}
        if gf.retfound is not None:
            vol_s = vol[vol.shape[0] // 2 - 32: vol.shape[0] // 2 + 32] if vol.shape[0] >= 64 else vol
            T = vol.shape[0]
            # reproduce the slice features and compare with the cache
            v = vol.astype(np.float32); s0 = T // 2 - 32; v = v[s0:s0 + 64]
            mn = v.min(axis=(1, 2), keepdims=True); mx = v.max(axis=(1, 2), keepdims=True)
            q = ((v - mn) / (mx - mn + 1e-6) * 255).astype(np.uint8)
            x = torch.from_numpy(q).float().div_(255).unsqueeze(1)
            x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True).repeat(1, 3, 1, 1)
            x = (x - M.IMNET_MEAN) / M.IMNET_STD
            with torch.no_grad():
                cls = torch.cat([gf.retfound(x[k:k + 16])[:, 0, :] for k in range(0, 64, 16)]).numpy()
            ref = np.asarray(cache[j]); cos = (cls * ref).sum(1) / (np.linalg.norm(cls, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
            r["retfound_min_slice_cosine"] = float(cos.min()); r["retfound_max_abs"] = float(np.abs(cls - ref).max())
            with torch.no_grad():
                lo, _ = gf.gru(torch.from_numpy(ref[None].astype(np.float32))); lo2, _ = gf.gru(torch.from_numpy(cls[None]))
            r["gru_prob_from_cache"] = float(torch.softmax(lo, 1)[0, 1]); r["gru_prob_from_app"] = float(torch.softmax(lo2, 1)[0, 1])
            del vol_s
        tmap, dmap = gf._rnfl_map(vol)
        eye = f.stem.split("-")[-1].upper()
        o = rnfl_biomarkers(tmap, dmap, eye)
        if f.stem in obm.index:
            for c in M.OBM_COLS:
                ref = obm.at[f.stem, c] if c in obm.columns else np.nan
                if c == "rnfl_SI_min":
                    sec = obm.loc[f.stem, [f"sec{i:02d}" for i in range(12)]].values.astype(float); ref = np.nanmin(sec[[2, 3, 4, 8, 9, 10]])
                r[f"{c}_ref"], r[c] = float(ref), float(o[c])
        orows.append(r)
    od = pd.DataFrame(orows)
    rep["oct_rnfl"] = {"volumes": int(len(od)), **{c: float((od[c] - od[f"{c}_ref"]).abs().max()) for c in M.OBM_COLS if f"{c}_ref" in od}}
    if "retfound_min_slice_cosine" in od:
        rep["oct_retfound"] = {"volumes": int(len(od)), "min_slice_cosine": float(od.retfound_min_slice_cosine.min()),
                               "max_abs_diff": float(od.retfound_max_abs.max()),
                               "gru_prob_max_abs_diff": float((od.gru_prob_from_cache - od.gru_prob_from_app).abs().max())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
