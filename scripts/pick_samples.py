"""Pick demo samples (PAPILA fundus + matching clinical row, two Maetschke OCT volumes) and write samples/."""
import json, shutil, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from glaucofuse.pipeline import load_default
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent; PRJ = ROOT.parent
gf = load_default(ROOT / ".weights/dist", device="cpu")
join = json.loads((PRJ / "Journal Version_v2/grand_fusion-2.3_results/papila_join_v23.json").read_text())
smdg = pd.read_csv(PRJ / "Phase-2/Dataset/SMDG-19/metadata - standardized.csv"); smdg = smdg[smdg.names.str.startswith("PAPILA")].set_index("names")
def clin_row(cid, side):
    f = PRJ / f"Phase-2/Dataset/PAPILA/PAPILA/ClinicalData/patient_data_{'od' if side == 1 else 'os'}.xlsx"
    d = pd.read_excel(f, header=1); ids = pd.to_numeric(d.iloc[:, 0].astype(str).str.extract(r"(\d+)")[0], errors="coerce"); d = d[ids == cid].iloc[0]
    iop = d["Pneumatic"] if pd.notna(d["Pneumatic"]) else d["Perkins"]
    g = lambda k: None if pd.isna(d[k]) else float(d[k])
    return {"age": g("Age"), "gender": g("Gender"), "dioptre_1": g("dioptre_1"), "dioptre_2": g("dioptre_2"), "astigmatism": g("astigmatism"),
            "phakic_pseudophakic": g("Phakic/Pseudophakic"), "iop": None if pd.isna(iop) else float(iop), "pachymetry": g("Pachymetry"),
            "axial_length": g("Axial_Length"), "eye_side": float(side)}, int(d["Diagnosis"])
rng = np.random.default_rng(3); names = list(join["name_map"]); rng.shuffle(names); picks = {0: None, 1: None}
for nm in names:
    cid, side, _ = join["name_map"][nm]
    try: c, diag = clin_row(cid, side)
    except IndexError: continue
    lab = int(smdg.at[nm, "types"])
    if diag != lab or picks[lab] is not None: continue
    img = PRJ / f"Phase-2/Dataset/SMDG-19/full-fundus/full-fundus/{nm}.png"; eye = "OD" if side == 1 else "OS"
    r1 = gf.predict(fundus=img, eye=eye); r2 = gf.predict(fundus=img, clinical=c, eye=eye)
    ok = all((r.probability >= 0.5) == bool(lab) for r in (r1, r2)) and abs(r1.probability - 0.5) > 0.2
    print(nm, lab, round(r1.probability, 3), round(r2.probability, 3), ok)
    if ok: picks[lab] = (nm, eye, c)
    if all(picks.values()): break
oct_dir = PRJ / "Phase-2/Dataset/glaucoma_detection_oct"; octs = {}
for f in sorted(oct_dir.glob("*.npy"))[::37]:
    lab = 0 if f.stem.lower().startswith("normal") else 1
    if lab in octs: continue
    r = gf.predict(oct_volume=f, eye=f.stem.split("-")[-1].upper()); print(f.stem, lab, round(r.probability, 3))
    if (r.probability >= 0.5) == bool(lab) and abs(r.probability - 0.5) > 0.25: octs[lab] = f
    if len(octs) == 2: break
S = ROOT / "samples"; S.mkdir(exist_ok=True); out = []
order = ["age", "gender", "dioptre_1", "dioptre_2", "astigmatism", "phakic_pseudophakic", "iop", "pachymetry", "axial_length"]
for lab, tag in ((1, "glaucoma"), (0, "normal")):
    nm, eye, c = picks[lab]; shutil.copy2(PRJ / f"Phase-2/Dataset/SMDG-19/full-fundus/full-fundus/{nm}.png", S / f"fundus_{tag}_{nm}.png")
    v = [c[k] for k in order]; v[1] = {0.0: "Male", 1.0: "Female"}.get(v[1]); v[5] = {0.0: "Phakic", 1.0: "Pseudophakic"}.get(v[5])
    out.append({"fundus": f"fundus_{tag}_{nm}.png", "eye": eye, "clinical": v, "label": lab, "source": f"PAPILA via SMDG-19 ({nm})"})
for lab, tag in ((1, "glaucoma"), (0, "normal")):
    f = octs[lab]; shutil.copy2(f, S / f"oct_{tag}_{f.stem}.npy")
    out.append({"oct": f"oct_{tag}_{f.stem}.npy", "eye": f.stem.split("-")[-1].upper(), "label": lab, "source": f"Maetschke et al. 2019 ({f.stem})"})
(S / "samples.json").write_text(json.dumps(out, indent=2), encoding="utf-8"); print(json.dumps(out, indent=1))
