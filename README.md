# GlaucoFuse

**One gated network that scores glaucoma from any mix of a fundus photo, an OCT volume and clinical values, and shows the optic-nerve measurements behind its answer.**

[![Live demo](https://img.shields.io/badge/live%20demo-Hugging%20Face%20Space-yellow.svg)](https://abhishek-1-gglacc-glaucofuse.hf.space/)
[![CI](https://github.com/abhishekji1/glaucofuse/actions/workflows/ci.yml/badge.svg)](https://github.com/abhishekji1/glaucofuse/actions/workflows/ci.yml)
[![live-check](https://github.com/abhishekji1/glaucofuse/actions/workflows/live-check.yml/badge.svg)](https://github.com/abhishekji1/glaucofuse/actions/workflows/live-check.yml)
[![Licence: MIT (code)](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
![Weights: non-commercial](https://img.shields.io/badge/weights-CC%20BY--NC%204.0-orange.svg)

[![GlaucoFuse demo: fundus photo in, glaucoma probability, gates and cup-to-disc measurements out](docs/media/demo.gif)](https://github.com/abhishekji1/glaucofuse/releases/download/v1.0.1/demo.mp4)

**[Try it live](https://abhishek-1-gglacc-glaucofuse.hf.space/)** · **[Watch the full demo (56 s)](https://github.com/abhishekji1/glaucofuse/releases/download/v1.0.1/demo.mp4)** · [User manual and sample tests](https://github.com/abhishekji1/glaucofuse/releases/download/v1.0.1/03_GlaucoFuse_User_Manual_and_Sample_Tests.pdf) · [Performance](https://github.com/abhishekji1/glaucofuse/releases/download/v1.0.1/04_GlaucoFuse_Performance_Metrics.pdf) · [Blueprint](https://github.com/abhishekji1/glaucofuse/releases/download/v1.0.1/01_GlaucoFuse_Project_Blueprint.pdf)

Real output from the live app (sample T3: the PAPILA-286 glaucoma photo with its clinical record): **Glaucoma suspected, probability 0.964**, branches F1 + F2 + CLIN + FBM, about 6 s on the free CPU Space. An OCT volume takes about 45 s.

This repository is the deployable form of the journal work *"Complementary, redundant or counterproductive? Anatomy-grounded biomarkers and deep encoders for glaucoma detection across unpaired cohorts"* (K. Abhishek, Dr. S. Sudha, College of Engineering Guindy, Anna University). The research models, trained in separate Kaggle notebooks, are combined here into one Python package and **one weight file**. The pipeline reproduces the notebooks' outputs: the fundus probabilities are identical to the cached Kaggle values within 2 × 10⁻⁶ (see [Verification](#verification)).

> Research prototype, for academic and research use only. Not a medical device and not for diagnosis. The authors do not have permission to share data: the website gives access only to the inference front end, not to the training datasets.

## What it does

| Input (all optional) | Branches that switch on | What you get back |
|---|---|---|
| Colour fundus photo | **F1** FLAIR ResNet-50 + Swin-T (512-d), **F2** InceptionV3 + CAM + CBAM (2048-d), **FBM** disc/cup U-Net → 9 rim biomarkers | probability, vertical/horizontal/area CDR, rim-to-disc ratio, ISNT rule, disc/cup overlay |
| OCT optic-nerve-head volume (`.npy`, 64 × 128 × 64) | **OCT** frozen RETFound-OCT ViT-L CLS per B-scan → Bi-GRU (256-d), **OBM** Vol2Map thickness map → 7 RNFL biomarkers | probability, global/S/I/N/T RNFL thickness, RNFL map |
| Clinical values (PAPILA schema) | **CLIN** LightGBM leaf embeddings + MLP (64-d) | probability, list of imputed fields |

The **gated fusion head** projects each branch to 128-d. Absent branches are replaced by a learned "absent" vector and a zero availability flag, and a gate network weighs the branches that are present. Any subset of inputs therefore gets one calibrated probability, plus the gate weight and own probability of every branch used.

```
fundus ──► standardise (SMDG framing, 512 px) ──┬─► F1  FLAIR-SwinT ───────────┐
                                                ├─► F2  InceptionV3-CAM-CBAM ──┤
                                                └─► U-Net disc → U-Net cup ──► FBM (9) ──┤
OCT volume ─┬─► 64 centre B-scans ─► RETFound-OCT ViT-L ─► Bi-GRU ─► OCT ──────────────┤──► gated fusion ─► P(glaucoma)
            └─► Vol2Map (3D→2D) ─► RNFL map ─► 3.46 mm circle ─► OBM (7) ──────────────┤        + gates
clinical ───► median impute ─► LightGBM leaves + MLP ─► CLIN ─────────────────────────────┘
```

## Results (from the manuscript, patient-grouped 10-fold cross-validation)

| Setting | AUC |
|---|---|
| Fundus, gated fusion (SMDG hold-out pool without copies, 4,487 images) | 0.962 |
| Fundus, excluding single-class sources | 0.901 |
| OCT, GRU alone (1,110 volumes, 624 patients) | 0.910 |
| OCT, GRU + RNFL biomarkers | 0.925 |
| PAPILA fundus fusion / + clinical (410 eyes) | 0.902 / 0.899 |
| External KEH (1,544 images), fundus biomarkers | 0.894 |
| External KEH, F1 as supplied → with the disc-crop "canvas" option | 0.348 → 0.801 |

The deployed checkpoint is the full-data refit (`gated_grand_fulldata.pt`), so the table comes from the cross-validated runs and not from this exact checkpoint. The fundus rows leave out 99 pool images that copy a development image; the refit used the whole pool of 4,586. The training cohorts are unpaired (no patient has both fundus and OCT), so **same-patient fundus + OCT fusion is untested**, and the app warns when both are supplied. The F1 encoder is also sensitive to JPEG re-compression (the PAPILA-286 sample scores 0.75 as PNG and 0.41 after saving it as JPEG quality 95), so upload original files.

## Quick start (local)

```bash
python -m venv .venv && . .venv/Scripts/activate      # Windows; use .venv/bin/activate on Linux/macOS
pip install -r requirements-dev.txt
export GLAUCOFUSE_WEIGHTS=/path/to/weights             # folder with glaucofuse_v2.3.pt and retfound_oct_encoder_fp16.pt
python gradio_app.py                                   # http://127.0.0.1:7860
```

From Python:

```python
from glaucofuse.pipeline import load_default
gf = load_default("/path/to/weights")
r = gf.predict(fundus="samples/fundus_glaucoma_PAPILA-286.png", eye="OD",
               clinical={"age": 72, "iop": 21, "pachymetry": 540})
print(r.probability, r.branches_used, r.fundus_biomarkers["vcdr"])
```

**Weights.** `glaucofuse_v2.3.pt` (546 MB) holds every trained component as plain tensors, numbers and strings: the encoders, segmenters, RNFL models, GRU, clinical MLP, LightGBM model text, imputers, scalers and fusion head. It loads with `torch.load(weights_only=True)` and has no dependency on the scikit-learn version. `retfound_oct_encoder_fp16.pt` (607 MB) is the RETFound-OCT encoder alone. Both sit in a private Hugging Face model repo and are not distributed; use the [live app](https://abhishek-1-gglacc-glaucofuse.hf.space/) to run the model. `scripts/build_bundle.py` rebuilds them from the research outputs.

## Verification

`scripts/validate_parity.py` re-runs the pipeline on hold-out images and volumes and compares it with the outputs the original Kaggle notebooks cached:

| Component | Largest difference vs. the notebook outputs |
|---|---|
| F1 / F2 probability (SMDG-format images) | 6.9e-7 / 1.9e-6 |
| F1 / F2 feature vectors | cosine ≥ 0.9999998 |
| Disc/cup biomarkers (vCDR, area CDR, RDR, rims) | ≤ 0.004 |
| RETFound-OCT CLS features (fp16 weights) | cosine ≥ 0.9999993 |
| OCT GRU probability | 7.2e-5 |
| RNFL biomarkers | ≤ 0.008 µm |

`pytest -q tests` runs 14 offline tests (shapes, masks, preprocessing, biomarker geometry, bad inputs, clinical parsing, upload guards) in CI. Three more tests run against the real weights when `GLAUCOFUSE_WEIGHTS` is set.

## Repository layout

```
glaucofuse/models.py     every network (copied from the notebooks, strict-loadable)
glaucofuse/pipeline.py   preprocessing, biomarkers, fusion, GlaucoFuse.predict()
glaucofuse/bundle.py     single-file weight bundle loader
gradio_app.py            web app (local, or the Hugging Face Space; CPU or ZeroGPU)
app/                     abuse limits, model card text
scripts/                 build_bundle, validate_parity, pick_samples, capture_gradio_samples, bench_predict, deploy_space, docs builders
samples/                 2 PAPILA fundus photos + 2 Maetschke OCT volumes (training-cohort examples)
tests/                   offline and real-weight tests
deploy/hf/README.md      Hugging Face Space card
docs/                    documentation sources, demo media; PDFs are attached to each release
```

## Data, licences and use

**Data.** The authors do not have permission to share data. The website gives access only to the inference front end, for academic and research use; it does not provide the datasets the models were trained on.

**Licences.** The code is MIT. The trained weights inherit non-commercial terms from their training data and backbone: the Maetschke et al. OCT volumes (Zenodo 1481223, CC BY-NC 4.0) and RETFound-OCT (Zhou et al., *Nature* 2023, CC BY-NC 4.0). The fundus data come from SMDG-19 (Kiefer et al.) and PAPILA (Kovalyk et al., *Scientific Data* 2022). The four files in `samples/` are single items from the public PAPILA and Maetschke datasets, credited to their authors and included only to demonstrate the app. Use the app and the model for non-commercial academic and research purposes only.
