---
title: GlaucoFuse
subtitle: Gated fusion of fundus, OCT and clinical data for glaucoma detection
version: 1.0.5
date: 2026-12-23
author: K. Abhishek
---

# 1. Overview
GlaucoFuse packages the journal model *grand fusion v2.3* ("Complementary, redundant or counterproductive? Anatomy-grounded biomarkers and deep encoders for glaucoma detection across unpaired cohorts", K. Abhishek and Dr. S. Sudha, CEG, Anna University) as one Python package, one weight bundle and a Gradio web app. Users give any subset of a colour fundus photo, an OCT optic-nerve-head volume and clinical values. They get a glaucoma probability, per-branch gates, cup-to-disc and rim biomarkers, and an RNFL thickness map. Status: deployed and verified at <https://abhishek-1-gglacc-glaucofuse.hf.space/>; code at <https://github.com/abhishekji1/glaucofuse>.

# 2. Version history
| Version | Date | Change | Sections updated |
|---|---|---|---|
| 1.0.0 | 2026-12-20 | First build: consolidated package and bundle, Gradio app, tests, CI, deployed to the HF Space | All |
| 1.0.1 | 2026-12-21 | Clinical inputs are text boxes (empty = unknown; Gradio Number boxes sent 0 for empty fields) with range checks; RNFL figure title fixed; sample tests T11 and T12; performance and latency measured; independent-review fixes (image/OCT memory limits, EXIF rotation, 16-bit images, rate-limit key = trusted proxy hop, 64 MB upload cap, Unknown sex/lens, deploy defaults, CI syntax check) | 4.1, 8, 10, 12, 13, 16 |
| 1.0.2 | 2026-12-21 | GitHub secret `HF_TOKEN` and variables set; CI deploys on push and on manual runs (workflow_dispatch); first CI deploy and live-check green | 3, 13, 16 |
| 1.0.3 | 2026-12-21 | Space renamed from `glaucoma-scan` to `abhishek-1-gglacc/glaucofuse` (new app URL; old direct link returns 404, the Hub page redirects); GitHub variables, links and demo video updated; sample tests re-run live; empty leftover repo `geekyplaystore/glaucofuse-weights` deleted | 3, 13, 16 |
| 1.0.4 | 2026-12-21 | Co-author credited as Dr. S. Sudha in the app header (app 1.0.2), README, documents and demo video | 1, 16 |
| 1.0.5 | 2026-12-23 | Paper title updated; data and access statement added everywhere (inference front end only, academic and research use, no training data); fundus AUCs updated to the paper's copy-free values (0.962 and 0.901); app 1.0.3; GitHub homepage link corrected | 1, 11, 12, 16 |

# 3. Requirements and scope
Request: study the journal folders (Journal, Journal Version v1 and v2), combine all models into a single file for easier use, and create and deploy the project on GitHub (public) and a website.

Acceptance criteria: every checkpoint loads strictly; the packaged outputs match the research caches; every input combination works over HTTP with clear errors for bad input; CI is green; the live site answers. All are met; a push to `main` redeploys the Space through CI (proved on commit 36d8ad5).

Non-goals: retraining, clinical certification, vendor OCT formats.

# 4. Architecture
The browser or API client calls `gradio_app.py`. It checks the rate limit, file sizes and types, and parses the clinical values, then calls `GlaucoFuse.predict`. The pipeline runs only the branches whose inputs are present: F1 and F2 fundus encoders, the FBM disc/cup segmenter, the OCT RETFound + Bi-GRU branch, the OBM Vol2Map RNFL branch, and the CLIN LightGBM + MLP branch. It scales the biomarkers and feeds the gated fusion head, which uses availability masks and learned "absent" vectors. When the Space starts, the weights download from the private HF model repo.

![Architecture](images/architecture.png)

## 4.1 Key decisions
| Decision | Chosen | Rejected alternative | Why |
|---|---|---|---|
| Weight packaging | One `weights_only` bundle (tensors, arrays, LightGBM model string) | Pickled objects | Safe load, one file |
| RETFound | Separate fp16 encoder | fp32 inside the bundle | 607 MB instead of 1.2 GB; cosine 0.9999993 |
| Fundus framing | Pass SMDG-format images through; crop and circle-mask raw photos | Always auto-crop | Auto-crop shifted F1 by up to 0.17 on SMDG images |
| Clinical input widgets | Text boxes with range checks | `gr.Number` | Number sent 0 for empty fields once the accordion was opened |
| Hosting | Reuse the old Phase-2 CPU Space, renamed from `glaucoma-scan` to `abhishek-1-gglacc/glaucofuse` | New ZeroGPU Space | No free ZeroGPU slot; owner's choice |

# 5. Tech stack
| Layer | Technology | Version |
|---|---|---|
| UI / API | Gradio | 6.34.0 on the Space, 6.9.0 locally |
| Deep learning | PyTorch, torchvision (CPU build on the Space) | 2.11.0 / 0.26.0 |
| Backbones | timm (Swin-T, ViT-L) | 1.0.27 |
| Tabular | LightGBM | 4.6.0 |
| Weights | huggingface_hub | ≥0.30 |
| Python | CPython | 3.12 (Space, CI) |
| Hosting | Hugging Face Space, cpu-basic | 2 vCPU, 16 GB |
| CI | GitHub Actions | checkout@v7, setup-python@v7 |

# 6. Project structure
```
GlaucoFuse/
  gradio_app.py            web app: UI, /predict and /status API, report text, figures
  glaucofuse/models.py     every network class (verbatim from the notebooks)
  glaucofuse/pipeline.py   preprocessing, branches, fusion, warnings, overlay
  glaucofuse/bundle.py     bundle and RETFound loaders
  app/guard.py             rate limit, upload caps, clinical value parsing
  app/ABOUT.md             model card shown in the app
  samples/                 2 fundus photos, 2 OCT volumes, samples.json
  scripts/build_bundle.py  research checkpoints -> glaucofuse_v2.3.pt (+ RETFound fp16)
  scripts/validate_parity.py, pick_samples.py, capture_gradio_samples.py, bench_predict.py
  scripts/deploy_space.py  allow-list upload to the HF Space
  tests/                   12 offline tests + 3 real-weight tests
  deploy/hf/README.md      Space card
  docs/                    this document, PDF sources, media (demo)
  Documentations/          generated PDFs
```

# 7. Setup and running locally
1. Python 3.12 or later. Optional: a CUDA GPU.
2. `pip install -r requirements-dev.txt` (CPU torch comes from the PyTorch index).
3. Either put `glaucofuse_v2.3.pt` and `retfound_oct_encoder_fp16.pt` in a folder and set `GLAUCOFUSE_WEIGHTS=<folder>`, or set `HF_TOKEN` to download them from the weights repo.
4. `python gradio_app.py`, then open <http://127.0.0.1:7860> (`GRADIO_SERVER_PORT` changes the port).

Python use without the UI:
```
from glaucofuse.pipeline import load_default
gf = load_default("path/to/weights")
r = gf.predict(fundus="samples/fundus_glaucoma_PAPILA-286.png")
print(r.probability, r.branches_used, r.fundus_biomarkers)
```

# 8. Configuration and environment variables
| Variable | Purpose | Required | Where it is stored when deployed |
|---|---|---|---|
| `GLAUCOFUSE_WEIGHTS` | Local folder holding the two weight files | local only | not used on the Space |
| `WEIGHTS_REPO` | HF model repo to download the weights from | no (default `abhishek-1-gglacc/glaucofuse-weights`) | Space variable |
| `HF_TOKEN` | Reads the private weights repo | yes on the Space | Space secret |
| `TORCH_THREADS` | CPU threads for torch | no (default min(4, CPUs)) | Space variable `2` |
| `USE_GPU` | Enable the ZeroGPU path | no | not set (CPU Space) |
| `RATE_PER_HOUR`, `MAX_IMAGE_MB`, `MAX_OCT_MB` | Abuse limits (60, 15, 64) | no | defaults |
| `TRUSTED_PROXY_HOPS` | Which X-Forwarded-For entry (from the right) is the visitor | no (default 1) | default |

# 9. LLM providers and fallback
Not applicable: the app calls no language model.

# 10. API reference
| Method | Path | Purpose | Request | Response |
|---|---|---|---|---|
| Gradio API | `/predict` | Analyse inputs | fundus file or null, image type ("Full fundus photo" / "Optic-disc crop"), OCT `.npy` or null, eye ("Auto"/"OD"/"OS"), age, sex, sphere, cylinder, axis, lens, IOP, CCT, axial length (strings or null) | label, Markdown report, overlay image, RNFL image, JSON (probability, label, branches_used, gates, branch_probabilities, timings_ms, biomarkers, clinical_imputed, warnings) |
| Gradio API | `/status` | Health and versions | none | `{"status": "ok", "app_version", "model", "branches", "gpu", "load_seconds"}` |

# 11. Data and models
**Data and access statement.** The authors do not have permission to share data. The website gives access only to the inference front end, for academic and research use; it does not provide the datasets the models were trained on. The four example inputs are single files from the public PAPILA and Maetschke datasets, credited to their authors, and are there only to show how the app works. The weights are kept in a private repo and are not distributed.

Data: SMDG-19 fundus (4,586 hold-out images, 15 sources; Kaggle, licence "other"), PAPILA (410 eyes; figshare 14798004), Maetschke Cirrus ONH OCT (1,110 volumes; Zenodo 1481223, CC BY-NC 4.0). The cohorts are unpaired. Models: grand fusion v2.3 full-data refit (`glaucofuse_v2.3.pt`, 546.3 MB) and RETFound-OCT (CC BY-NC 4.0, `retfound_oct_encoder_fp16.pt`, 606.7 MB); `MANIFEST.json` lists their sizes, SHA-256 checksums and licences. Cross-validated AUCs (patient-grouped 10-fold, out-of-fold): fundus 0.962 (4,487 images, without the 99 copies of development images), OCT GRU 0.910, OCT + RNFL 0.925, PAPILA fusion 0.902, external KEH biomarkers 0.894.

# 12. Testing
| Suite | What it covers | Result (date) | Mocked or live |
|---|---|---|---|
| `tests/test_models.py` (14) | Network shapes, fusion with missing branches, preprocessing, RNFL sectors, clinical parsing, proxy-hop rate-limit key, image/OCT input guards | pass, CI and local, 2026-12-21 | random weights |
| `tests/test_weights.py` (3) | Real bundle loads, end-to-end predictions on the samples | pass locally 2026-12-21 | real weights |
| `scripts/validate_parity.py` | Package vs research caches | pass (diffs ≤ 1.9e-6) | real |
| `scripts/capture_gradio_samples.py` (13 cases) | Every feature, edge and error case over HTTP | 13/13 local 2026-12-21, live 2026-12-23 | live |
| Browser check (Playwright) | Clinical accordion: empty fields imputed, IOP 0 refused | pass 2026-12-21 | local |

# 13. Deployment and CI/CD
The Space `abhishek-1-gglacc/glaucofuse` (cpu-basic) is owned by the account behind `HUGGINGFACE_FULL_ACCESS_API_KEY_1`. Deploy with:
```
HF_TOKEN=<from the key file> python scripts/deploy_space.py --space abhishek-1-gglacc/glaucofuse \
  --include "glaucofuse/*.py" --include "app/*" --include "samples/*" --include gradio_app.py --include requirements.txt --wait
```
CI (`.github/workflows/ci.yml`) runs the tests on every push. Its `deploy-hf` job runs the same command on every push to `main` and on a manual run (Actions → CI → Run workflow), using the repo variable `HF_SPACE` and the secret `HF_TOKEN`; both are set, and the first CI deploy (commit 36d8ad5) reached RUNNING. `live-check.yml` checks `LIVE_URLS` weekly. Roll back by reverting the Space's git history; the previous Phase-2 app is commit `03c13263eebe8483e00f9cdb2a40aa5bfbdd3a58`.

# 14. Access
| What | Link | Status |
|---|---|---|
| Live app | <https://abhishek-1-gglacc-glaucofuse.hf.space/> | running |
| Space page | <https://huggingface.co/spaces/abhishek-1-gglacc/glaucofuse> | |
| Weights (private) | <https://huggingface.co/abhishek-1-gglacc/glaucofuse-weights> | owner only |
| Code | <https://github.com/abhishekji1/glaucofuse> | public |

No app logins.

# 15. Operations: stop, restart, tear down
```
python -c "from huggingface_hub import HfApi; HfApi().pause_space('abhishek-1-gglacc/glaucofuse')"     # stop
python -c "from huggingface_hub import HfApi; HfApi().restart_space('abhishek-1-gglacc/glaucofuse')"   # restart
python -c "from huggingface_hub import HfApi; HfApi().delete_repo('abhishek-1-gglacc/glaucofuse-weights')"  # delete weights (confirm first)
```

# 16. Known limitations and next steps
- Sample inputs are from the training cohorts, so their scores are optimistic.
- Fundus + OCT of one patient was never in training; the app warns on that combination.
- OCT takes about 40 s on CPU; move to ZeroGPU when an account has a free slot.
- Tight disc crops need the "Optic-disc crop" option.
- F1 is sensitive to JPEG re-compression (sample: fused 0.75 as PNG, 0.41 as JPEG q95); upload original files.
- Replace the full-access token in the Space secret with a read-only token.
