---
doc: Project Blueprint
order: 1
title: GlaucoFuse
subtitle: Gated fusion of fundus, OCT and clinical data for glaucoma detection, packaged and deployed as a web app
version: 1.0.5
date: 2026-12-23
author: K. Abhishek
status: success
---

# 1. Summary
GlaucoFuse turns the research model from the journal paper "Complementary, redundant or counterproductive? Anatomy-grounded biomarkers and deep encoders for glaucoma detection across unpaired cohorts" (K. Abhishek, Dr. S. Sudha, CEG, Anna University) into one installable package and a public web app. A user uploads any subset of a colour fundus photo, an OCT optic-nerve-head volume and clinical values. The app returns a glaucoma probability, the weight each input received, and the measurements behind it: cup-to-disc ratios and rim widths from the fundus photo, and RNFL thickness from the OCT. It runs locally (`python gradio_app.py`) and live at <https://abhishek-1-gglacc-glaucofuse.hf.space/>. The code is public at <https://github.com/abhishekji1/glaucofuse>.

> [!LAYMAN]
> Think of a panel of specialists: one reads the retina photo, one reads the OCT scan, one reads the patient's notes. A chairperson listens to whoever is present, gives more weight to the more convincing one, and gives a single verdict, explaining which measurements led there. If a specialist is absent, the chairperson still decides with the others.

# 2. Source of this blueprint
Written by OmniAgent from the request on 2026-12-20. No owner blueprint was supplied. The research material came from the project folders "Journal", "Journal Version v1" and "Journal Version v2", the fundus comparison and biomarker result folders, and Kaggle notebook outputs.

| Item | Value |
|---|---|
| Request | Look into the journal folders, combine all models into a single package, and create and deploy the project on GitHub (public) and a website |
| Tier | L: six trained networks to consolidate and check against the research outputs, a web app, deployment, and CI |
| Blueprint coverage | not a blueprint run |
| Current status | success, last verified on the live Space on 2026-12-23 (13/13 sample tests) |

# 3. Goals, scope and acceptance criteria
## 3.1 Goals
- One weight file (`glaucofuse_v2.3.pt`) and one Python package that rebuild grand fusion v2.3 exactly as in the research notebooks.
- A web app that accepts any subset of the three inputs and explains its result.
- A public GitHub repo with CI, and a live website.

## 3.2 Acceptance criteria
| ID | Criterion | How it was checked | Result |
|---|---|---|---|
| A1 | Every checkpoint loads with `strict=True` | `scripts/build_bundle.py` | met |
| A2 | Packaged outputs match the research caches | `scripts/validate_parity.py`: F1/F2 probability diff at most 1.9e-6, feature cosine 0.9999999, RNFL at most 0.008 µm, GRU probability diff 7.2e-5 | met |
| A3 | Every input combination gives a result; bad inputs give clear errors | 13 sample tests over HTTP, local and live | met (13/13 both) |
| A4 | Unit tests green in CI on a real push | GitHub Actions `ci.yml`, test job | met |
| A5 | Live site answers real requests | `scripts/capture_gradio_samples.py` against the Space | met |
| A6 | Live and local give the same numbers | samples_local vs samples_live | met (max diff 1.8e-6) |
| A7 | CI deploys to the Space on push | `deploy-hf` job | met: CI run 50703123350 (test + deploy-hf) deployed commit 36d8ad5 to the Space, which reached RUNNING |

## 3.3 Out of scope
- Retraining or changing the model: the deployed weights are the research full-data refit.
- Clinical certification. This is a research prototype, not a medical device.
- Raw DICOM or vendor OCT formats. The app takes a NumPy cube.

# 4. Architecture
A request goes from the browser (or the Gradio API) to `gradio_app.py`. There it is checked: rate limit, file size, file type and clinical value ranges. It then goes to `glaucofuse.pipeline.GlaucoFuse.predict`, which runs only the branches whose inputs are present, scales the biomarkers, and feeds the gated fusion head. The weights download once from a private Hugging Face model repo when the Space starts.

![Architecture](images/architecture.png)

> [!LAYMAN]
> The web page is the reception desk: it checks the forms. The pipeline is the lab: each machine measures one thing. The fusion head is the doctor who reads all the lab slips and writes one report.

## 4.1 Components
| Component | What it does | Technology | Runs on |
|---|---|---|---|
| `gradio_app.py` | UI, API (`/predict`, `/status`), limits, report text and figures | Gradio 6.34 (Space), 6.9 (local) | HF Space cpu-basic |
| `app/guard.py` | 60 requests/hour per visitor, 15 MB image and 64 MB OCT caps, clinical parsing with plausible ranges | Python | Space |
| `glaucofuse/pipeline.py` | Preprocessing, the six branches, fusion, warnings, overlay | PyTorch 2.11, timm 1.0.27, LightGBM 4.6 | Space / local |
| `glaucofuse/models.py` | Every network class, copied verbatim from the notebooks | PyTorch | |
| `glaucofuse/bundle.py` | Loads the single bundle (`weights_only=True`) and the RETFound encoder | PyTorch | |
| `scripts/build_bundle.py` | Collects the research checkpoints into one file and checks the LightGBM leaf parity | PyTorch, joblib | owner PC |
| Weights repo | `abhishek-1-gglacc/glaucofuse-weights` (private): bundle 546 MB + RETFound fp16 607 MB + manifest | HF Hub | Hugging Face |
| CI | Tests on every push, then deploy to the Space | GitHub Actions | GitHub |

# 5. Models and tools chosen
## 5.1 Grand fusion v2.3 (six branches + gated head)
| Field | Detail |
|---|---|
| What it is | A multimodal classifier: six branch encoders feeding a gated fusion head |
| Used for | The glaucoma probability and branch gates |
| Provider and exact ID | Own model, `gated_grand_fulldata.pt` (journal v2.3, full-data refit) |
| Resource links | Repo README; `app/ABOUT.md` (model card) |
| Licence | Code MIT. Weights non-commercial (trained on CC BY-NC data, builds on CC BY-NC RETFound) |
| Size and hardware | F1 53.6M, F2 22.9M, disc/cup U-Nets 2 × 24.5M, Vol2Map 2 × 3.7M, GRU 2.5M, clinical 0.07M, fusion 0.99M parameters, plus RETFound ViT-L 303M. CPU: fundus about 2 s, OCT about 40 s |
| Cost and limits | Free (CPU Space) |
| Verified | Strict load and parity run, 2026-12-20 |

**Why this one:** it is the paper's final model, and it is the only variant that accepts every subset of inputs.

**Alternatives considered:**

| Alternative | Why not chosen |
|---|---|
| Separate apps per modality | The paper's contribution is the single gated model for incomplete inputs |
| The v2.2 fusion | v2.3 is the version reported in the manuscript and uses the v3 biomarker segmenter |

> [!LAYMAN]
> Each branch is a specialist. The "gate" is how loudly each one gets to speak for this patient. A branch whose input is missing is replaced by a learned "absent" marker, so the head knows not to count it.

## 5.2 Branch models
| Branch | Model | Input | Output |
|---|---|---|---|
| F1 | FLAIR ResNet-50 + Swin-T hybrid (`G4_FLAIR_SwinT`) | fundus 384 px | 512-d features |
| F2 | InceptionV3 with channel, spatial and CBAM attention | fundus 299 px | 2048-d |
| FBM | Two-stage UNet-ResNet34 disc/cup segmenter (512 px full image, then 256 px disc crop, flip TTA) | fundus | 9 rim biomarkers (vertical, horizontal and area CDR, rim-to-disc ratio, ISNT rims) |
| OCT | RETFound-OCT ViT-L/16 (frozen, CLS token per B-scan, 64 slices) into a Bi-GRU | OCT cube | 256-d |
| OBM | Vol2Map 3D-to-2D U-Net (2 seeds × mirror TTA), 3.46 mm circle | OCT cube | 7 RNFL biomarkers |
| CLIN | LightGBM (60 trees, 8 leaves) leaf embeddings + MLP | 10 clinical values | 64-d |

## 5.3 RETFound-OCT
| Field | Detail |
|---|---|
| What it is | Retinal foundation model (ViT-L/16, masked autoencoder pre-training) |
| Used for | Frozen per-slice encoder of the OCT branch |
| Provider and exact ID | Zhou et al., Nature 2023. `timm vit_large_patch16_224`, `global_pool=""`, stored as fp16 encoder only |
| Licence | CC BY-NC 4.0 |
| Size and hardware | 303M parameters, 607 MB fp16 file. The CPU cost dominates the OCT run (about 40 s for 64 slices) |
| Verified | Slice cosine against the research cache at least 0.9999993, 2026-12-20 |

**Why this one:** the OCT GRU was trained on its features; another encoder would need retraining.

## 5.4 Hosting: Hugging Face Space (cpu-basic)
| Field | Detail |
|---|---|
| What it is | Managed app hosting |
| Used for | The public website and Gradio API |
| Provider and exact ID | `abhishek-1-gglacc/glaucofuse`, cpu-basic: 2 vCPU, 16 GB RAM, 50 GB non-persistent disk, free |
| Cost and limits | Free. Sleeps after 48 h without visitors (runtime API `gcTimeout` 172,800 s) |
| Verified | <https://huggingface.co/docs/hub/spaces-overview>, runtime API, 2026-12-21 |

**Why this one:** new Gradio Spaces now need a paid plan or a ZeroGPU slot. Both ZeroGPU slots on the main account were in use, and the second account was under 30 days old. Reusing the owner's existing Phase-2 Space kept it free. The owner chose this option.

| Alternative | Why not chosen |
|---|---|
| New ZeroGPU Space | No free ZeroGPU slot on any account (2/2 used, or the account too new) |
| AWS EC2 | Costs money; the CPU Space is fast enough for a demo |

# 6. Data
**Data and access statement.** The authors do not have permission to share data. The website gives access only to the inference front end, for academic and research use; it does not provide the datasets the models were trained on. The four example inputs are single files from the public PAPILA and Maetschke datasets, credited to their authors, and are there only to show how the app works.

| Dataset or input | Source | Licence | Size | How it is used |
|---|---|---|---|---|
| SMDG-19 fundus | Kaggle `deathtrooper/multichannel-glaucoma-benchmark-dataset` | listed as "other" | 4,586 hold-out images, 15 sources | Fundus branches (training, in the research runs) |
| PAPILA | Kovalyk et al., Sci. Data 2022, figshare 14798004 | not stated in the figshare API (check the paper) | 410 eyes, 205 patients | Clinical branch; two sample photos |
| Maetschke OCT | Zenodo 1481223 | CC BY-NC 4.0 | 1,110 Cirrus ONH volumes, 624 patients | OCT branches; two sample volumes |

The cohorts are unpaired: no patient has both fundus and OCT. A fundus + OCT request therefore gets a warning that this combination is untested. The app stores nothing a user uploads beyond Gradio's temporary files.

# 7. Key decisions
| Decision | Chosen | Rejected alternative | Why | Evidence |
|---|---|---|---|---|
| Weight packaging | One bundle with arrays and a LightGBM model string, loadable with `weights_only=True` | Pickled sklearn and LightGBM objects | Safe loading, one file | `bundle.py`, parity run |
| RETFound storage | Separate fp16 encoder file | Inside the bundle, fp32 | Halves 1.2 GB; cosine still 0.9999993 | parity.json |
| Fundus preprocessing | Images already in SMDG format pass through unchanged; raw photos are cropped to the field of view and masked to a circle | Always auto-crop | Auto-cropping SMDG images shifted F1 by up to 0.17 | Parity check; raw-photo gap reduced from 0.112 to 0.059 |
| Clinical inputs | Text boxes, empty means unknown, range checks | Gradio Number boxes | Number boxes send 0 for an empty field once shown, so a missing IOP was scored as 0 | Browser test 2026-12-21 (bug found and fixed in 1.0.1) |
| Hosting | Reuse the existing CPU Space (renamed from glaucoma-scan to glaucofuse on 2026-12-21) | New ZeroGPU Space / AWS | Free, and the owner chose it | HF 402 responses on create |
| Weights location | Private HF model repo | Public repo / Git LFS on GitHub | Licence terms of the training data; GitHub size limits | |

# 8. Deployment
| Environment | URL | Hosting | Owner account (key name) | Status |
|---|---|---|---|---|
| Live | <https://abhishek-1-gglacc-glaucofuse.hf.space/> | HF Space cpu-basic | abhishek-1-gglacc (`HUGGINGFACE_FULL_ACCESS_API_KEY_1`) | running app 1.0.3 |
| Weights | huggingface.co/abhishek-1-gglacc/glaucofuse-weights (private) | HF model repo | same | 3 files uploaded |
| Code | <https://github.com/abhishekji1/glaucofuse> | GitHub, public | abhishekji1 (gh CLI session) | CI green |
| Local | <http://127.0.0.1:7861/> | owner PC | n/a | verified |

`scripts/deploy_space.py` uploads only an allow-list of files (package, app, samples, requirements, Space card). The Space reads `WEIGHTS_REPO` and `TORCH_THREADS` as variables and `HF_TOKEN` as a secret. CI runs the same script when the repo variable `HF_SPACE` and the secret `HF_TOKEN` are set. **Roll back:** in the Space's Files tab, revert to an earlier commit, or run the deploy from an older git tag. The old Phase-2 app is the Space commit `03c13263eebe8483e00f9cdb2a40aa5bfbdd3a58`.

# 9. Risks and limitations
| Risk or limitation | Effect | Mitigation |
|---|---|---|
| Sample inputs come from the training cohorts | Their scores are optimistic | Stated under the Examples and in the model card |
| Tight optic-disc crops from other cameras | F1 failed on the external KEH set as supplied (AUC 0.348) | "Optic-disc crop" option (canvas fix, AUC 0.801) |
| Fundus + OCT of the same patient never seen in training | Combined score unvalidated | Warning shown on every such request |
| OCT on CPU takes about 40 s | Slow for many users | Queue (2 at a time, 32 waiting); GPU hardware if needed |
| Non-commercial data licences | No commercial use | Stated in README, model card and Space card |
| F1 sensitive to JPEG re-compression | A re-saved copy can move the score a lot (0.75 → 0.41 on a sample) | Stated in the app and manual; upload originals; robustness training is future work |
| Abusive uploads (memory) | A crafted wide image or flat OCT cube could exhaust RAM | Size, aspect and per-axis limits (found by the independent review, fixed in 1.0.1) |
| Full-access token as the Space secret | Wider access than needed | Replace with a read-only token for the weights repo |

# 10. Version history
| Version | Date | Change |
|---|---|---|
| 1.0.0 | 2026-12-20 | First build: package, bundle, app, CI, deployed to the Space |
| 1.0.1 | 2026-12-21 | Clinical inputs: empty fields no longer sent as 0; range checks; RNFL figure title fixed. Independent review fixes: image and OCT memory limits, EXIF rotation, 16-bit images, rate-limit key from the trusted proxy hop, 64 MB upload cap, "Unknown" sex/lens, safer deploy defaults |
| 1.0.2 | 2026-12-21 | GitHub secret and variables set; CI deploys on push and on manual runs, proved on a real push |
| 1.0.3 | 2026-12-21 | Space renamed from glaucoma-scan to abhishek-1-gglacc/glaucofuse; links and demo updated; empty leftover weights repo deleted |
| 1.0.4 | 2026-12-21 | Co-author credited as Dr. S. Sudha in the app header (app 1.0.2), documents, screenshots and demo video |
| 1.0.5 | 2026-12-23 | Paper title updated; data and access statement added everywhere (inference front end only, academic and research use, no training data); fundus AUCs updated to the paper's copy-free values (0.962 and 0.901); app 1.0.3 |

# 11. Sources
- [Hugging Face Spaces overview (hardware)](https://huggingface.co/docs/hub/spaces-overview), checked 2026-12-21
- [Hugging Face storage limits](https://huggingface.co/docs/hub/storage-limits), checked 2026-12-21
- [GitHub Actions billing](https://docs.github.com/en/billing/managing-billing-for-your-products/managing-billing-for-github-actions/about-billing-for-github-actions), checked 2026-12-21
- [Maetschke OCT dataset, Zenodo 1481223](https://zenodo.org/records/1481223), licence read from the Zenodo API 2026-12-20
- [PAPILA, figshare 14798004](https://figshare.com/articles/dataset/PAPILA/14798004), checked 2026-12-20
- [RETFound](https://github.com/rmaphoh/RETFound_MAE), CC BY-NC 4.0
