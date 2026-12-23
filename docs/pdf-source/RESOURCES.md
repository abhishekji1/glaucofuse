---
doc: Resources and Quotas
order: 2
title: GlaucoFuse
subtitle: Every service, model, tool and account the project uses, and its limits
version: 1.0.5
date: 2026-12-23
author: K. Abhishek
status: success
---

# 1. At a glance
| Item | Value |
|---|---|
| Paid resources | none |
| Expected monthly cost | $0: free CPU Space, free private model storage (well under the 100 GB quota), free Actions minutes on a public repo |
| Resources that keep running | the HF Space `abhishek-1-gglacc/glaucofuse` (free; sleeps after 48 h without visitors) |
| Nearest limit | the app's own limit of 60 analyses per hour per visitor; after that, OCT throughput (about 40 s each, 2 at a time) |
| Quotas checked | 2026-12-21: Hugging Face docs and runtime API, GitHub docs |
| LLMs | none: the app calls no language model |

> [!LAYMAN]
> This is the list of everything the project borrows from outside services, and how much of each it may use before it has to wait or pay. Everything here is on a free plan.

**Data and access.** The authors do not have permission to share data. The website gives access only to the inference front end, for academic and research use; it does not provide the datasets the models were trained on.

# 2. Component map: what is used for what
| Component | Job | Service, model or tool | Why this one |
|---|---|---|---|
| Web UI and API | Uploads, report, figures, `/predict` and `/status` endpoints | Gradio 6.34 on a HF Space | Free hosting, file uploads and API out of the box |
| Inference | Runs the six branches and the fusion head | PyTorch on 2 vCPU | The model fits in 16 GB RAM and needs no GPU at demo load |
| Weight storage | Holds the 546 MB bundle and the 607 MB RETFound encoder | HF model repo, private | Large files, read with a token at start-up |
| Source and CI | Code, tests, deploy | GitHub + Actions | Public repo: Actions free |
| Research training (past) | Training and cross-validation runs | Kaggle notebooks | Where the journal experiments ran; not used at run time |

# 3. LLMs and AI models
No LLM. The AI models are the project's own networks plus RETFound-OCT, all bundled with the app:

| Model | Source | Licence | File | Used for |
|---|---|---|---|---|
| Grand fusion v2.3 (F1, F2, FBM, OCT GRU, OBM, CLIN, fusion head) | own research, journal v2.3 | non-commercial (training data) | `glaucofuse_v2.3.pt`, 546.3 MB | everything except the OCT slice encoder |
| RETFound-OCT ViT-L/16 | Zhou et al., Nature 2023 | CC BY-NC 4.0 | `retfound_oct_encoder_fp16.pt`, 606.7 MB | OCT slice features |

## 3.1 Quotas and limits
| Limit | Value | What the app does when it is reached | Source, date checked |
|---|---|---|---|
| Analyses per visitor | 60 per hour (sliding window, per IP) | Clear error message asking to wait | `app/guard.py`, 2026-12-21 |
| Upload size | fundus 15 MB, OCT 64 MB | Clear error message | `app/guard.py` |
| Queue | 2 analyses at a time, 32 waiting | Gradio shows the queue position | `gradio_app.py` |

# 4. Hosting, compute and storage
| Resource | Provider and plan | Created under (key name) | Quota or limit | Current use | Cost | Source, date checked |
|---|---|---|---|---|---|---|
| HF Space `abhishek-1-gglacc/glaucofuse` | Hugging Face, cpu-basic | `HUGGINGFACE_FULL_ACCESS_API_KEY_1` (abhishek-1-gglacc) | 2 vCPU, 16 GB RAM, 50 GB non-persistent disk; sleeps after 48 h idle | RUNNING, v1.0.1; weights loaded in 10.7 s after download | free | [spaces-overview](https://huggingface.co/docs/hub/spaces-overview); runtime API 2026-12-21 |
| HF model repo `abhishek-1-gglacc/glaucofuse-weights` | Hugging Face, private | same | 100 GB private storage per free account; 500 GB per file | 3 files, about 1.15 GB | free | [storage-limits](https://huggingface.co/docs/hub/storage-limits), 2026-12-21 |
| HF model repo `geekyplaystore/glaucofuse-weights` | Hugging Face, private | `HUGGINGFACE_FULL_ACCESS_API_KEY_2` | same | empty; created while checking which account could host | free | deleted 2026-12-21 |

New Gradio Spaces now need a paid plan or a free ZeroGPU slot (two per free account). Both slots on abhishek-1-gglacc and abhi-shek-k-k are used. geekyplaystore becomes eligible for ZeroGPU about 30 days after its creation (around 2027-01-16). That is why the existing CPU Space was reused.

# 5. Development, CI and source control
| Resource | Used for | Quota or limit | Current use | Source, date checked |
|---|---|---|---|---|
| GitHub repo `abhishekji1/glaucofuse` (public) | source, CI, releases | standard runners free for public repos | about 1 min per CI run (61 to 71 s measured on 3 runs) | [Actions billing](https://docs.github.com/en/billing/managing-billing-for-your-products/managing-billing-for-github-actions/about-billing-for-github-actions), 2026-12-21 |
| GitHub Actions `ci.yml` | tests on every push; deploy job when `HF_SPACE` and `HF_TOKEN` are set | as above | test job green | |
| GitHub Actions `live-check.yml` | weekly check that the live URL answers; opens an issue if not | as above | needs the `LIVE_URLS` variable | |

# 6. Libraries and frameworks
| Package | Version (Space / local) | Licence | Used for |
|---|---|---|---|
| torch | 2.11.0 CPU / 2.10.0 | BSD-3-Clause | all networks |
| torchvision | 0.26.0 / 0.25.0 | BSD | InceptionV3, ResNet backbones, transforms |
| timm | 1.0.27 | Apache-2.0 | Swin-T, ViT-L (RETFound) |
| lightgbm | 4.6.0 | MIT | clinical leaf embeddings |
| numpy, scipy, pillow | ≥2.0, ≥1.13, ≥10 | BSD / HPND | arrays, morphology, images |
| matplotlib | ≥3.8 | PSF-style | RNFL map figure |
| huggingface_hub | ≥0.30 | Apache-2.0 | weight download |
| gradio | 6.34.0 (Space card) / 6.9.0 | Apache-2.0 | UI and API |
| pytest, gradio_client, playwright, reportlab, python-docx | dev only | various | tests, sample capture, demo, documents |

# 7. Accounts, keys and where secrets live
Names only. Values stay in the shared key file (`SECRET_PATH_API_KEYS_AGENT`) and in the platforms' secret stores.

| Secret or key name | Service | Account it acts as | Stored in (local) | Stored in (deployed) |
|---|---|---|---|---|
| `HUGGINGFACE_FULL_ACCESS_API_KEY_1` | Hugging Face | abhishek-1-gglacc | key file | Space secret `HF_TOKEN` (reads the private weights) |
| `HUGGINGFACE_FULL_ACCESS_API_KEY_2` | Hugging Face | geekyplaystore | key file | not used |
| GitHub CLI session | GitHub | abhishekji1 | gh keyring | repo secret `HF_TOKEN` (stored 2026-12-21) used by the CI deploy |
| Space variables | `WEIGHTS_REPO=abhishek-1-gglacc/glaucofuse-weights`, `TORCH_THREADS=2` | | | Space settings (not secret) |

The app has no logins.

# 8. Stop and tear down
```
# pause the Space (stops it; restart from Settings)
python -c "from huggingface_hub import HfApi; HfApi().pause_space('abhishek-1-gglacc/glaucofuse')"
# restore the old Phase-2 app (its last commit before GlaucoFuse)
git clone https://huggingface.co/spaces/abhishek-1-gglacc/glaucofuse && cd glaucofuse
git revert --no-edit 03c13263eebe8483e00f9cdb2a40aa5bfbdd3a58..HEAD && git push
# delete for good (owner confirmation needed)
python -c "from huggingface_hub import HfApi; HfApi().delete_repo('abhishek-1-gglacc/glaucofuse-weights')"
gh repo delete abhishekji1/glaucofuse
```
Each `HfApi()` call needs the matching account's token in `HF_TOKEN`.

# 9. Notes on quota figures
Limits change without notice. Every figure above shows the date it was checked and the page it came from. The Hugging Face overview page says free Spaces sleep "after a period of time if unused" without giving a number. The 48 h figure is this Space's own `gcTimeout` read from the runtime API.
