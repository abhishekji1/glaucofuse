---
doc: Performance Metrics
order: 4
title: GlaucoFuse
subtitle: How fast it answers, how much load it takes, when it sleeps, and how well its models score
version: 1.0.5
date: 2026-12-23
author: K. Abhishek
status: success
---

# 1. Headline numbers
| Measure | Local (PC, 8 CPUs) | Live (HF cpu-basic, 2 vCPU) | Target |
|---|---|---|---|
| Page response (p50, `GET /`) | 5.3 ms | 276 ms | under 300 ms |
| Page response (p95) | 10.5 ms | 335 ms | under 1,000 ms |
| Fundus analysis, wall time (median of 5) | 3.62 s | 6.11 s | under 10 s |
| OCT analysis, wall time (median of 2) | 58.2 s | 45.1 s | under 90 s |
| Clinical-only analysis (median of 5) | 0.78 s | 2.12 s | |
| Concurrent page users sustained | 20 at 137 req/s, p95 196 ms | 20 at 35 req/s, p95 995 ms (capped test) | 20 |
| First failing load step | none up to 20 | none up to the 20-user cap | |
| 4 fundus analyses at once | all done in 8.8 s | all done in 16.1 s, 0 errors | |
| Sleeps after | n/a | 48 h without visitors | |
| Wake-up (cold start) | n/a | not measured (the Space was awake) | |
| Model start-up (weights load) | 17.0 s | 9.6 s (after download) | |
| Main model score | fundus gated fusion AUC 0.962 (10-fold OOF, 4,487 images) | | paper |

> [!LAYMAN]
> The page opens in about a quarter of a second from the live site. A retina photo takes about 6 seconds to analyse, an OCT scan about 45 seconds. Twenty people loading the page at once were all served without errors. Four people analysing photos at the same moment all had results within 16 seconds. If nobody visits for two days the site sleeps, and the next visitor waits while it starts again.

# 2. How it was measured

The live figures below were measured on 2026-12-20 and 2026-12-21, when the Space was still named `glaucoma-scan`. It was renamed to `abhishek-1-gglacc/glaucofuse` the same day: same Space, hardware and code, so the figures still apply.
| Item | Value |
|---|---|
| Tools | `scripts/measure_performance.py` with `performance.json` (pings, load, sleep, metrics); `scripts/bench_predict.py` (analysis latency over the Gradio API) |
| When | 2026-12-20 21:41 to 21:45 UTC (pings, load, sleep); predict benchmark straight after; samples 2026-12-21 |
| From | Owner PC, Windows 11, 8 CPUs; live figures include the internet round trip to the Space |
| Server | Local: the same PC. Live: HF Space cpu-basic (2 vCPU, 16 GB), `TORCH_THREADS=2` |
| Load test | `GET /`, steps of 1, 5, 10 and 20 users, 15 s each; a step passes at p95 ≤ 1,000 ms and ≤ 1% errors; live capped at 20 users |
| Not tested | `/predict` under sustained load: each analysis holds a CPU for seconds, and the queue serialises them by design. A 4-request burst was measured instead |

> [!LAYMAN]
> p50 is the typical wait: half of the requests were faster. p95 is the slow end: 95 out of 100 requests were faster than this, so 1 in 20 users waited longer.

# 3. Response times (pings)
## 3.1 Local
<!-- include: performance_local.md -->

## 3.2 Live deployment
<!-- include: performance_live.md -->

## 3.3 Analysis latency
<!-- include: predict_local.md -->

<!-- include: predict_live.md -->

The live OCT run is faster than the local one because the local PC was also running the browser and other work. The deep OCT step (64 B-scans through RETFound ViT-L) is 97% of OCT time on the live Space (36.8 s of 38.0 s in sample T5); Vol2Map takes 1.2 s. For a fundus photo, the disc/cup segmentation (1.1 s) costs more than the two encoders (0.5 s).

# 4. Load handling capacity
The page and API front end are not the bottleneck: 20 concurrent users got the page with no errors on the live Space. The real limit is model compute. The queue runs 2 analyses at a time and holds up to 32 waiting. Measured: 4 fundus analyses sent together finished in 16 s, which is about 15 a minute when requests arrive at once. With OCT (about 40 s each, 2 at a time) the Space finishes about 3 a minute. The per-visitor limit of 60 analyses an hour (`app/guard.py`) did not trigger during these tests.

| Bottleneck | Seen at | Evidence | Fix if more capacity is needed |
|---|---|---|---|
| CPU time per analysis | 4 simultaneous fundus requests: slowest 12.5 s vs 6.1 s alone | predict_live.json burst | GPU hardware (ZeroGPU when an account is eligible, or a paid T4) |
| OCT encoder (ViT-L on CPU) | every OCT request, about 40 s | timings in the result JSON | GPU; or fewer B-scans (would change results) |
| Queue size 32 | not reached | | raise `max_size` in `gradio_app.py` |

# 5. Sleep, cold start and availability
| Environment | Sleeps | After | Wake-up time | What a visitor sees | Keep-awake option and cost |
|---|---|---|---|---|---|
| HF Space cpu-basic | yes | 48 h without visitors (runtime API `gcTimeout` 172,800 s) | not measured; expect the image start plus about 1.2 GB weight download and 10 s load | "Space is starting" page | paid hardware can be set never to sleep |
| Local | no | n/a | 17 s weight load | | |

# 6. Models
## 6.1 LLM providers
None: the app calls no language model.

## 6.2 Model quality
Cross-validated results from the manuscript (patient-grouped 10-fold, out-of-fold). The deployed weights are the full-data refit, so these figures describe the method, not this exact checkpoint on a held-out set. The fundus rows leave out 99 pool images that copy a development image. The authors do not have permission to share data. The website gives access only to the inference front end, for academic and research use; it does not provide the datasets the models were trained on.

| Model | Task | Split and size | Metric | Value | Baseline or target |
|---|---|---|---|---|---|
| Gated fusion, fundus branches | glaucoma vs normal | SMDG-19 hold-out pool without copies, 4,487 images, 15 sources | AUC | 0.962 | |
| Same, without single-class sources | | subset | AUC | 0.901 | |
| OCT GRU | | Maetschke, 1,110 volumes | AUC | 0.910 | |
| OCT GRU + RNFL biomarkers (stacked) | | same | AUC | 0.925 | GRU alone 0.910 |
| PAPILA fundus fusion / + clinical | | 410 eyes | AUC | 0.902 / 0.899 | |
| Fundus biomarkers, external | | KEH, 1,544 images | AUC | 0.894 | |
| F1, external, as supplied / disc-crop canvas | | KEH | AUC | 0.348 / 0.801 | |

**Packaging fidelity** (this deployment vs the research caches, `parity.json`): F1 and F2 probabilities within 1.9e-6, feature cosine 0.9999999, rim biomarkers within 0.004, RNFL within 0.008 µm, RETFound slice cosine at least 0.9999993, GRU probability within 7.2e-5. Live vs local over the 13 sample tests: within 1.8e-6.

> [!LAYMAN]
> An AUC of 0.96 means: pick one glaucoma photo and one healthy photo at random, and 96 times out of 100 the model gives the glaucoma photo the higher score. The packaged app reproduces the research model's numbers to the sixth decimal place.

## 6.3 Inference speed and size
| Model | Hardware | Load time | Time per request (p50) | Memory | File size |
|---|---|---|---|---|---|
| Fundus path (F1 + F2 + disc/cup) | HF cpu-basic | 9.6 s for the whole app | 1.94 s model time | not readable on the Space | in the 546 MB bundle |
| OCT path (RETFound + GRU + Vol2Map) | HF cpu-basic | | 39.9 s model time | not readable | 607 MB encoder + bundle |
| Clinical (LightGBM + MLP) | HF cpu-basic | | under 10 ms | | in the bundle |

# 7. Server resources
| Measure | Value | How measured |
|---|---|---|
| Start-up (model load) | 9.6 s live, 17.0 s local | `/status` → `load_seconds` |
| Space build and start after a deploy | a few minutes (not timed precisely) | `deploy_space.py --wait`, stage changes BUILDING → APP_STARTING → RUNNING |
| Weights downloaded at start | 1.15 GB | HF model repo file sizes |

# 8. Findings and recommendations
| Finding | Effect | Recommendation | Cost |
|---|---|---|---|
| OCT takes about 40 s on CPU | Slow demo for OCT users | Move to ZeroGPU when an account has a free slot (geekyplaystore from about 2027-01-16) | free |
| Concurrent analyses slow each other | 4 at once doubles the wait | Keep queue concurrency at 2 on 2 vCPU | none |
| Sleep after 48 h | First visitor waits for a cold start | Accept for a demo; weekly live-check wakes it | free |

# 9. Re-running the measurements
```
python scripts/measure_performance.py --base-url http://127.0.0.1:7861 --environment local --only ping load metrics
python scripts/measure_performance.py --base-url https://abhishek-1-gglacc-glaucofuse.hf.space --environment live --allow-live-load --only ping load sleep metrics
python scripts/bench_predict.py --base-url https://abhishek-1-gglacc-glaucofuse.hf.space/ --environment live
python scripts/build_pdf.py --only PERFORMANCE.md
```
