Measured 2026-12-20 21:42 UTC against the **live** app at `https://abhishek-1-gglacc-glaucoma-scan.hf.space`, from Windows 11 (8 CPUs, Python 3.14.5). Live figures include the internet round trip from this machine to the host.

### Response times (pings)

| Endpoint | Requests | OK | First | p50 | p95 | p99 | Max |
|---|---|---|---|---|---|---|---|
| Home page `GET /` | 20 | 20 | 1,089 ms | 276 ms | 335 ms | 938 ms | 1,089 ms |
| Gradio config `GET /config` | 20 | 20 | 1,287 ms | 258 ms | 526 ms | 1,135 ms | 1,287 ms |

### Load capacity

Endpoint `/` (Home page), 15 s per step. A step passes when p95 is at most 1000 ms and at most 1% of requests fail.

| Concurrent users | Requests | Req/s | p50 | p95 | p99 | Errors | 429s | Result |
|---|---|---|---|---|---|---|---|---|
| 1 | 51 | 3.4 | 284 ms | 297 ms | 678 ms | 0.0% | 0 | Pass |
| 5 | 242 | 15.8 | 287 ms | 349 ms | 1,265 ms | 0.0% | 0 | Pass |
| 10 | 406 | 26.6 | 345 ms | 460 ms | 1,359 ms | 0.0% | 0 | Pass |
| 20 | 535 | 35.0 | 528 ms | 995 ms | 1,470 ms | 0.0% | 0 | Pass |

**Sustained:** 20 concurrent users at 35.0 requests per second, p95 995 ms. Every step passed; the limit is higher than the largest step.

### Sleep and cold start

| Item | Value |
|---|---|
| Hugging Face Space | `abhishek-1-gglacc/glaucoma-scan` |
| Stage when checked | RUNNING |
| Hardware | cpu-basic |
| Sleeps after | 48 h without visitors (172,800 s) |
| Checked | 2026-12-20 21:42 UTC (Hugging Face runtime API) |
| Wake-up time | not measured: the Space was awake (it is timed only when found asleep) |

### Model evaluation metrics

**Grand fusion v2.3 (manuscript CV)**: `docs/pdf-source/model_metrics.json` (patient-grouped 10-fold OOF, file dated 2026-12-20)

| Metric | Value |
|---|---|
| auc.fundus_gated_fusion_SMDG_4487_without_copies | 0.962 |
| auc.fundus_without_single_class_sources | 0.901 |
| auc.oct_gru_1110_volumes | 0.91 |
| auc.oct_gru_plus_rnfl_biomarkers | 0.925 |
| auc.papila_fundus_fusion_410_eyes | 0.902 |
| auc.papila_fundus_plus_clinical | 0.899 |
| auc.external_KEH_fundus_biomarkers_1544 | 0.894 |
| auc.external_KEH_F1_as_supplied | 0.348 |
| auc.external_KEH_F1_disc_crop_canvas | 0.801 |

**Packaged-vs-research parity**: `docs/pdf-source/parity.json` (n=6 images / volumes, file dated 2026-12-20)

| Metric | Value |
|---|---|
| n | 6 |
| fundus_raw.images | 6 |
| fundus_raw.F1_prob_max_abs_diff | 6.855e-07 |
| fundus_raw.F2_prob_max_abs_diff | 1.907e-06 |
| fundus_raw.F1_feature_min_cosine | 1 |
| fundus_raw.F2_feature_min_cosine | 1 |
| fundus_autocrop.images | 6 |
| fundus_autocrop.F1_prob_max_abs_diff | 6.855e-07 |
| fundus_autocrop.F2_prob_max_abs_diff | 1.907e-06 |
| fundus_autocrop.F1_feature_min_cosine | 1 |
| fundus_autocrop.F2_feature_min_cosine | 1 |
| fundus_biomarkers.vcdr.median_abs_diff | 0 |
| fundus_biomarkers.vcdr.max_abs_diff | 5.551e-17 |
| fundus_biomarkers.acdr.median_abs_diff | 0.0001544 |
| fundus_biomarkers.acdr.max_abs_diff | 0.0002373 |
| fundus_biomarkers.rdr.median_abs_diff | 5.551e-17 |
| fundus_biomarkers.rdr.max_abs_diff | 0.004082 |
| fundus_biomarkers.rim_I.median_abs_diff | 0.0002189 |
| fundus_biomarkers.rim_I.max_abs_diff | 0.0002849 |
| fundus_biomarkers.rim_S.median_abs_diff | 0.0002653 |
| fundus_biomarkers.rim_S.max_abs_diff | 0.0002849 |
| fundus_biomarkers.images | 6 |
| oct_rnfl.volumes | 6 |
| oct_rnfl.rnfl_global | 0.003215 |
| oct_rnfl.rnfl_S | 0.004685 |
| oct_rnfl.rnfl_I | 0.008016 |
| oct_rnfl.rnfl_N | 0.006783 |
| oct_rnfl.rnfl_T | 0.004593 |
| oct_rnfl.rnfl_SI_min | 0.004768 |
| oct_rnfl.SI_asym | 0.005577 |
| oct_retfound.volumes | 6 |
| oct_retfound.min_slice_cosine | 1 |
| oct_retfound.max_abs_diff | 0.01788 |
| oct_retfound.gru_prob_max_abs_diff | 7.176e-05 |
