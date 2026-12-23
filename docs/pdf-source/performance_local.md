Measured 2026-12-20 21:41 UTC against the **local** app at `http://127.0.0.1:7861`, from Windows 11 (8 CPUs, Python 3.14.5). Local figures exclude internet latency.

### Response times (pings)

| Endpoint | Requests | OK | First | p50 | p95 | p99 | Max |
|---|---|---|---|---|---|---|---|
| Home page `GET /` | 20 | 20 | 37.4 ms | 5.3 ms | 10.5 ms | 32.0 ms | 37.4 ms |
| Gradio config `GET /config` | 20 | 20 | 34.9 ms | 6.5 ms | 11.1 ms | 30.1 ms | 34.9 ms |

### Load capacity

Endpoint `/` (Home page), 15 s per step. A step passes when p95 is at most 1000 ms and at most 1% of requests fail.

| Concurrent users | Requests | Req/s | p50 | p95 | p99 | Errors | 429s | Result |
|---|---|---|---|---|---|---|---|---|
| 1 | 2,094 | 139.6 | 7.5 ms | 9.8 ms | 12.2 ms | 0.0% | 0 | Pass |
| 5 | 1,946 | 129.4 | 35.4 ms | 47.3 ms | 64.1 ms | 0.0% | 0 | Pass |
| 10 | 2,084 | 138.6 | 69.6 ms | 94.3 ms | 314 ms | 0.0% | 0 | Pass |
| 20 | 2,076 | 137.4 | 139 ms | 196 ms | 416 ms | 0.0% | 0 | Pass |

**Sustained:** 20 concurrent users at 137.4 requests per second, p95 196 ms. Every step passed; the limit is higher than the largest step.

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
