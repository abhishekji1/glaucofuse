Captured 2026-12-21 04:23 from `https://abhishek-1-gglacc-glaucoma-scan.hf.space/` (live); app status: {"status": "ok", "app_version": "1.0.1", "model": "grand fusion v2.3", "branches": ["F1", "F2", "OCT", "CLIN", "FBM", "OBM"], "gpu": false, "load_seconds": 8.5}.

| Test | Feature | Input | Result | Probability | Branches | Time (s) | Pass |
|---|---|---|---|---|---|---|---|
| T1 | Fundus photo only | fundus=fundus_glaucoma_PAPILA-286.png, eye=OS | Glaucoma suspected | 0.749 | F1+F2+FBM | 7.64 | yes |
| T2 | Fundus photo only | fundus=fundus_normal_PAPILA-239.png, eye=OD | No glaucoma detected | 0.064 | F1+F2+FBM | 5.6 | yes |
| T3 | Fundus + clinical | fundus=fundus_glaucoma_PAPILA-286.png, eye=OS + clinical record | Glaucoma suspected | 0.964 | F1+F2+CLIN+FBM | 5.94 | yes |
| T4 | Clinical values only |  + clinical record | No glaucoma detected | 0.073 | CLIN | 2.23 | yes |
| T5 | OCT volume | oct=oct_glaucoma_POAG-000171-2008-08-04-OD.npy, eye=OD | Glaucoma suspected | 0.981 | OCT+OBM | 39.29 | yes |
| T6 | OCT volume | oct=oct_normal_Normal-000002-2009-10-28-OD.npy, eye=OD | No glaucoma detected | 0.076 | OCT+OBM | 39.46 | yes |
| T7 | Edge case: fundus + OCT | fundus=fundus_glaucoma_PAPILA-286.png, oct=oct_glaucoma_POAG-000171-2008-08-04-OD.npy | Glaucoma suspected | 0.973 | F1+F2+OCT+FBM+OBM | 44.47 | yes |
| T7b | Edge case: raw camera photo | fundus=RET002OD.jpg, eye=OD | No glaucoma detected | 0.226 | F1+F2+FBM | 6.89 | yes |
| T8 | Edge case: disc-crop option | fundus=fundus_normal_PAPILA-239.png, itype=Optic-disc crop | No glaucoma detected | 0.148 | F1+F2+FBM | 5.76 | yes |
| T9 | Error case: empty request | (nothing) | AppError: Provide at least one input: a fundus photo, an OCT volume or clinical values. |  |  | 2.67 | yes |
| T10 | Error case: wrong OCT file | oct=http_smoke.py | AppError: Invalid file type. Please upload a file that is one of these formats: ['.npy'] |  |  | 3.51 | yes |
| T11 | Error case: implausible clinical value |  + clinical record | AppError: IOP: 0 is outside the plausible range 1 to 80. Leave it empty if unknown. |  |  | 2.38 | yes |
| T12 | Clinical values, partly filled |  + clinical record | Glaucoma suspected | 0.792 | CLIN | 2.46 | yes |

Biomarkers and warnings returned by each successful test:

- **T1** vCDR 0.680, area CDR 0.449, RDR 0.112, eye OS (given); gates F1 0.60, F2 0.48, FBM 0.25 (device CPU, model time 1.5 s)
- **T2** vCDR 0.451, area CDR 0.188, RDR 0.224, eye OD (given); gates F1 0.57, F2 0.54, FBM 0.27 (device CPU, model time 1.4 s)
- **T3** vCDR 0.680, area CDR 0.449, RDR 0.112, eye OS (given); gates F1 0.61, F2 0.45, CLIN 0.49, FBM 0.23 (device CPU, model time 1.4 s)
- **T4** gates CLIN 0.58 (device CPU, model time 0.0 s)
- **T5** RNFL global 58.6 um, S 76.9, I 52.6; gates OCT 0.56, OBM 0.38 (device CPU, model time 34.6 s)
- **T6** RNFL global 87.3 um, S 112.1, I 107.2; gates OCT 0.67, OBM 0.34 (device CPU, model time 34.8 s)
- **T7** vCDR 0.680, area CDR 0.449, RDR 0.112, eye OS (inferred from disc position); RNFL global 58.6 um, S 76.9, I 52.6; gates F1 0.57, F2 0.47, OCT 0.53, FBM 0.27, OBM 0.42; warnings: Fundus and OCT were given together. The model was trained on unpaired cohorts, so same-patient fundus + OCT fusion is untested (see the paper's limitations). (device CPU, model time 36.6 s)
- **T7b** vCDR 0.539, area CDR 0.287, RDR 0.190, eye OD (given); gates F1 0.59, F2 0.52, FBM 0.27 (device CPU, model time 1.7 s)
- **T8** vCDR 0.455, area CDR 0.199, RDR 0.219, eye None (unknown (rim N/T and ISNT imputed)); gates F1 0.57, F2 0.54, FBM 0.28 (device CPU, model time 1.3 s)
- **T12** gates CLIN 0.58; warnings: 8 of 10 clinical values were missing and imputed with training medians. (device CPU, model time 0.0 s)
