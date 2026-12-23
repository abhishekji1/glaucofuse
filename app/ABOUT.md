**What it is.** One gated-fusion network over six branches: two fundus encoders (F1 FLAIR ResNet-50 + Swin-T, 512-d; F2 InceptionV3 with channel, spatial and CBAM attention, 2048-d), an OCT branch (frozen RETFound-OCT ViT-L/16 CLS features of 64 B-scans into a Bi-GRU, 256-d), a clinical branch (LightGBM leaf embeddings + MLP, 64-d), nine fundus rim biomarkers from a two-stage U-Net disc/cup segmenter, and seven RNFL biomarkers from a 3D-to-2D thickness-map network (Vol2Map). Each branch has an availability flag and a learned placeholder, so any subset of inputs can be scored.

**Training data (unpaired cohorts).** SMDG-19 fundus hold-out pool (4,586 images, 15 sources), Maetschke Cirrus ONH OCT (1,110 volumes, 624 patients) and PAPILA clinical records (410 eyes, 205 patients). No patient has both fundus and OCT, so same-patient fundus + OCT fusion is untested.

**Cross-validated results reported in the manuscript (patient-grouped 10-fold, out-of-fold):**

| Input | AUC |
|---|---|
| Fundus (gated fusion, 4,487 images without copies) | 0.962 |
| Fundus, without single-class sources | 0.901 |
| OCT GRU alone (1,110 volumes) | 0.910 |
| OCT GRU + RNFL biomarkers (stacked) | 0.925 |
| PAPILA fundus fusion / + clinical (410 eyes) | 0.902 / 0.899 |
| External KEH, fundus biomarkers (1,544 images) | 0.894 |
| External KEH, F1 as supplied / disc-crop "canvas" fix | 0.348 / 0.801 |

The deployed weights are the full-data refit (`gated_grand_fulldata.pt`); the numbers above come from the cross-validated runs, not from this exact checkpoint. The fundus figures leave out 99 pool images that copy a development image; the refit used the whole pool.

**Limits.** Research prototype, not a medical device. Tight optic-disc crops from other cameras need the *Optic-disc crop* option (the external test showed that F1 fails on them as supplied). OCT input must be a Cirrus-style ONH cube (B-scans x depth x A-scans, e.g. 64 x 128 x 64). Clinical values follow the PAPILA coding; missing values are imputed with training medians. Sample inputs come from the training cohorts, so their scores are optimistic. F1 is sensitive to re-compression: saving the PAPILA-286 sample as JPEG (quality 95) lowers F1 from 0.67 to 0.39 and the fused score from 0.75 to 0.41, so upload original files (or PNG), not re-saved copies.

**Data and access.** The authors do not have permission to share data. This website gives access only to the inference front end, for academic and research use; it does not provide the datasets the models were trained on. The four example inputs are single files from the public PAPILA and Maetschke datasets, credited to their authors, and are there only to show how the app works.

**Sources and licences.** Fundus: SMDG-19 (Kiefer et al., Kaggle `deathtrooper/multichannel-glaucoma-benchmark-dataset`) and PAPILA (Kovalyk et al., Scientific Data 2022, figshare 14798004). OCT: Maetschke et al. 2019, Zenodo 1481223 (CC BY-NC 4.0). RETFound-OCT weights: Zhou et al., Nature 2023 (CC BY-NC 4.0). Because of these non-commercial terms, the model and this demo are for non-commercial academic and research use only.
