---
doc: User Manual and Sample Tests
order: 3
title: GlaucoFuse
subtitle: How to use every feature, with real sample inputs and outputs
version: 1.0.5
date: 2026-12-23
author: K. Abhishek
status: success
---

# 1. What you can do with it
Upload a colour fundus photo, an OCT optic-nerve-head volume, clinical values, or any mix of them. GlaucoFuse returns the probability of glaucoma, how much each input counted, and the measurements behind the score. It is a research prototype, not a diagnostic device.

| Feature | What it does | Where | Status |
|---|---|---|---|
| Fundus photo analysis | Two deep encoders plus a disc/cup segmenter; reports CDRs, rim widths, ISNT rule and an outline overlay | "Colour fundus photo" box, then **Analyse** | working, verified 2026-12-21 |
| Optic-disc crop mode | Places a tight disc crop on a canvas so the encoders see it at the scale they were trained on | "Image type" → Optic-disc crop | working |
| OCT volume analysis | RETFound-OCT + Bi-GRU score and a predicted RNFL thickness map with sector values | "OCT volume, .npy" box | working |
| Clinical values | Age, sex, refraction, lens status, IOP, corneal thickness, axial length; empty fields are imputed | "Clinical values" section | working (fixed in 1.0.1) |
| Any combination | One gated model combines whatever is present | any of the above together | working; fundus + OCT shows a warning |
| Examples | Four ready inputs, single files credited to the public PAPILA and Maetschke datasets | "Examples" table | working |
| API | `/predict` and `/status` for scripts | "Use via API" link at the bottom of the page | working |

> [!LAYMAN]
> "You give it an eye photo, a scan, or the eye's numbers, whatever you have, and it tells you how likely glaucoma is and which measurements made it think so."

# 2. Getting started
| What | Link or command | Notes |
|---|---|---|
| Live app | <https://abhishek-1-gglacc-glaucofuse.hf.space/> | Public, no login. The first visit after 48 h idle wakes the Space |
| Space page | <https://huggingface.co/spaces/abhishek-1-gglacc/glaucofuse> | Logs and status |
| Local app | `GLAUCOFUSE_WEIGHTS=.weights/dist python gradio_app.py`, then <http://127.0.0.1:7860> | Weights download from the HF repo if `GLAUCOFUSE_WEIGHTS` is not set |
| API from Python | `Client("https://abhishek-1-gglacc-glaucofuse.hf.space/").predict(..., api_name="/predict")` | `pip install gradio_client` |

**Logins:** none.

![Home page](images/home.png)

# 3. Using each feature
## 3.1 Fundus photo
1. Drop a colour fundus photo (PNG or JPG, up to 15 MB) into "Colour fundus photo".
2. Leave "Image type" on **Full fundus photo** for a normal photo of the whole retina.
3. Press **Analyse**. After about 2 to 6 s you see the probability bar, a report with the branches used and their gate weights, the cup-to-disc measurements, and the disc (green) and cup (blue) outlines.

**Good to know:** upload the original file. Re-saving a photo as JPEG changes the F1 encoder's score noticeably (the PAPILA-286 sample: fused 0.75 as PNG, 0.41 after saving as JPEG quality 95), so avoid screenshots and re-compressed copies. Phone photos are turned upright using their EXIF tag, and 16-bit images are rescaled to 8-bit. Images over 40 megapixels, or with a side ratio above 3:1, are refused; images larger than 4,096 pixels are downscaled. Photos already in the SMDG format (square, field of view filling the frame) are used as they are. Raw camera photos are cropped to the circular field of view and masked automatically. Set "Eye" when you know it. On Auto the app tries to infer left or right from where the disc sits; when it cannot, the nasal and temporal rim values are imputed and the report says "unknown (rim N/T and ISNT imputed)". Example: the normal sample scores 0.064 with Eye = OD and 0.071 on Auto.

![Fundus result](images/result_fundus.png)

## 3.2 Optic-disc crop
Use this when the image is a tight crop around the optic disc (common in some public datasets and cameras). It puts the crop on a black canvas at half size. On the external KEH test this changed F1's AUC from 0.348 to 0.801.

## 3.3 OCT volume
1. Upload a `.npy` file holding a Cirrus-style optic-nerve-head cube: B-scans × depth × A-scans, ideally 64 × 128 × 64, 8-bit.
2. Press **Analyse**. It takes about 40 s on the CPU Space (64 B-scans through a ViT-L).
3. You get the OCT branch score, the predicted RNFL thickness map with the disc outline, and the global and sector RNFL values on the 3.46 mm circle.

**Good to know:** other shapes are accepted with a warning that results are less reliable. Exported vendor files must be converted to NumPy first.

![OCT result](images/result_oct.png)

## 3.4 Clinical values
1. Open "Clinical values (optional; leave a field empty if unknown)".
2. Type the values you know. Leave the rest empty: they are filled with the training medians and listed in the report as "imputed".
3. Sex and lens status start as "Unknown". Values outside a plausible range are refused with a message: age 1 to 110, sphere -30 to 30 D, cylinder -15 to 15 D, axis 0 to 180°, IOP 1 to 80 mmHg, corneal thickness 350 to 750 µm, axial length 15 to 35 mm.

**Good to know:** the values follow the PAPILA coding. IOP is pneumatic tonometry where available.

![Fundus plus clinical](images/result_clinical.png)

## 3.5 Combining inputs
Fill any boxes together. The report lists the branches used (for example `F1 + F2 + CLIN + FBM`) and the gate each received. Fundus and OCT together is allowed, but no training patient had both, so the app warns that this combination is untested.

# 4. Sample tests: real inputs and outputs
Cases T1 to T12 cover every feature, the edge cases and the error cases. `scripts/capture_gradio_samples.py` runs them over the Gradio API and writes the tables below. The results are not edited by hand. The sample inputs come from the training cohorts, so their scores are optimistic.

## 4.1 Local run
<!-- include: samples_local.md -->

## 4.2 Live deployment
<!-- include: samples_live.md -->

Local and live probabilities agree to within 1.8e-6.

# 5. More inputs to try
| Try this input | What you should see |
|---|---|
| A normal-eye fundus photo (Examples row 2) | "No glaucoma detected", probability about 0.06 |
| The same photo with "Optic-disc crop" | A higher but still low score (0.148): the mode is meant for real disc crops |
| Only age and IOP typed | A clinical-only score with the other eight values listed as imputed |
| A `.py` or `.txt` file as the OCT volume | "Invalid file type ... ['.npy']" |
| IOP typed as 0 | "IOP: 0 is outside the plausible range 1 to 80" |

# 6. Messages you may see
| Message | What it means | What to do |
|---|---|---|
| Provide at least one input: a fundus photo, an OCT volume or clinical values. | Nothing was uploaded or typed | Add a photo, a volume or a clinical value |
| The disc segmenter found no clear optic disc ... | The segmenter could not find a disc | Check that it is a colour fundus photo of reasonable quality |
| Optic disc size is outside the expected range ... | The disc is much larger or smaller than in training photos | For tight crops choose "Optic-disc crop" |
| Fundus and OCT were given together ... | No training patient had both | Read the per-branch scores as well as the fused one |
| OCT volume shape (...) differs from the training cohort (64, 128, 64) ... | The cube is not 64 × 128 × 64 | Use Cirrus ONH cubes where possible |
| n of 10 clinical values were missing and imputed with training medians. | Most of the record is missing | Treat the clinical branch as weak |
| The OCT volume must be 3D ... / contains NaN or infinite values. | The .npy file is not a usable volume | Export the cube as a 3D uint8 array |
| The fundus image has an implausible shape / is too large ... | Side ratio above 3:1, or over 40 megapixels | Upload the original fundus photo |
| Unsupported OCT volume shape / data type ... | Axes outside B-scans 8 to 256, depth and A-scans 8 to 1,024, or a non-numeric type | Export a 3D numeric cube, e.g. 64 × 128 × 64 uint8 |
| Rate limit reached (60 analyses per hour). Try again in n min. | Too many analyses from one address | Wait, or run it locally |
| The fundus image / OCT volume is larger than 15 / 64 MB. | Upload cap | Compress the photo or crop the volume |

# 7. Limits for users
- 60 analyses per hour per visitor; 2 run at a time and up to 32 wait in the queue.
- Fundus image up to 15 MB; OCT volume up to 64 MB.
- Academic and research use only, non-commercial (data and RETFound licences).
- The authors do not have permission to share data. This website gives access only to the inference front end, for academic and research use; it does not provide the datasets the models were trained on.

# 8. Troubleshooting and FAQ
**The page says the Space is starting.**
It slept after 48 h without visitors. It wakes on the visit; downloading and loading the weights takes about a minute.

**The OCT run looks stuck.**
It takes about 40 s on the free CPU. Watch the queue indicator above the result.

**Why is the score different from the paper's AUC?**
AUCs describe performance over a whole test set. A single probability is one eye's score.

# 9. Getting help
Open an issue at <https://github.com/abhishekji1/glaucofuse/issues>.
