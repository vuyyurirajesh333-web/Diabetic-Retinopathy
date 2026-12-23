# Diabetic retinopathy (DR) screening: verified research notes

Compiled 23 Dec 2026. Numbers in [n] refer to the reference list at the end.

**How each fact was checked**
- **[P]** primary source opened (paper full text, guideline PDF, regulator document, data file or official page)
- **[A]** abstract read through the Europe PMC / PubMed record, full paper not opened
- **[S]** a secondary source was opened, not the original
- **[snippet only]** seen only in a search result; confirm before citing

---

## 1. Datasets

### Summary table

| Dataset | Size | Labels | Licence / terms | Download size |
|---|---|---|---|---|
| APTOS 2019 | 3,662 labelled train; 1,928 test (labels hidden) | ICDR 0-4 | Kaggle competition rules, text not readable | 10.21 GB (torrent mirror) |
| EyePACS / Kaggle 2015 | 35,126 train + 53,576 test = 88,702 | ICDR 0-4, single grade | Kaggle competition rules, text not readable | 89.15 GiB prepared by TFDS |
| Messidor-2 images | 1,748 images, 874 examinations | none from ADCIS | research/education only, no redistribution | not stated |
| Messidor-2 Google grades | 1,748 rows | DR 0-4, referable DME, gradable | CC0 | 48 KB CSV |
| IDRiD A | 81 images | MA, HE, EX, SE, optic disc masks | CC BY 4.0 | 557.25 MB |
| IDRiD B | 516 (413/103) | DR 0-4, DME risk 0-2 | CC BY 4.0 | 202.57 MB |
| IDRiD C | 516 (413/103) | disc and fovea centres | CC BY 4.0 | 202.67 MB |
| DDR | 13,673 graded; 757 with lesion labels | DR 0-4 + ungradable; 4 lesions | CC BY-NC-SA 4.0 | 10-part zip, size not stated |
| FGADR | 2,842 described; only 1,842 released | 6 lesion masks + grade | signed agreement, non-commercial | not stated |
| DeepDRiD | 2,000 regular + 256 ultra-widefield | DR grade + quality | CC BY-SA 4.0 | not stated |
| EyeQ | 28,792 (subset of EyePACS) | Good / Usable / Reject | CC BY-NC-SA 4.0 | labels only; images from Kaggle |
| DRIVE | 40 (20/20) | vessel masks | not found | not stated |
| FIVES | 800 | vessel masks + quality | licence field blank | 1.76 GB |
| MAPLES-DR | 198 Messidor images | 10 structures/lesions, DR, ME | not checked | not checked |

### Messidor-2 plus Google adjudicated grades (best external test option)
- **Grades page:** https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades . Files: `messidor_data.csv` (48,083 bytes) and `messidor_readme.txt`. Licence CC0. [P] [1]
- **Exact header [P, file opened]:** `image_id,adjudicated_dr_grade,adjudicated_dme,adjudicated_gradable`
- **Encoding, from the readme [P]:**
  - `adjudicated_dr_grade`: 0 none, 1 mild, 2 moderate, 3 severe, 4 PDR
  - `adjudicated_dme`: referable DME, defined by hard exudates within 1 disc diameter; 0/1
  - `adjudicated_gradable`: 0/1. DR and DME are blank when ungradable
- **Counts I computed from the CSV [P]:** 1,748 unique rows; 1,744 gradable, 4 ungradable.
  - Grades 0/1/2/3/4 = 1017 / 270 / 347 / 75 / 35
  - DME positive = 151
  - Referable (grade >= 2) = 457 (26.2% of gradable); grade >= 2 or DME = 465
  - File names: 1,058 `.png` and 690 `.jpg`, matching the ADCIS split below
- **Images:** https://www.adcis.net/en/third-party/messidor2/ . Fill in the request form (name, email, organisation, country, use) and accept the licence; a download link valid for 7 days is emailed. 1,058 PNG (Messidor-Original) + 690 JPG (Extension). ADCIS supplies no DR ground truth, only a pairing spreadsheet. [P] [2]
- The user must submit that form personally. Avoid unofficial re-uploads: the ADCIS terms forbid redistribution.
- Two eyes per patient: compute confidence intervals by patient, using the pairing spreadsheet.
- Messidor-2 is reported to contain some duplicates under different names. [snippet only, MAPLES-DR paper, 14]

### IDRiD
- **Page:** https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid . Free IEEE login needed. Archives: `A. Segmentation.zip`, `B. Disease Grading.zip`, `C. Localization.zip`. CC BY 4.0. [P] [3]
- **Are part B and part C the same images? Yes, at dataset level.** The challenge paper says two experts graded the full set of 516 images and that disc and fovea centres are marked for all 516. [P] [4, 5] I did not hash the files, so confirm file by file (names and hashes) before relying on it.
- **Part B label CSVs.** The data descriptor calls them `IDRiD_Disease_Grading_TrainingLabels.CSV` and `..._TestingLabels.CSV`, with columns Image No, DR Grade, Risk of DME. [P] [4]
  - The names and headers inside the zip may differ slightly (spaces, "a."/"b." prefixes, trailing spaces). I could not open the zip, so read the header programmatically and strip whitespace.
- **DR grade counts 0-4 [P] [5]:** train 134 / 20 / 136 / 74 / 49; test 34 / 5 / 32 / 19 / 13. The test set has only 5 mild images, so per-class results are very noisy.
- **DME risk counts 0-2 [P] [5]:** train 177 / 41 / 195; test 45 / 10 / 48.
- **DME label meaning [P] [5]:** 0 = no exudates; 1 = exudates outside 1 disc diameter of the macula centre; 2 = exudates within it. This is a surrogate for macular oedema, not OCT-confirmed oedema.
- **Pixel masks, train/test images [P] [5]:** MA 54/27, HE 53/27, SE 26/14, EX 54/27.
- **Camera [P] [4]:** Kowa VX-10 alpha, 50 degrees, 4288 x 2848, dilated pupils.
- **Leakage warning:** if part C (disc/fovea) images were used in training, the part B copies are not unseen images. Keep the official 103-image test split away from all training stages.

### APTOS 2019
- Page: https://www.kaggle.com/competitions/aptos2019-blindness-detection
- 3,662 training images, grades 0-4 = 1805 / 370 / 999 / 193 / 295; 1,928 test images. [snippet only, several papers agree] Check against your own `train.csv`.
- Size 10.21 GB on a torrent mirror (train 8.60, test 1.61). [S] [6]
- Images vary in clinic, camera and date. [P] [7]
- Duplicate and label-noise evidence is in section 5.

### EyePACS / Kaggle 2015
- Page: https://www.kaggle.com/c/diabetic-retinopathy-detection/data
- The test set is commonly split into 10,906 validation + 42,670 test images. [P] [8, 9] 88,702 total. [P] [7]
- TensorFlow Datasets lists 89.15 GiB at original resolution, with a ~1-megapixel version at 3.96 GiB. [P] [8] TFDS still needs the manual Kaggle download.
- One grade per image. Voets et al. suggest this as one possible reason they could not reproduce Google's results. [A] [20]

### Others
- **DDR:** https://github.com/nkicsl/DDR-dataset . CC BY-NC-SA 4.0; Google Drive and Baidu links; 10 zip chunks to concatenate. [P] [10] Size (13,673, six classes including ungradable; 757 lesion-annotated) is [snippet only]. Mirrors that claim CC BY 4.0 contradict the official repository.
- **FGADR:** https://csyizhou.github.io/FGADR/ . Only the Seg-set (1,842) is released. Six lesions: MA, HE, hard and soft exudates, IRMA, neovascularisation. Signed agreement by email. [P] [11] Seg-set grades 0-4 = 101 / 212 / 595 / 647 / 287. [P] [12]
- **DeepDRiD:** https://github.com/deepdrdoc/DeepDRiD . CC BY-SA 4.0. [P] 2,000 regular images from 500 patients + 256 ultra-widefield from 128 patients, with grade and quality labels. [A] [13]
- **EyeQ:** https://github.com/HzFu/EyeQ . `Label_EyeQ_train.csv`, `Label_EyeQ_test.csv`. Most direct public source for a gradability model. [P] [15]
- **DRIVE:** https://drive.grand-challenge.org/ . 40 images, Canon CR5, 45 degrees, 20 train / 20 test. [P] 33 of 40 show no DR. [P] [16]
- **FIVES:** https://doi.org/10.6084/m9.figshare.19688169 . 800 images with vessel masks and image-quality ratings. [A] [17] One .rar of 1,764,974,308 bytes; the figshare API returned no licence value. [P]
- **MAPLES-DR:** 198 Messidor images with 10 anatomical and lesion masks plus DR/ME grades. [A] [14] Possible external lesion test; exclude overlap if Messidor is used elsewhere.

---

## 2. Published performance

### DR classification

| Study | Test data | Result |
|---|---|---|
| Gulshan 2016 [A] [18] | EyePACS-1, 9,963 images | AUC 0.991; high-specificity point 90.3% sens / 98.1% spec; high-sensitivity point 97.5% / 93.4% |
| Gulshan 2016 [A] [18] | Messidor-2, 1,748 images | AUC 0.990; 87.0% / 98.5%; or 96.1% / 93.9% |
| Krause 2018 [A] [19] | adjudicated reference | moderate or worse: 97.1% / 92.3%, AUC 0.986; kappa 0.84 |
| Voets 2019 reproduction [A] [20] | public data | AUC 0.951 on Kaggle EyePACS, **0.853 on Messidor-2** |
| Ting 2017 [A] [21] | 71,896 images, Singapore | referable: AUC 0.936, 90.5% / 91.6%; vision-threatening: AUC 0.958, 100% / 91.1%; 10 external sets AUC 0.889-0.983 |
| Abramoff 2018, IDx-DR [A] [22] | 900 enrolled, primary care | 87.2% / 90.7%, imageability 96.1% |
| Ipp 2021, EyeArt [A] [23] | 893 patients | more than mild: 95.5% / 85.0%; vision-threatening: 95.1% / 89.0%; imageability 87.4% undilated, 97.4% dilate-if-needed |
| RETFound 2023 [P] [24] | internal tests | AUROC: APTOS 0.943, IDRiD 0.822, Messidor-2 0.884 |

- **APTOS 2019 winner:** quadratic kappa 0.936 on the private leaderboard. Methods: external 2015 data, L1 loss, generalised-mean pooling, extra augmentation, ensemble over different input sizes. Its single Inception-ResNet-v2 scored 0.927. [S, arXiv paper citing the winner's post] [7]
- A kappa from a random split of APTOS training images is **not** comparable with 0.936 on the hidden test set.
- **Krause:** the majority vote of ophthalmologists had only 83.8% sensitivity against adjudication, so reference-standard quality limits measured performance. [A] [19]
- Note: Gulshan's Messidor-2 results use Google's 2016 majority grades, not the adjudicated CSV. Prevalence also differs (14.6% there, against 26.2% for grade >= 2 in the CSV).

### Lesions and vessels
- **IDRiD challenge, best AUPR per lesion [P] [5]:** MA 0.5017 (iFLYTEK), HE 0.6804 (VRT), SE 0.6995 (VRT), EX 0.8850 (PATech). Evaluated on the 27 test images.
- **IDRiD challenge, joint DR + DME grading:** best accuracy 0.6311. [P] [5]
- **DRIVE [P] [16]:** Little W-Net AUC 98.10 +/- 0.04, Dice 82.79 +/- 0.11 (5 runs). Several earlier methods in the same table have Dice of about 79-83. The authors say cross-dataset segmentation is far from solved.

### Real-world and external drops
- **Lee 2021 [A] [25]:** seven algorithms, 311,604 images, 23,724 US veterans. Sensitivity 50.98-85.90%; NPV 82.72-93.69%. Most did no better than human graders.
- **Beede 2020, Thailand:** 11 clinics; more than a fifth of images were rejected for quality, and slow uploads caused delays. [S, MIT Technology Review] [26, 27] The often-quoted "21% of 1,838 images" was not verified.
- **Ruamviboonsuk 2022, Thailand [A] [28]:** prospective, 7,651 patients analysed. Vision-threatening DR: 91.4% sens / 95.4% spec, compared with 84.8% / 95.5% for specialist over-readers. A well-managed deployment can work.
- **Engin 2026 [A] [29]:** trained on DDR + IDRiD + Messidor; best AUC 0.985 internally, 0.913 on Turkish clinical data.
- **Hasan 2026 [A] [30]:** models trained on APTOS and calibrated with conformal prediction lost coverage on IDRiD and Messidor-2. Directly relevant to this project (see section 5).

---

## 3. Clinical

### ICDR scale [P, ICO table] [31]; original consensus paper [A] [32]

| Grade | Findings |
|---|---|
| 0 No apparent DR | no abnormalities |
| 1 Mild NPDR | microaneurysms only |
| 2 Moderate NPDR | more than microaneurysms, less than severe |
| 3 Severe NPDR | any one of the 4-2-1 features, no PDR signs |
| 4 PDR | neovascularisation and/or vitreous/pre-retinal haemorrhage |

- **4-2-1 rule:** haemorrhages in all **4** quadrants (ICDR: more than 20 in each), definite venous beading in **2** or more, prominent IRMA in **1** or more. The AAO glossary uses ETDRS standard photographs 2A, 6A and 8A for these. [P] [31, 33]
- The IDRiD masks do not include venous beading, IRMA or neovascularisation, so an IDRiD-trained lesion model cannot verify grade 3 or 4. The IDRiD organisers name IRMA and venous beading as gaps for grading. [P] [5]
- **Referable DR:** usually moderate NPDR or worse, and/or referable macular oedema (Gulshan). [A] [18] FDA trials use "more than mild DR": ETDRS level 35 or higher and/or DME. [A] [22]

### Diabetic macular oedema (DME)
- DME is retinal thickening and can occur at any DR grade. Assessment needs a three-dimensional view; hard exudates are only a sign of current or past oedema. OCT is the most sensitive method. [P] [31]
- On flat colour photographs, retina specialists had 82-85% sensitivity but only 45-50% specificity for centre-involved DME. [A] [34]
- IDx-DR flagged 16 of 19 participants with OCT centre-involved DME (84%). [P] [35]
- In England, only about 20% of screen-positive maculopathy referrals were believed to need treatment. [P] [36]
- **Reporting implication:** call an exudate-based output "possible macular involvement, OCT needed", not "DME detected".

### Follow-up and referral timing (no macular oedema unless stated)

| Grade | ICO 2017, high resource [P] [31] | ICO 2017, low/intermediate resource [P] [31] | AAO PPP 2024 [P] [33] |
|---|---|---|---|
| None | 1-2 years | 1-2 years | 12 months |
| Mild | 6-12 months | 1-2 years | 12 months |
| Moderate | 3-6 months, refer | 6-12 months, refer | 6-12 months |
| Severe | < 3 months, refer | < 3 months, refer | 3-4 months |
| PDR | < 1 month, refer | < 1 month, refer | non-high-risk 3-4; high-risk 2-4 months, PRP recommended |
| Non-centre DME | 3 months, refer | 3 months; refer if laser available | 3-6 (mild/moderate), 2-4 (severe/PDR) |
| Centre DME | 1 month, refer | 1 month, refer | 1 month |

- The ICO applies its table where diabetes is controlled. AAO intervals are ophthalmic follow-up, not time from screening to referral. AAO also allows shorter intervals if signs approach severe NPDR.
- **Trap:** summaries quoting AAO as "every 3-12 months" and "every 1-3 months" are taking the **pregnancy** row. [P] [33]
- The current AAO edition was approved 13 Sept 2024 and published in Ophthalmology in 2025. The 2019 edition said 2-4 months for severe NPDR in its text, and that sentence remains in the 2024 text.
- **ADA:** the latest edition is **2027**, released December 2026. [A, record only] [37]
  - 2026 text [P] [38]: type 1, first dilated exam 5 years after onset; type 2, at diagnosis; every 1-2 years if no retinopathy and glycaemia in goal; at least yearly if any DR; FDA-approved AI is an appropriate screening strategy if there is a referral pathway.
  - 2027 change: recommendation 12.5b now says every 2 years may be appropriate for non-pregnant people without retinopathy and in goal range. [snippet only] [39]

### England NHS Diabetic Eye Screening Programme
- **Grading page updated 4 Dec 2025 [P] [40]. R2 is now split:**
  - **R2H** (higher risk, follows 4-2-1) goes to hospital eye services
  - **R2L** (lower risk, e.g. 8 or more blot haemorrhages, beading in 1 quadrant, lesser IRMA) goes to digital surveillance first
- **R0** none; **R1** background; **R3A** active proliferative, urgent referral (also when in doubt); **R3S** stable treated, digital surveillance.
- **M1 [P] [41]:** exudate within 1 disc diameter (DD) of the fovea; or an exudate group of at least half a disc area within the macula; or MA/haemorrhage within 1 DD only if best acuity is 6/12 or worse. **M0** = no M1 features.
- R grades do not map one-to-one to ICDR. Mild plus much of moderate falls in R1, so do not equate R2 with ICDR grade 2. (My reading of the definitions.)
- **Timing standards from 1 Oct 2024 [P] [42]:**
  - Urgent (R3A): referral sent within 2 weeks of screening; first consultation within 6 weeks
  - Routine (R2, M1): referral within 3 weeks; consultation within 13 weeks
- Acceptable / achievable levels (older standards, 2017 review) [P] [36]: urgent consultation in 6 weeks 80% / 95%; routine in 13 weeks 70% / 95%. Current thresholds are images on the page and were not read.
- Screening interval: 24 months after two consecutive negative screens, otherwise 12 months. [P] [43]

### Performance targets
- **UK 80% sensitivity / 95% specificity:** the "Exeter standard" of the British Diabetic Association (1995 meeting; 1997 report "Retinal photography screening for diabetic eye disease"). The original report was not found online. Citable review: Scanlon 2019. [snippet only] [44]
  - Scanlon 2017 misprints it as a "minimum specificity of 80% and a specificity of 95%". [P] [36] Cite the 2019 paper instead.
- **FDA IDx-DR:** thresholds 85.0% sensitivity and 82.5% specificity. [P] [35] The trial paper calls them pre-specified superiority endpoints. [A] [22]
  - Two valid sets of results: observed 87.4% / 89.5% (173/198 and 556/621) and enrichment-corrected 87.2% / 90.7%. State which you quote.
  - Worst case, counting participants without a completed reference grading as diseased: sensitivity 80.7%. [P] [35]

### Image requirements
- England: two-field dilated photography (macula and disc centred). A UK study found poor-quality images in 19.7% (one field, undilated) against 3.7% (two field, dilated). [P] [36]
- IDx-DR: two 45-degree images per eye, disc and macula centred, on the Topcon NW400. Camera [P] [35]; fields [S, EyeWiki] [45].
- Single-image prototypes see only part of the retina, so peripheral lesions can be missed.

---

## 4. Regulation and reporting

### FDA
- IDx-DR: De Novo DEN180001, April 2018, class II, created 21 CFR 886.1100. [P] [35] Now sold as LumineticsCore.
- AAO lists three autonomous systems: LumineticsCore (2018), EyeArt (2020), AEYE-DS (2022). [P] [33]
- AEYE-DS handheld version (Optomed Aurora), K240058, April 2024: sensitivity / specificity 92% / 94% (study 1) and 93% / 89% (study 2, fundus reference; 90% / 89% against the multi-modality reference). [P for figures, snippet for date] [46]
- A fourth: iPredict-DR (iHealthscreen), K253704, cleared 2 July 2026. [P] [47] I did not obtain a complete device list, so do not write "only four".

### EU
- MDR Rule 11: diagnostic decision software is at least class IIa; IIb if errors could cause serious deterioration or surgery; III if death or irreversible deterioration. [P, MDCG 2019-11 rev.1, June 2025] [48]
- A 2026 review lists 13 CE-certified DR systems, mostly class IIa or IIb (IDx-DR IIa, EyeArt IIb, RetCAD IIa, LuxIA IIb). [P] [49]
- A Commission proposal (COM(2025) 1023) would revise Rule 11; I found no evidence of adoption. [snippet only]

### India (CDSCO)
- Final guidance on medical device software, CDSCO/MD/GD/MDSW/01/2026, July 2026. [P for content, snippet for date] [50]
- Classes A-D by intended use. Standalone software table: "treatment or diagnosis" is D / C / B for critical / serious / non-serious conditions; "drive clinical management" (includes triage and early signs) is C / B / A. [P]
- The document does not name DR. By that table a DR tool would plausibly be B or C (my inference).

### Reporting checklists
- **CLAIM 2024 update** (imaging AI) [51], **TRIPOD+AI** (prediction models, 2024) [52], **STARD-AI** (diagnostic accuracy, 2025; 18 new or modified items on top of STARD 2015) [53]. [A]
- For this project: CLAIM as the main checklist, with STARD-AI for the external test.

---

## 5. Technique

### Input resolution
- **Huang 2022, ResNet-50 on EyePACS, test kappa [P] [9]:** 128 px 0.639; 256 px 0.744; **512 px 0.803**; 768 px 0.814; 1024 px 0.816.
- **Sahlsten 2019, 5-class kappa [P] [54]:** 256 px 0.772; 299 px 0.834; 512 px 0.894; 1024 px 0.915; 2095 px 0.910.
- **Krause:** AUC gains became marginal beyond about 450 px. [P, arXiv version] [19]
- **Takeaway:** move to 512 px if below it. Going beyond 768 px brings little for grading, but lesion segmentation needs high-resolution patches because microaneurysms are tiny.
- Heavy compression hurts: performance fell when image files dropped below 250 KB. [A] [55]

### Loss and head
- **Same Huang study, test kappa [P] [9]:** MSE 0.8235, smooth L1 0.8117, focal 0.8059, cross-entropy 0.8032, kappa loss 0.7775, MAE 0.7679.
- MSE cut PDR images predicted as normal from 7.9% to 1.0%. It suits an ordinal task and removes the most dangerous errors.
- Resampling for class balance **hurt** on EyePACS; using both eyes helped. [P] [9] Test this locally, because APTOS is much smaller.
- Tune grade cut-offs on validation data only, never on the test set.

### Ensembling and test-time augmentation (TTA)
- The APTOS winner went from 0.927 (single model) to 0.936 (ensemble), a modest gain. [S] [7]
- TTA helped segmentation in a microscopy study. [A] [56] I found no DR-specific source quantifying TTA; report your own ablation.

### Duplicates and label noise in APTOS
- **Best citation: Begenilmis et al. 2026 [P] [57]:** 84 groups of exact duplicates inside the APTOS training split and 45 copies shared between its training and evaluation splits (of the version they used). They excluded 142 of 3,662 images. They removed whole groups when labels conflicted.
- APTOS has no patient identifiers, so patient-level separation cannot be proven even after cleaning. [P] [57]
- One model card says duplicates have conflicting grades 29% of the time. [S, informal, method unverified] [58] Do not cite it as established; compute the figure yourself.
- **Action:** hash all images (exact + perceptual), group duplicates before splitting, drop or relabel conflicts, then report results before and after.

### Calibration
- Temperature scaling is a single-parameter post-processing step that was surprisingly effective for modern networks. [A] [59] Fit it on validation data.
- Calibration learnt on APTOS does not carry over to other datasets (next item), so report calibration error on external data too.

### Uncertainty and referral
- **Leibig 2017 [A] [60]:** dropout uncertainty on DR images; sending the 0-20% most uncertain cases for review allowed 85% sensitivity / 80% specificity to be exceeded.
- **Hasan 2026 [A] [30]:** trained on APTOS, tested on IDRiD and Messidor-2.
  - Coverage was near nominal internally but dropped externally, worst for severe DR on IDRiD.
  - Ordinal sets raised grade-3 coverage from 0.750 to 0.945 (ResNet-50, 95% target).
  - On Messidor-2, ordinal coverage was only 0.676 and 0.741 at the 90% and 95% targets.
  - So do not claim a coverage guarantee outside the calibration population.
- **Ahamed 2025 [A] [61]:** Mixup and CutMix improved conformal results on DDR; CLAHE harmed certainty.

### Grad-CAM limits
- **Van Craenendonck 2020 [A] [62]:** ten heatmap methods scored against IDRiD lesion masks. Consistency was 0.21-0.51 on a 0-1 scale (Grad-CAM with VGG16 best, 0.51), with considerable disagreement with expert annotations. Grad-CAM was not the best method for microaneurysms.
- **Arun 2021 [A] [63]:** all eight saliency methods failed at least one trust test; use segmentation or detection when localisation matters.
- **Action:** show lesion masks as the main evidence, label Grad-CAM as "model attention, not lesion location", and report overlap with IDRiD masks.

---

## 6. Suggested improvements, in priority order
1. De-duplicate APTOS and rebuild the splits, then rerun the baseline.
2. External test on Messidor-2 with the Google grades (457 referable of 1,744) and on the IDRiD part B official test split, provided no part C training overlap.
3. Report the referable-DR operating point (sensitivity, specificity, 95% CI) next to kappa, compared with 80/95 (UK) and 85/82.5 (FDA).
4. 512 px input with an MSE or other ordinal head; keep cross-entropy as the ablation.
5. Add a quality gate trained on EyeQ and report the ungradable rate.
6. Temperature scaling plus an "uncertain, refer" option, checked on external data.
7. Pretrain on EyePACS 2015 if storage allows (use a reduced-resolution copy).
8. State limits: no OCT, no IRMA/venous beading/neovascularisation detection, single field, not a medical device.

## 7. Not verified or not found
- Kaggle rules text for APTOS 2019 and EyePACS 2015 (pages did not render). Read both while logged in before redistributing data or weights.
- DRIVE licence; FIVES licence; stated download sizes for Messidor-2, DDR, FGADR, DeepDRiD, DRIVE.
- Exact file names and headers inside IDRiD `B. Disease Grading.zip`.
- DDR image counts from the original paper; APTOS class counts from Kaggle itself.
- Beede 2020 full text, including "21% of 1,838".
- The 1997 BDA report itself.
- ADA 2027 section 12 full text.
- Current NHS acceptable/achievable thresholds.
- Status of the EU Rule 11 revision and AI Act dates for medical devices.

---

## References
1. Google Brain. MESSIDOR-2 DR Grades. Kaggle, 2018. https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades
2. ADCIS. Messidor-2. https://www.adcis.net/en/third-party/messidor2/ (its readme also asks users to cite Decenciere et al., 2014)
3. Porwal P, et al. Indian Diabetic Retinopathy Image Dataset (IDRiD). IEEE DataPort, 2018. https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid
4. Porwal P, et al. IDRiD: a database for diabetic retinopathy screening research. Data 2018;3(3):25. https://www.mdpi.com/2306-5729/3/3/25
5. Porwal P, et al. IDRiD: Diabetic Retinopathy - Segmentation and Grading Challenge. Med Image Anal 2020. https://doi.org/10.1016/j.media.2019.101561 (accepted manuscript read: https://dea.lib.unideb.hu/dea/bitstream/2437/274207/1/FILE_UP_1_MEDIA-D-19-00049R1_rev1.pdf)
6. Academic Torrents. APTOS 2019 mirror (size only). https://academictorrents.com/details/d8653db45e7f111dc2c1b595bdac7ccf695efcfd
7. Fang A, Kornblith S, Schmidt L. Does progress on ImageNet transfer to real-world datasets? arXiv:2301.04644, 2023. https://arxiv.org/abs/2301.04644
8. TensorFlow Datasets. diabetic_retinopathy_detection. https://www.tensorflow.org/datasets/catalog/diabetic_retinopathy_detection
9. Huang Y, Lin L, Cheng P, Lyu J, Tam R, Tang X. Identifying the key components in ResNet-50 for diabetic retinopathy grading from fundus images. arXiv:2110.14160, 2022. https://arxiv.org/abs/2110.14160
10. DDR dataset repository. https://github.com/nkicsl/DDR-dataset . Paper: Li T, et al. Diagnostic assessment of deep learning algorithms for diabetic retinopathy screening. Inf Sci 2019;501:511-522. https://doi.org/10.1016/j.ins.2019.06.011
11. FGADR project page. https://csyizhou.github.io/FGADR/
12. Zhou Y, Wang B, Huang L, Cui S, Shao L. A benchmark for studying diabetic retinopathy: segmentation, grading, and transferability. IEEE Trans Med Imaging 2021. https://arxiv.org/abs/2008.09772
13. Liu R, et al. DeepDRiD: Diabetic Retinopathy-Grading and Image Quality Estimation Challenge. Patterns 2022. https://doi.org/10.1016/j.patter.2022.100512
14. Lepetit-Aimon G, et al. MAPLES-DR. Sci Data 2024. https://doi.org/10.1038/s41597-024-03739-6
15. Fu H, et al. Evaluation of retinal image quality assessment networks in different color-spaces (EyeQ). 2019. https://arxiv.org/abs/1907.05345 ; https://github.com/HzFu/EyeQ
16. Galdran A, et al. State-of-the-art retinal vessel segmentation with minimalistic models. Sci Rep 2022. https://doi.org/10.1038/s41598-022-09675-y . DRIVE original: Staal J, et al. IEEE Trans Med Imaging 2004. https://doi.org/10.1109/tmi.2004.825627
17. Jin K, et al. FIVES: a fundus image dataset for AI-based vessel segmentation. Sci Data 2022. https://doi.org/10.1038/s41597-022-01564-3
18. Gulshan V, et al. Development and validation of a deep learning algorithm for detection of diabetic retinopathy in retinal fundus photographs. JAMA 2016. https://doi.org/10.1001/jama.2016.17216
19. Krause J, et al. Grader variability and the importance of reference standards for evaluating machine learning models for diabetic retinopathy. Ophthalmology 2018. https://doi.org/10.1016/j.ophtha.2018.01.034 ; https://arxiv.org/abs/1710.01711
20. Voets M, Mollersen K, Bongo LA. Reproduction study using public data. PLoS One 2019. https://doi.org/10.1371/journal.pone.0217541
21. Ting DSW, et al. Development and validation of a deep learning system for diabetic retinopathy and related eye diseases. JAMA 2017. https://doi.org/10.1001/jama.2017.18152
22. Abramoff MD, et al. Pivotal trial of an autonomous AI-based diagnostic system. NPJ Digit Med 2018. https://doi.org/10.1038/s41746-018-0040-6
23. Ipp E, et al. Pivotal evaluation of an AI system for autonomous detection of referrable and vision-threatening DR. JAMA Netw Open 2021. https://doi.org/10.1001/jamanetworkopen.2021.34254
24. Zhou Y, et al. A foundation model for generalizable disease detection from retinal images (RETFound). Nature 2023. https://doi.org/10.1038/s41586-023-06555-x
25. Lee AY, et al. Multicenter, head-to-head, real-world validation study of seven automated AI DR screening systems. Diabetes Care 2021. https://doi.org/10.2337/dc20-1877
26. Beede E, et al. A human-centered evaluation of a deep learning system deployed in clinics. CHI 2020. https://doi.org/10.1145/3313831.3376718
27. Heaven WD. MIT Technology Review, 27 April 2020. https://www.technologyreview.com/2020/04/27/1000658/google-medical-ai-accurate-lab-real-life-clinic-covid-diabetes-retina-disease/
28. Ruamviboonsuk P, et al. Real-time DR screening by deep learning in a multisite national screening programme. Lancet Digit Health 2022. https://doi.org/10.1016/S2589-7500(22)00017-6
29. Engin CD, et al. Generalizability of deep learning models for referable DR detection. Retina 2026. https://doi.org/10.1097/iae.0000000000004924
30. Hasan U, Nayeem MA, Alghamdi TG. Uncertainty-aware AI-assisted DR grading with ordinal conformal prediction. Diagnostics 2026. https://doi.org/10.3390/diagnostics16162645
31. International Council of Ophthalmology. ICO Guidelines for Diabetic Eye Care, updated 2017. Copy read: https://medbox.org/dl/5e42b0797c1a042826205ae2 . Summary paper: Wong TY, et al. Ophthalmology 2018. https://doi.org/10.1016/j.ophtha.2018.04.007
32. Wilkinson CP, et al. Proposed international clinical DR and DME severity scales. Ophthalmology 2003. https://doi.org/10.1016/S0161-6420(03)00475-5
33. Lim JI, et al. Diabetic Retinopathy Preferred Practice Pattern (2024). Ophthalmology 2025. https://doi.org/10.1016/j.ophtha.2024.12.020 ; PDF: https://www.aao.org/Assets/6ebd5485-155e-4bb3-85f9-bf999b10fe0f/638754856216130000/diabetic-retinopathy-ppp-pdf
34. Varadarajan AV, et al. Predicting OCT-derived DME grades from fundus photographs using deep learning. Nat Commun 2020. https://doi.org/10.1038/s41467-019-13922-8
35. FDA. De Novo decision summary DEN180001 (IDx-DR). https://www.accessdata.fda.gov/cdrh_docs/reviews/DEN180001.pdf
36. Scanlon PH. The English National Screening Programme for diabetic retinopathy 2003-2016. Acta Diabetol 2017. https://doi.org/10.1007/s00592-017-0974-1
37. ADA Professional Practice Committee. 12. Retinopathy, Neuropathy, and Foot Care: Standards of Care in Diabetes-2027. Diabetes Care 2027. https://doi.org/10.2337/dc27-S012
38. ADA. 12. Retinopathy, Neuropathy, and Foot Care: Standards of Care in Diabetes-2026. Diabetes Care 2026. https://pmc.ncbi.nlm.nih.gov/articles/PMC12690168 (copy read: https://aotinc.net/wp-content/uploads/2026/02/Retinopathy-Neuropathy-and-Foot-Care-Standards-of-Care-in-Diabetes-2026.pdf)
39. ADA. Summary of Revisions: Standards of Care in Diabetes-2027. https://diabetesjournals.org/care/article/50/Supplement_1/S6/173035/Summary-of-Revisions-Standards-of-Care-in-Diabetes
40. NHS England. Diabetic Eye Screening Programme: grading definitions for referable disease, updated 4 Dec 2025. https://www.gov.uk/government/publications/diabetic-eye-screening-retinal-image-grading-criteria/nhs-diabetic-eye-screening-programme-grading-definitions-for-referable-disease-start-date-october-01
41. NHS England. Features based grading outcomes guidance. https://www.gov.uk/government/publications/diabetic-eye-screening-retinal-image-grading-criteria/features-based-grading-outcomes-guidance
42. NHS England. Diabetic eye screening pathway standards from 1 October 2024. https://www.gov.uk/government/publications/diabetic-eye-screening-programme-standards/nhs-diabetic-eye-screening-pathway-standards-from-1st-october-2024-public-facing-guidance-information
43. NHS England. Patient grading, referral, surveillance, 25 July 2023. https://assets.publishing.service.gov.uk/media/65046832fc63f60014957368/20230725_Diabetic_eye_screening_pathways_-_patient_grading_referral_surveillance.pdf
44. Scanlon PH. Update on screening for sight-threatening diabetic retinopathy. Ophthalmic Res 2019. https://doi.org/10.1159/000499539
45. EyeWiki (AAO). Diabetic Retinopathy Screening. https://eyewiki.org/Diabetic_Retinopathy_Screening
46. FDA. 510(k) summary K240058 (AEYE-DS). https://www.accessdata.fda.gov/cdrh_docs/pdf24/K240058.pdf
47. FDA. 510(k) record K253704 (iPredict-DR). https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfPMN/pmn.cfm?ID=K253704
48. MDCG 2019-11 rev.1. Qualification and classification of software, June 2025. https://health.ec.europa.eu/document/download/b45335c5-1679-4c71-a91c-fc7a4d37f12b_en
49. Grzybowski A, Jin K. AI-based medical devices for DR screening in the European Union. Ophthalmol Ther 2026. https://doi.org/10.1007/s40123-026-01322-3
50. CDSCO. Guidance document on Medical Device Software under MDR 2017, 2026. https://www.cdsco.gov.in/opencms/export/sites/CDSCO_WEB/Pdf-documents/Guidance-document-on-Medical-Device-Software-under-MDR-2017.pdf
51. Tejani AS, et al. CLAIM: 2024 Update. Radiol Artif Intell 2024. https://doi.org/10.1148/ryai.240300
52. Collins GS, et al. TRIPOD+AI statement. BMJ 2024. https://doi.org/10.1136/bmj-2023-078378
53. Sounderajah V, et al. The STARD-AI reporting guideline. Nat Med 2025. https://doi.org/10.1038/s41591-025-03953-8 (an author correction was published in 2026: https://doi.org/10.1038/s41591-026-04570-9)
54. Sahlsten J, et al. Deep learning fundus image analysis for diabetic retinopathy and macular edema grading. 2019. https://arxiv.org/abs/1904.08764
55. Yip MYT, et al. Technical and imaging factors influencing performance of deep learning systems for DR. NPJ Digit Med 2020. https://doi.org/10.1038/s41746-020-0247-1
56. Moshkov N, et al. Test-time augmentation for deep learning-based cell segmentation on microscopy images. Sci Rep 2020. https://doi.org/10.1038/s41598-020-61808-3
57. Begenilmis B, Yanik H, Degirmenci E. Do global vessel descriptors help multi-disease fundus classification? Biomedicines 2026;14(11):2588. https://doi.org/10.3390/biomedicines14112588
58. senanurcetin. aptos-retinopathy-grader model card. Hugging Face. https://huggingface.co/senanurcetin/aptos-retinopathy-grader
59. Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. ICML 2017. https://arxiv.org/abs/1706.04599
60. Leibig C, et al. Leveraging uncertainty information from deep neural networks for disease detection. Sci Rep 2017. https://doi.org/10.1038/s41598-017-17876-z
61. Ahamed R, et al. Effect of data augmentation on conformal prediction for diabetic retinopathy. 2025. https://arxiv.org/abs/2508.14266
62. Van Craenendonck T, et al. Systematic comparison of heatmapping techniques in the context of DR lesion detection. Transl Vis Sci Technol 2020. https://doi.org/10.1167/tvst.9.2.64
63. Arun N, et al. Assessing the trustworthiness of saliency maps for localizing abnormalities in medical imaging. Radiol Artif Intell 2021. https://doi.org/10.1148/ryai.2021200267
