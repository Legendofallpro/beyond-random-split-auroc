# Oviedo handheld MMW dataset: public documentation audit

Date of audit: 2026-10-18. Public pages only (no login, no downloads, no contact). Sources are cited per fact.
Abbreviations: DP = DataPort page; XPL = IEEE Xplore paper page (full text, open access, rendered in a browser pane).

- DP: https://ieee-dataport.org/documents/high-resolution-millimeter-wave-pseudo-images-collected-using-commercial-handheld-scanner
  (an alternate slug with "vayyars-ecs2000" also resolves to the same record)
- XPL: https://ieeexplore.ieee.org/document/11015809

## 1. Associated paper(s)

Only one primary paper found; it is the dataset's own reference [34] companion.

- Title: "Leveraging Complex-Valued Federated Learning for Accurate and Privacy-Respectful Threat Detection Based on Millimeter-Wave Imaging"
- Authors: H. Mahdipour, J. Laviada, F. Las-Heras Andres, M. Sookhak
- Venue/year: IEEE Access, vol. 13, pp. 91581-91594, published 26 May 2025, ISSN 2169-3536
- DOI: 10.1109/ACCESS.2025.3573848 (XPL; also https://portalinvestigacion.uniovi.es/documentos/6844b0e7e2a55c4fb915b679?lang=en and https://digibuo.uniovi.es/dspace/handle/10651/80921)
- arXiv: not found.
- Funding listed by the Oviedo repository: Spanish MICINN project META-IMAGER PID2021-122697OBI00 (digibuo link above).
- The DataPort page itself lists NO related papers (DP). The paper cites the dataset as ref [34] (Crossref reference list: https://api.crossref.org/works/10.1109/ACCESS.2025.3573848).
- Earlier base work the paper builds on (ref [11], the baseline RV-CNN): Mahdipour, Laviada, Las-Heras, "Detection Capability of a CNN-Based Imageless Millimeter Wave System for Static Concealed Objects", EuCAP 2024, DOI 10.23919/EuCAP60739.2024.10501605 (Crossref ref list; title via https://digibuo.uniovi.es/dspace/handle/10651/74969?show=full). Not read; it used a different (imageless) setup, and the 100-iteration training mentioned in XPL refers to it.

Abstract (paraphrased, XPL): CV-CNNs and a federated extension (CV-FL) plus decision-level fusion (DLF) on high-resolution pseudo-images from a handheld Vayyar ECS2000; claims up to 17.9% improvement for metallic and non-metallic object detection; claims outperforming state of the art by more than 15.3%, plus 3.1% from DLF (XPL intro).

## 2. Acquisition protocol

All from XPL Sec. II-A, III-A, IV-A unless noted; DP abstract agrees on scanner/band/size.

- Scanner: Vayyar ECS2000 handheld, single RF board, 240 MIMO antennas, 60.4-69.9 GHz. About 15 pseudo-images/s. Can also export raw IQ per antenna (the dataset only has pseudo-images).
- Volume per 3D snapshot: x 8.2-139.7 mm, y 8.2-139.7 mm, z 151.3-249.4 mm (about 13x13x10 cm); resolution 1.6/1.6/4.3 mm. Each snapshot = 24 depth slices of 81x81.
- Placement: the scanner is hand-held and does localized scans of a body region. The Fig. 4 caption says "mannequin without object and clothing", and the Fig. 5 photo (the first user, tactical vest) shows the scanner held against a clothed torso on what appears to be a mannequin stand, with a striped shirt over it. The text says "users"/"individual characteristics" and "person" in the scenario definition, yet the figures show a mannequin. Whether any real human subjects were used is NOT stated. Number of subjects: not found.
- Objects (6 classes): no object, metallic knife, ceramic knife, gun, flour (mimics smuggled goods), "tactical vest with clay and shrapnel" (mimics plastic explosive; called "synthetic bomb" in the DLF text and DataPort folder Synthetic_Bomb). Number of distinct physical instances per class: not found.
- Concealment: under/behind clothing. Five clothing configurations (Fig. 6): thin shirt, thin white T-shirt, thick red T-shirt (each worn alone), thick shirt and jersey (each worn over the thin white T-shirt). Thick outerwear (coat) deliberately excluded. Exact concealment locations are varied but not enumerated in the text.
- "Scenario" (what the DataPort calls a "case", presumably): fixed clothing + individual characteristics + object + concealment location, with scanner location/view angle varied. Each scenario = Sh = 200 snapshots (consecutive frames from the handheld scan). 50 scenarios per (clothing, object) were made by varying scanner position, view angle and object placement.
- Per-case <index> (inference, flagged): consistent with the paper's definition, the index is the snapshot/frame (1..200) within a scenario, i.e. consecutive scanner frames, not z-slices and not augmentations. The DataPort page does not explicitly define the filename pattern, so the mapping CV_<Class>_<case>_<index>.png to scenario/snapshot is not confirmed in any public source I could read.
- Image encoding (DP "Instructions" + XPL III-A): per snapshot, take per-(x,y) the complex value with max magnitude over the 24 z-slices (a 81x81 complex matrix). Real and imaginary parts are each separately normalized and scaled to 0-255, giving two 81x81 grayscale images, concatenated into one 162x81 PNG. Whether the stack is real-on-top-of-imag (by order stated, probably) and whether 162 is height: not stated explicitly beyond "concatenated".
- Normalization specifics (per-image min-max vs global scale): "separately normalized and scaled to [0,255]" only; method not stated. Because the scaling is separate for real and imaginary, and quantized to 8 bits, absolute phase/magnitude relationships are not exactly recoverable (my observation, not an author statement).
- Size check: N = 200 x 50 x 6 = 60,000 is what the paper states, and that product covers only ONE clothing set; the paper says this arises "regarding 6 COs and 5 clothes", which does not multiply out (5 sets would give 300,000). The DataPort zip is 12.31 GB. Treat the true image count as unverified; the user's 250 cases = 5 x 50 suggests 50 scenarios per dataset, which should be checked against the actual files.

## 3. Evaluation protocol and results

- Datasets 1-5 = five clothing configurations. Four datasets train four local clients (federated edge nodes); the fifth ("completely unseen") is held out for evaluating the final model (XPL IV-A). Which dataset number is the held-out one: not found. Additionally 10% of each dataset is used for validation (split unit unspecified; if it is a random frame split, near-duplicate consecutive frames would leak across train/val).
- So the authors' test is leave-one-clothing-out (single fold, 5th set), NOT a 5-fold block split by case. The Train/Test folders in the zip and the 5 blocks of 50 test cases may be the dataset authors' own packaging; the paper does not describe it. Not found.
- Task framing: Goal #1 = detect presence of any object (binary), Goal #2 = 6-class type. Metrics: overall accuracy (OA%) and F1%. 10 training iterations (epochs) for all methods (vs 100 in prior work); FL: 4 clients, 1 local iteration per round, 10 rounds, simple averaging. Hardware Xeon 6238R + RTX A5000 (XPL IV-B).
- Inputs: RV methods use magnitude of the complex data; CV methods use full complex input. Net: 6 conv layers (32,32,64,64,128,128), FC 128, 6-way softmax, input 1@81x81.
- DLF: majority vote over the scenario's snapshots (200 frames) to give one scenario-level label.

Results (images of Tables 4 and 5, https://ieeexplore.ieee.org/mediastore/IEEE/content/media/6287639/10820123/11015809/mahdi.t4-3573848-large.gif and ...mahdi.t5-3573848-large.gif; values read from the images, OA | F1):

Without DLF (per-frame):
| Goal | RV-CNN | CV-CNN | RV-FL | CV-FL |
|---|---|---|---|---|
| #1 presence | 94.30 / 89.64 | 89.07 / 79.63 | 96.02 / 89.69 | 99.39 / 98.40 |
| #2 6-class | 81.61 / 81.60 | 55.48 / 57.25 | 91.13 / 93.47 | 96.93 / 96.77 |

With DLF (per-scenario vote):
| Goal | RV-CNN | CV-CNN | RV-FL | CV-FL |
|---|---|---|---|---|
| #1 presence | 94.66 / 90.65 | 92.41 / 85.07 | 98.49 / 95.65 | 100 / 100 |
| #2 6-class | 82.08 / 82.59 | 63.67 / 58.86 | 97.67 / 98.35 | 100 / 100 |

Other results (XPL IV-C): CV-FL fully diagonal confusion matrix with DLF; RV-FL minor errors on Flour and Tactical Vest; centralized CV-CNN fails on Flour. Overall metric OM (Goal #1): CV-FL 0, RV-FL 0.0909, RV-CNN 0.17597, CV-CNN 0.31381. Authors caution that these are controlled-lab results.

Caveats for our audit (my observations): the results are on one held-out clothing configuration, same mannequin/object instances/lab setup across all sets, and frames within a scenario are near-duplicates. Perfect 100% after DLF therefore says little about generalization to new subjects, objects or environments. The baseline centralized models were also undertrained (10 epochs; the authors admit CV-CNN had not converged).

## 4. License and citation

- DataPort page: no license stated (DP). Access note on the page: files require an IEEE DataPort subscription/login ("Standard Dataset", 12.31 GB, version 1 dated 6 Jan 2025). DOI 10.21227/t0pa-t236.
- Paper license: CC BY 4.0 (Crossref, and the Xplore page says "Under a Creative Commons License"). The Oviedo repository page states CC BY-NC-ND 4.0 as its generic repository-content license, which conflicts and may be boilerplate. This applies to the paper, not the dataset.
- Citation text shown on DataPort (IEEE style), verbatim as shown:
  Hadi Mahdipour, Jaime Laviada, Fernando Las-Heras, Mehdi Sookhak, "High-resolution millimeter wave pseudo-images collected using a commercial handheld scanner for concealed object detection", IEEE Dataport, January 6, 2025, doi:10.21227/t0pa-t236
- APA: Mahdipour, H., Laviada, J., Las-Heras, F., & Sookhak, M. (2025). High-resolution millimeter wave pseudo-images collected using a commercial handheld scanner for concealed object detection. IEEE Dataport. https://dx.doi.org/10.21227/t0pa-t236
- No request to also cite the paper was found on the DataPort page; citing the IEEE Access paper alongside is sensible.
- Note: the page title in the task description differs slightly from the current title (current title ends with "for concealed object detection").

## 5. Augmentation, synthetic data, preprocessing

- No data augmentation mentioned anywhere I could read. The only multiplicity is the 200 frames per scenario (real consecutive captures) and 50 scenarios from repositioning.
- "Synthetic bomb" is a physical prop (tactical vest + clay + shrapnel), not simulated data.
- Preprocessing: Vayyar 3D reflectivity (complex) -> max-modulus projection along z (24 slices) -> separate min-max-style scaling of real and imaginary parts to 0-255 -> 162x81 PNG (8-bit). Pseudo-image formation from raw radar data happens inside the scanner software; the paper only says raw fast-slow-time data are transformed by Fourier/inverse Fourier steps (XPL intro).
- Max-projection over z picks the strongest reflector (the paper cites the prior work for this as an indicator of the concealed object versus body/clothes); this means the 2D image is dominated by the body/clothing surface if no strong object is present (my observation).

## Not found / unknown

- Number of subjects (human vs. mannequin only), sessions, dates; number of physical instances per object class.
- Exact concealment positions; whether the filename <case> equals paper "scenario" and <index> equals snapshot number.
- Which of Datasets 1-5 was the held-out one; how the 10% validation split was drawn.
- How the Train/Test folders and the 250-case .npy index files were defined (not described publicly); the true image count (60,000 vs 300,000).
- Exact 8-bit normalization method (per-image vs global); real/imag stacking order.
- Dataset license/terms. No arXiv version. Tables 6/7 (confusion matrices) were not read in detail.
- A dedicated README inside the zip may exist but cannot be read without the download.
