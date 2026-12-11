# BraTS 2023 Adult Glioma MRI source inventory

**11 December 2026.** The Brats2023 folder contains 1,251 named visit directories and 1,133 distinct subject prefixes. Of those subjects, 1,015 have a single visit and 118 have two. All first visits carry suffix 000. All second visits carry suffix 001. This count comes from a fresh, complete, 13-page listing of direct children. The folder names and NIfTI naming pattern identify the local collection as consistent with the BraTS 2023 Adult Glioma release. An exact match to the organizer’s archive checksums has not been established.

## Input checks

| Quantity | Count | Evidence |
|---|---:|---|
| Directories with a BraTS-GLI visit key | 1,251 | Current source directory listing |
| Distinct subject prefixes | 1,133 | Visit suffix removed before counting |
| Visits listed as complete in the prior input audit | 1,248 | Exact identifier join with complete_cases.csv and audit.json |
| Visits with confirmed zero-byte files | 3 | Current file-level metadata for the three previously flagged directories |
| Subject prefixes with at least one audit-complete visit | 1,130 | Grouped count over the 1,248 visits |
| Additional audit-complete visits of the same subjects | 118 | Repeated prefixes and matching prior unused_complete_visits.csv |

The complete-case audit supports identification of eligible visits. A sample of current directory listings showed native T1 (t1n), contrast-enhanced T1 (t1c), T2 (t2w), T2-FLAIR (t2f) and a segmentation mask (seg) in uncompressed NIfTI files. File presence and nonzero size alone do not certify anatomical registration or voxel integrity.

| Excluded visit | Components confirmed as zero bytes |
|---|---|
| BraTS-GLI-00818-000 | t1n, t2w |
| BraTS-GLI-01462-000 | t1n, t1c, t2w, t2f, seg |
| BraTS-GLI-01486-000 | t2w, t2f, seg |

The companion CSV contains the anonymized challenge IDs and the audited status of every visit. It omits device paths, private links, scans, and prior model predictions. Use the case-sensitive visit_key to locate a directory in an authorized copy. The subject_key removes its final visit suffix. To avoid patient leakage, keep all slices and visits with the same subject_key in one partition. A one-visit protocol can take the audit-complete 000 record for each of the 1,130 eligible subject keys. Preserve the exact split for the new study.

## Segmentation targets and release mapping

The atomic labels for this GLI protocol are background (0), necrotic core (1), peritumoral edematous or invaded tissue (2), and enhancing tumor (3). Derive whole tumor from labels 1, 2 and 3, tumor core from labels 1 and 3, and enhancing tumor from label 3. Check the actual labels in every mask consumed and stop on any unexpected value. The annual releases overlap. The organizers describe the 2021 and 2023 training sets as the same training data with a revised enhancing-tumor code. A cross-release comparison requires documented mapping and removal of duplicate subjects.

## Sources

- [BraTS 2023 challenge and dataset access](https://www.synapse.org/Synapse:syn51156910/wiki/622351)
- [Organizer response on data access and enhancing-tumor label mapping](https://www.synapse.org/Synapse:syn25829067/discussion/threadId=12691)
- [BraTS 2021 to 2023 training-set mapping discussion](https://www.synapse.org/Synapse:syn51156910/discussion/threadId=10714)
- [University of Pennsylvania challenge documentation for MRI contrasts and the original BraTS 2021 region labels](https://www.med.upenn.edu/cbica/brats2021/)
- [The Cancer Imaging Archive specification for nested tumor regions](https://wiki.cancerimagingarchive.net/display/DOI/RSNA-ASNR-MICCAI-BraTS-2021)
