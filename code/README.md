# BraTS MRI segmentation pilot

This project implements a participant-level comparison of glioma segmentation models and two perturbation analyses on a BraTS 2023 Adult Glioma cohort. The internal pilot uses 24 selected first visits, 16 for training and eight for evaluation. It samples every second voxel along all three axes of the 1 mm source grid. Whole tumor (WT) comprises labels 1, 2 and 3, tumor core (TC) comprises 1 and 3, and enhancing tumor (ET) is label 3.

Open **BraTS_Reviewer_Analysis.ipynb** to view the executed results. The stored tables and plots include Dice, the matched-head test, model calibration and perturbation outcomes, and recorded wall times. **STEPS.txt** gives exact commands for an output-bearing replay from saved records and a separate run starting with MRI volumes.

## Findings on the eight test participants

| Model | Training protocol | WT Dice | TC Dice | ET Dice |
| --- | --- | ---: | ---: | ---: |
| Extra Trees with smoothed features | Reference, 516,300 training centers | 0.741 | 0.687 | 0.721 |
| Extra Trees on the neural patches | Same 38,438 four-channel patches as neural fits | 0.790 | 0.711 | 0.757 |
| Local CNN | Five optimization seeds | 0.771 | 0.608 | 0.649 |
| Local attention | Five optimization seeds | 0.736 | 0.609 | 0.675 |
| CNN and local attention | Five optimization seeds | 0.762 | 0.635 | 0.696 |
| Hybrid with classical head | Five optimization seeds, 1,352 parameters | 0.744 | 0.621 | 0.677 |
| Hybrid with simulated circuit head | Five optimization seeds, 1,352 parameters | 0.748 | 0.588 | 0.646 |

The table gives unweighted means across subjects. Each neural architecture also averages the five seeds. The patch-matched Extra Trees model had the highest observed Dice in each region in this cohort. The comparison of circuit and classical heads used the same patch sampling, backbone and training settings. The simulated head changed Dice by +0.0033 (WT), −0.0330 (TC) and −0.0308 (ET). The Holm-adjusted sign-flip p-values were 0.641, 0.188 and 0.047. The test set contained eight participants across all seeds.

For WT, the patch-matched forest obtained Brier 0.0243 and ECE10 0.0480. The smoothed-feature forest obtained 0.0212 and 0.0339. For the fixed primary CNN–attention hybrid, WT, TC and ET Brier scores were 0.0284, 0.0175 and 0.0075. Ten-bin expected calibration errors were 0.0352, 0.0276 and 0.0105. The notebook reports regional foreground prevalence with these measures. In 768 predicted-positive patches, gradient × input deletion gave mean probability–deletion area 0.4067 compared with 0.5176 for random ranks. Grouped Shapley and contrast neutralization assess different interventions. These data support internal model comparisons and controlled input perturbations. The study collected no clinician ratings or external test results.

## Inputs and data access

Obtain the BraTS 2023 adult glioma data through the organizers' access process. Keep the original filenames, case directories, image orientation and label conventions. The local study copy shares the release naming and label conventions. File digests establish the exact 120 selected inputs for this project. They do not certify the complete copy against an organizer checksum. [BraTS challenge access](https://www.synapse.org/Synapse:syn51156910/wiki/622351)

The cohort inventory records 1,251 named visits from 1,133 subject IDs. A pre-existing input audit marked 1,248 visits from 1,130 subjects as complete. Three visits contained empty files. First visits from this eligible population were ordered by SHA-256 of the literal string `sajit-v1:` followed by the visit ID. The first 24 were retained. Within this fixed list, SHA-256 of `20261211/` plus the five-digit subject ID determined the split. The lowest eight hashes form the test cohort. The notebook verifies both selections against the split files.

## Study files

| Location | Purpose |
| --- | --- |
| `reproduce_study.py` | Stage and verify the 120 selected volumes, fit the two forests and all 25 neural runs, then regenerate predictions, calibration, explanations and figures. |
| `replay_notebook.py`, `compare_rerun.py` | Run notebook code cells with IPython and verify a fresh fit against archived numerical records. |
| `cohort/`, `reproduce/` | Cohort inventory, audit utilities, visit IDs, input digests, primary-seed comparison and numerical rerun receipt. |
| `pilot/`, `matched_forest/` | The original smoothed-feature forest and the additional forest fitted to the neural patches. Each has participant-level counts. |
| `segmentation/` | Local CNN, attention, hybrid and matched heads, their analytic gradients, 25 fitted weight sets and training histories, held-out counts, timings and Shapley outputs. |
| `interpretation/` | Original forest calibration, MRI contrast neutralization, CPU timing and per-subject records. |
| `regional_calibration/` | Nested-region probability scoring, ten-bin reliability and patient-bootstrap intervals for the primary hybrid. |
| `attribution/` | Spatial gradient × input, deletion controls and per-subject sensitivity statistics. |

The distributed files include code, pseudonymous challenge IDs, derived statistics, aggregate plots and fitted neural weights. Access-controlled scans and masks stay with the dataset provider. Running the full image pipeline generates additional local outputs, including a held-out segmentation illustration and numerical point examples.

## Reproduction and interpretation

The recorded primary fit used seed 20261211. Sensitivity runs used seeds 1, 2, 3 and 4. Neural training used 3 × 3 axial four-channel patches, eight epochs, batch size 256 and Adam at 0.003. The four-qubit circuit runs on a CPU as a real 16-amplitude state vector with exact Pauli-Z expectations. Computing analytic circuit gradients and testing their numerical derivatives use NumPy.

The fresh execution represented in `reproduce/run_comparison.json` started from the MRI files. It matched 120 file hashes, 25 neural weight sets, 600 neural and 48 forest subject-region records and the checked inference summaries. The source analyses recorded 496.2 ms as the median forest volume time and 7.59 s for the hybrid grouped attribution and deletion computation including image reads. The separate repeat measured 457.7 ms and 7.55 s. Use the measurements for the run and timing boundary described in the paper. Clinical network, viewer and human review time fall outside both measurements.

The patient-bootstrap intervals describe sampling variability in these eight test participants. The label regions are nested, and their probabilities refer to the image-defined foreground. Each perturbation uses a specified zero reference. The study provides no estimate of diagnostic safety, explanation usefulness to clinicians, or performance on another dataset.
