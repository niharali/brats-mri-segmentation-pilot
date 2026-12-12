# BraTS MRI segmentation pilot

This project compares adult glioma MRI segmentation models, their explanations and CPU inference time using BraTS 2023. The original pilot used 16 subjects for training and eight for testing. A second evaluation used 16 additional first visits from the same collection and compared working-grid and native-grid masks. The primary working grid samples every second voxel along all three axes of the 1 mm source grid. Whole tumor (WT) comprises labels 1, 2 and 3, tumor core (TC) comprises 1 and 3, and enhancing tumor (ET) is label 3.

Open **BraTS_Reviewer_Analysis.ipynb** to view the executed results. The notebook contains the original and revised results. **STEPS.txt** explains how to replay it from the bundled measurements, rerun the new analyses using MRI files, or refit the original models. **requirements.txt** contains the pinned Python dependencies.

## Findings on the eight test participants

| Model | Training protocol | WT Dice | TC Dice | ET Dice |
| --- | --- | ---: | ---: | ---: |
| Extra Trees with smoothed features | Reference, 516,300 training centers | 0.741 | 0.687 | 0.721 |
| Compact 3-D U-Net | One fit with 2,628 parameters, 16 training subjects | 0.632 | 0.339 | 0.250 |
| Extra Trees on the neural patches | Same 38,438 four-channel patches as neural fits | 0.790 | 0.711 | 0.757 |
| Local CNN | Five optimization seeds | 0.771 | 0.608 | 0.649 |
| Local attention | Five optimization seeds | 0.736 | 0.609 | 0.675 |
| CNN and local attention | Five optimization seeds | 0.762 | 0.635 | 0.696 |
| Hybrid with classical head | Five optimization seeds, 1,352 parameters | 0.744 | 0.621 | 0.677 |
| Hybrid with simulated circuit head | Five optimization seeds, 1,352 parameters | 0.748 | 0.588 | 0.646 |

The table gives unweighted means across subjects. The local patch neural architectures average five optimization seeds. The volumetric model uses the single seed in its protocol. The patch-matched Extra Trees model had the highest observed Dice in each region in this cohort. The comparison of circuit and classical heads used the same patch sampling, backbone and training settings. The simulated head changed Dice by +0.0033 (WT), −0.0330 (TC) and −0.0308 (ET). The Holm-adjusted sign-flip p-values were 0.641, 0.188 and 0.047. The test set contained eight participants across all seeds.

For WT, the patch-matched forest obtained Brier 0.0243 and ECE10 0.0480. The smoothed-feature forest obtained 0.0212 and 0.0339. For the fixed primary CNN–attention hybrid, WT, TC and ET Brier scores were 0.0284, 0.0175 and 0.0075. Ten-bin expected calibration errors were 0.0352, 0.0276 and 0.0105. The notebook reports regional foreground prevalence with these measures. In 768 predicted-positive patches, gradient × input deletion gave mean probability–deletion area 0.4067 compared with 0.5176 for random ranks. Grouped Shapley and contrast neutralization assess different interventions. These data support internal model comparisons and controlled input perturbations. The study collected no clinician ratings or external test results.

## Results on the 16 additional subjects

| Model and evaluation grid | WT Dice | TC Dice | ET Dice |
| --- | ---: | ---: | ---: |
| Extra Trees on the neural patches, working grid | 0.761 | 0.580 | 0.668 |
| Primary CNN–attention hybrid, working grid | 0.681 | 0.508 | 0.618 |
| Primary CNN–attention hybrid, native grid | 0.680 | 0.507 | 0.617 |
| Compact 3-D U-Net, working grid | 0.568 | 0.317 | 0.236 |

Scores are case-level means on the same subjects. The supplemental subject IDs and file digests are recorded in `unseen_evaluation/results/`. The 3-D comparator uses the original 16 training subjects with its own spatial context, sampling and training schedule. Its results describe this specific fit. The native-grid calculation applied the frozen hybrid to eight interleaved phases of the grid and verified the origin phase against its archived working-grid counts.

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
| `attribution/`, `explanation_audit/` | Gradient × input attribution, local deletion and repeated control evaluations. |
| `reproduce_revision.py` | Run the review analyses into a fresh directory and record each stage and verified input count. With no scans supplied, run the checks supported by archived records. |
| `baseline_comparison/`, `volumetric_baseline/` | Compare the patch forest with the hybrid on paired original test subjects and train a compact volumetric 3-D U-Net. |
| `unseen_evaluation/` | Select 16 additional subjects disjoint from the pilot, evaluate frozen models and compute native-grid overlap for the primary hybrid. |
| `circuit_audit/` | Check circuit values and analytic derivatives independently, then compare explanations from matched heads. |
| `domain_shift/`, `regional_calibration/selective_error.py` | Measure the effect of Gaussian blur on held-out scans and calculate confidence-based error and coverage from regional reliability counts. |
| `local_service/` | Benchmark a loopback HTTP request with segmentation, attribution, overlay creation and client receipt. |
| `external_validation/`, `reader_study/` | Prospective external-cohort intake and a controlled reader-study protocol with blank forms, allocation and analysis code. |

The distributed files include code, pseudonymous challenge IDs, derived statistics, aggregate plots and fitted neural weights. Access-controlled scans and masks stay with the dataset provider. Running the full image pipeline generates additional local outputs, including a held-out segmentation illustration and numerical point examples.

## Reproduction and interpretation

The recorded primary fit used seed 20261211. Sensitivity runs used seeds 1, 2, 3 and 4. Neural training used 3 × 3 axial four-channel patches, eight epochs, batch size 256 and Adam at 0.003. The four-qubit circuit runs on a CPU as a real 16-amplitude state vector with exact Pauli-Z expectations. Computing analytic circuit gradients and testing their numerical derivatives use NumPy.

The fresh execution represented in `reproduce/run_comparison.json` started from the MRI files. It matched 120 file hashes, 25 neural weight sets, 600 neural and 48 forest subject-region records and the checked inference summaries. The source analyses recorded 496.2 ms as the median forest volume time and 7.59 s for the hybrid grouped attribution and deletion computation including image reads. The separate repeat measured 457.7 ms and 7.55 s. Use the measurements for the run and timing boundary described in the paper. Clinical network, viewer and human review time fall outside both measurements.

The patient-bootstrap intervals summarize subject-level variation within the test cohort named in each analysis. The label regions are nested, and their probabilities refer to the image-defined foreground. Each perturbation uses a specified zero reference. The study provides no estimate of diagnostic safety, explanation usefulness to clinicians, or performance on another dataset.
