# Compact volumetric U-Net comparator

Read `protocol.json` for the fixed architecture, training schedule, patch sampling, masks and evaluation. This baseline fits a one-skip 3-D segmentation model directly on volumetric neighborhoods. It uses the same 16 training subjects, preprocessing and evaluation grids as the archived patch systems. Its sampled training voxels, spatial context and optimizer schedule differ. Results describe a single small-network fit, with independent scores for the original eight-subject test set and the sixteen-subject same-source extension.

Run from the code directory after preparing the original and extension NIfTI visits. The training and original-test arguments may point to the same root containing all 24 original subjects. The extension root must contain all 16 visits listed in `unseen_evaluation/results/supplemental_visits.txt`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python volumetric_baseline/run.py \
  --train /path/to/original/visits \
  --original-test /path/to/original/visits \
  --extension /path/to/extension/visits \
  --out volumetric_baseline/results
```

The run saves model weights, the mean weighted minibatch loss by epoch, subject-level region scores and a JSON summary with a protocol digest. Mean Dice uses each subject as one observation. The per-subject output retains mask-size information. The deterministic gradient test can also be run separately with `python volumetric_baseline/check_gradients.py`. The implementation uses NumPy on the CPU.
