"""Dense native-index inference for the locked primary hybrid on the 16 supplemental visits."""
import argparse
from itertools import product
import json
from pathlib import Path

from evaluate import MODS, REGIONS, BOOT_SEED, collect, load_neural, patches, read_csv, select_extra, write_rows
from cpu_baseline import read_grid, match_grid
import numpy as np
from threadpoolctl import threadpool_limits

LABELS = {"WT": [1, 2, 3], "TC": [1, 3], "ET": [3]}


def native_case(files):
    # Estimate the original preprocessing statistics at the training resolution, then apply them
    # pointwise to every native voxel. Background remains zero.
    first, reference = read_grid(files[MODS[0]], stride=1)
    shape = first.shape
    image = np.empty((*shape, len(MODS)), dtype=np.float32)
    foreground = np.zeros(shape, dtype=bool)
    for i, modality in enumerate(MODS):
        if i == 0:
            volume = first
        else:
            volume, grid = read_grid(files[modality], stride=1)
            match_grid(reference, grid, modality)
        origin = volume[::2,::2,::2]
        values = origin[origin != 0]
        center = np.median(values)
        lo, hi = np.quantile(values, [0.25, 0.75])
        active = volume != 0
        foreground |= active
        volume[active] = np.clip((volume[active] - center) / max(hi - lo, 1e-6), -8, 8)
        image[...,i] = volume
    mask, grid = read_grid(files["seg"], stride=1)
    match_grid(reference, grid, "native reference mask")
    if not np.isin(mask, [0,1,2,3]).all():
        raise ValueError("Unexpected native reference labels")
    return image, foreground, mask.astype(np.uint8)


def phase_cm(model, image, support, target):
    ids = np.flatnonzero(support)
    # All voxels outside MRI support have predicted background.
    cm = np.zeros((4,4), dtype=np.int64)
    cm[:,0] += np.bincount(target[~support], minlength=4)
    true = target.ravel()[ids]
    for start in range(0, len(ids), 2048):
        sl = slice(start, start+2048)
        logits, _ = model.forward(patches(image, ids[sl]))
        pred = np.argmax(logits, axis=1)
        combined = 4*true[sl].astype(np.int64) + pred
        cm += np.bincount(combined, minlength=16).reshape(4,4)
    if cm.sum() != target.size:
        raise ValueError("Voxel accounting failed")
    return cm


def regional_counts(cm, region):
    labels = LABELS[region]
    reference = int(cm[labels,:].sum())
    predicted = int(cm[:,labels].sum())
    intersection = int(cm[np.ix_(labels,labels)].sum())
    return dict(reference_voxels=reference, predicted_voxels=predicted, intersection_voxels=intersection,
                dice=2*intersection/(reference+predicted) if reference+predicted else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--stride-two-results", type=Path, default=Path(__file__).parent/"results/subject_regions.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Choose a fresh output directory")
    reference_rows = {(r["visit"], r["region"]): r for r in read_csv(args.stride_two_results) if r["model"] == "hybrid"}
    selected, _ = select_extra()
    cases = {visit: files for visit, files in collect(args.data, MODS).values()}
    if set(reference_rows) != set(product(selected, REGIONS)):
        raise ValueError("Missing coarse-grid reference rows")
    models, digests = load_neural()
    model = models["hybrid"]
    rows, cases_total = [], []
    for visit in selected:
        image, support, mask = native_case(cases[visit])
        complete = np.zeros((4,4), dtype=np.int64)
        for offset in product(range(2), repeat=3):
            phase = tuple(slice(i,None,2) for i in offset)
            current = phase_cm(model, image[phase], support[phase], mask[phase])
            complete += current
            if offset == (0,0,0):
                for region in REGIONS:
                    counts = regional_counts(current, region)
                    for name in ("reference_voxels","predicted_voxels","intersection_voxels"):
                        if counts[name] != int(reference_rows[visit,region][name]):
                            raise ValueError(f"Origin-grid {name} mismatch for {visit} {region}")
        if complete.sum() != mask.size:
            raise ValueError("Parity grids did not partition native volume")
        rows.extend({"visit": visit, "region": region, **regional_counts(complete, region)} for region in REGIONS)
        cases_total.append(dict(visit=visit, shape="x".join(map(str,mask.shape)), n_voxels=mask.size, n_supported=int(support.sum())))
        print(visit, flush=True)
    args.out.mkdir(parents=True)
    write_rows(args.out/"native_subject_regions.csv", rows)
    write_rows(args.out/"native_volumes.csv", cases_total)
    rng = np.random.default_rng(BOOT_SEED)
    sum_rows = []
    for region in REGIONS:
        scores = [r["dice"] for r in rows if r["region"] == region and r["dice"] is not None]
        lo, hi = np.percentile(rng.choice(scores, size=(10000,len(scores))).mean(axis=1), [2.5,97.5])
        sum_rows.append(dict(region=region, n_defined=len(scores), mean_dice=np.mean(scores), ci95_low=lo,ci95_high=hi))
    write_rows(args.out/"native_summary.csv", sum_rows)
    out = dict(model="hybrid", checkpoint_sha256=digests["hybrid"], subjects=len(selected), native_voxels_scored=sum(r["n_voxels"] for r in cases_total),
               native_voxels_within_support=sum(r["n_supported"] for r in cases_total), n_verified_origin_subject_region_counts=len(reference_rows),
               scope="Unchanged primary model trained on stride-two patches. Dense prediction over eight interleaved native-index parity grids. Each axial neighbor remains two native voxels from its center. At the volume boundary each phase replicates its own outermost voxel. No interpolation or refitting. Original nonzero intensity statistics fitted per case on the origin-aligned stride-two grid and applied across the native volume.")
    (args.out/"protocol.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
