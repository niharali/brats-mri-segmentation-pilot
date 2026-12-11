"""Held-out, paired MRI contrast neutralization for the fitted CPU forest.

The model-file option loads a pickle. Use only the forest produced by the adjacent
pilot/cpu_baseline.py locally, never a third-party model file.
"""
import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import scipy
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))
from cpu_baseline import REGIONS, calibration, collect, load_inputs, load_mask, region_scores, write_rows

BOOTSTRAP_SEED = 20261212
REPLICATES = 2000


def read_table(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def evaluate_case(model, features, support, reference_mask, dropped_channel):
    if dropped_channel is None:
        values = features
    else:
        values = features.copy()
        # Training uses normalized volume followed by two smoothed versions.
        values[:, 3*dropped_channel:3*(dropped_channel+1)] = 0
    probabilities = model.predict_proba(values)
    p_wt = probabilities[:, model.classes_ > 0].sum(axis=1).clip(0, 1)
    predicted = np.zeros(support.shape, dtype=np.uint8)
    predicted[support] = model.classes_[np.argmax(probabilities, axis=1)]
    scores, _ = region_scores(reference_mask, predicted)
    calib, bins = calibration(reference_mask[support], p_wt)
    data = {"wt_brier": calib["wt_brier"], "wt_ece_10": calib["wt_ece_10"]}
    for region in REGIONS:
        data[f"dice_{region}"] = scores[region]["dice"]
    return data, bins, scores


def check_reproduction(subject, scores, calibration_row, expected_counts, expected_calibration):
    for region, nums in scores.items():
        stored = expected_counts[(subject, region)]
        for key in ("reference_voxels", "predicted_voxels", "intersection_voxels"):
            if int(stored[key]) != nums[key]:
                raise ValueError(f"Intact {subject} {region} {key} differs from the frozen forest result")
    for key in ("wt_brier", "wt_ece_10"):
        if not np.isclose(float(expected_calibration[subject][key]), calibration_row[key], rtol=1e-8, atol=1e-11):
            raise ValueError(f"Intact {subject} {key} differs from the frozen forest result")


def summarize(rows, modalities):
    by_key = {(r["subject"],r["condition"]):r for r in rows}
    subjects = sorted({k[0] for k in by_key})
    output = []
    for condition in modalities:
        for metric in ["dice_WT","dice_TC","dice_ET","wt_brier","wt_ece_10"]:
            pairs = [
                (by_key[(s,"intact")][metric], by_key[(s,condition)][metric])
                for s in subjects
                if by_key[(s,"intact")][metric] is not None and by_key[(s,condition)][metric] is not None
            ]
            if not pairs:
                continue
            intact, neutralized = np.transpose(pairs)
            diff = neutralized-intact
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            draws = rng.choice(diff,(REPLICATES, len(diff)),replace=True).mean(axis=1)
            lo,hi = np.quantile(draws,[.025,.975])
            output.append({
                "contrast_neutralized":condition, "metric":metric, "paired_subjects":len(diff),
                "mean_intact":intact.mean(), "mean_neutralized":neutralized.mean(),
                "mean_paired_change":diff.mean(), "median_paired_change":np.median(diff),
                "percentile_95_low":lo, "percentile_95_high":hi,
            })
    return output


def reliability(rows):
    subjects = sorted({r["subject"] for r in rows})
    totals = {s:sum(r["n_voxels"] for r in rows if r["subject"] == s) for s in subjects}
    table = []
    for i in range(10):
        group = [r for r in rows if r["bin"]==i and r["n_voxels"]>0]
        if not group:
            continue
        weights = np.array([r["n_voxels"]/totals[r["subject"]] for r in group])
        table.append({"bin":i, "lower":i/10, "upper":(i+1)/10, "n_subjects_with_voxels":len(group),
                      "subject_equal_weighted_bin_mass":weights.sum()/len(subjects),
                      "mean_WT_probability":np.average([r["mean_probability"] for r in group], weights=weights),
                      "observed_WT_frequency":np.average([r["event_fraction"] for r in group], weights=weights)})
    return table


def figure(calib_curve, observations, summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"svg.fonttype":"none"})
    fig,(a,b)=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    p=[r["mean_WT_probability"] for r in calib_curve]
    o=[r["observed_WT_frequency"] for r in calib_curve]
    a.plot([0,1],[0,1],ls="--",color="#777777",lw=1)
    a.plot(p,o,"-o",color="#12625F",ms=4)
    a.set(xlim=(-.01,1.01),ylim=(-.01,1.01),xlabel="Mean predicted whole-tumor probability",
          ylabel="Observed whole-tumor frequency",title="A   Reliability on held-out subjects")
    a.set_aspect("equal",adjustable="box")
    a.grid(alpha=.15)
    ids=sorted({r["subject"] for r in observations})
    data={(r["subject"],r["condition"]):r["dice_WT"] for r in observations}
    pretty={"t1c":"T1 contrast","t1n":"T1 native","t2f":"T2 FLAIR","t2w":"T2 weighted"}
    sel=[r for r in summary if r["metric"]=="dice_WT"]
    for i,r in enumerate(sel):
        modality=r["contrast_neutralized"]
        differences=[data[(s,modality)]-data[(s,"intact")] for s in ids
                     if data[(s,modality)] is not None and data[(s,"intact")] is not None]
        b.scatter(np.asarray(differences),i+np.linspace(-.13,.13,len(differences)),
                  c="#255285",alpha=.65,s=16,linewidths=0)
        b.plot(r["mean_paired_change"],i,marker="D",color="#15232D",markersize=5)
    b.axvline(0,ls="--",color="#777777",lw=1)
    b.set_yticks(range(len(sel)),[pretty[r["contrast_neutralized"]] for r in sel])
    b.invert_yaxis()
    b.set(xlabel="Paired change in whole-tumor Dice",title="B   Effect of neutralizing one contrast")
    b.grid(axis="x",alpha=.15)
    for ax in (a,b):
        ax.title.set_fontsize(11)
    for fmt in ("png","pdf"):
        fig.savefig(out/f"calibration_and_contrast_reliance.{fmt}",dpi=220)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--pilot-results",type=Path,required=True)
    ap.add_argument("--trusted-local-model",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    source=args.pilot_results
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    if (out/"summary.json").exists():
        raise FileExistsError("Supply a fresh analysis output directory.")
    config=json.loads((source/"config.json").read_text())
    mods=config["modalities"]
    split=read_table(source/"split_manifest.csv")
    subjects=collect(args.data,mods)
    expected_counts={(r["subject"],r["region"]):r for r in read_table(source/"heldout_counts.csv")}
    expected_cal={r["subject"]:r for r in read_table(source/"heldout_calibration.csv")}
    model=joblib.load(args.trusted_local_model)
    if len(mods)*3 != model.n_features_in_:
        raise ValueError("Forest feature count does not match the recorded contrast order")
    observations=[]
    regular_bins=[]
    for row in split:
        if row["split"]!="test":
            continue
        subject=row["subject"]
        visit,paths=subjects[subject]
        if visit!=row["visit"]:
            raise ValueError("Acquisition differs from the original split manifest")
        x,brain,spatial=load_inputs(paths,mods)
        labels=load_mask(paths["seg"],spatial)
        features=x[brain]
        for i,condition in enumerate(["intact",*mods]):
            scores,bins,counts=evaluate_case(model,features,brain,labels,i-1 if i else None)
            if condition=="intact":
                check_reproduction(subject,counts,scores,expected_counts,expected_cal)
                regular_bins.extend([{"subject":subject,**one} for one in bins])
            observations.append({"subject":subject,"condition":condition,**scores})
    summary=summarize(observations,mods)
    curve=reliability(regular_bins)
    write_rows(out/"contrast_by_patient.csv",observations)
    write_rows(out/"paired_contrast_summary.csv",summary)
    write_rows(out/"intact_reliability_diagram.csv",curve)
    figure(curve,observations,summary,out)
    intact=[r for r in observations if r["condition"]=="intact"]
    n_voxels = sum(int(r['n_foreground_voxels']) for r in expected_cal.values())
    n_wt = sum(int(r['n_positive_voxels']) for r in expected_cal.values())
    mean_prevalence = float(np.mean([int(r['n_positive_voxels'])/int(r['n_foreground_voxels'])
                                     for r in expected_cal.values()]))
    report={"n_foreground_voxels":n_voxels,"n_WT_voxels":n_wt,
            "mean_patient_WT_prevalence_in_foreground":mean_prevalence,
            "scope":"Secondary exploratory analysis of the saved fixed ExtraTrees MRI baseline",
            "n_held_out_subjects":len(intact),"n_modalities":len(mods),"modalities":mods,
            "mean_patient_WT_Brier":float(np.mean([r['wt_brier'] for r in intact])),
            "mean_patient_WT_ECE_10":float(np.mean([r['wt_ece_10'] for r in intact])),
            "calibration_domain":"3D stride-two grid, image-defined foreground, binary event any tumor",
            "perturbation":"Set the normalized and two smoothed feature channels for a single MRI contrast to zero. Original brain support held fixed. No refit.",
            "comparison":"Paired patient-level neutralized minus intact on identical scans. Higher Dice is preferable. Lower Brier and ECE are preferable.",
            "resampling":{"unit":"patient","replicates":REPLICATES,"seed":BOOTSTRAP_SEED,"method":"paired percentile bootstrap; exploratory unadjusted intervals"},
            "reproducibility":"Intact confusion sufficient statistics and per-patient calibration reproduced prior to perturbation.",
            "versions":{"python":platform.python_version(),"sklearn":sklearn.__version__,"scipy":scipy.__version__,
                        "numpy":np.__version__,"joblib":joblib.__version__}}
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    for row in summary:
        if row["metric"]=="dice_WT":
            print(row["contrast_neutralized"],row["mean_intact"],row["mean_neutralized"],row["mean_paired_change"])

if __name__=="__main__":
    main()
