"""Assess the locked primary hybrid on one independently sourced, linked MRI cohort."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "segmentation"))
from run_model import MODS, Model, patches, probabilities
from cpu_baseline import read_grid, match_grid, region_scores, calibration
import numpy as np
from threadpoolctl import threadpool_limits

WEIGHT_HASH = "8508faf9179a1b66731a1bba5708aff2e7736b07d075d9c8e4608d148180fe6e"
SOURCE_KEYS = ("cohort_name", "release", "access_reference", "acquisition_description",
               "registration_and_foreground_qc", "annotation_definitions", "linkage_documentation",
               "independent_source_basis")


def load_csv(path, fields=None):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        table = csv.DictReader(handle)
        if fields is not None and table.fieldnames != fields:
            raise ValueError(f"{path.name}: expected {','.join(fields)}")
        return list(table)


def file_hash(path, expand=False):
    opener = gzip.open if expand and path.name.lower().endswith(".gz") else open
    with opener(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_exclusions():
    split = load_csv(ROOT / "segmentation/results/hybrid/split.csv")
    original_visits = {r["visit"] for r in split}
    extra_dir = ROOT / "unseen_evaluation/results"
    extra_visits = set((extra_dir / "supplemental_visits.txt").read_text().splitlines())
    visits = original_visits | extra_visits
    if any(not re.fullmatch(r"BraTS-GLI-\d{5}-\d{3}", v) for v in visits):
        raise ValueError("Malformed source visit identifier")
    study_ids = {v.split("-")[2] for v in visits}
    if (len(original_visits), len(extra_visits), len(study_ids)) != (24, 16, 40):
        raise ValueError("Expected 24 original and 16 distinct supplemental participants")

    historical = load_csv(ROOT / "reproduce/verified_files.csv")
    supplemental = load_csv(extra_dir / "input_sha256.csv")
    fingerprints = set()
    original_reference_hashes = set()
    for rows, these_visits, digest_field in ((historical, original_visits, "sha256"),
                                             (supplemental, extra_visits, "expanded_sha256")):
        expected = {(v, m) for v in these_visits for m in (*MODS, "seg")}
        if len(rows) != len(expected) or {(r["visit"], r["modality"]) for r in rows} != expected:
            raise ValueError("Source fingerprint manifest does not cover each MRI series and mask exactly once")
        for r in rows:
            digest = r[digest_field]
            if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest in fingerprints:
                raise ValueError("Invalid or repeated source file digest")
            if digest_field == "sha256":
                if not r["file_name"].endswith(".nii"):
                    raise ValueError("Expected uncompressed original NIfTI file hashes")
                if r["modality"] == "t1n":
                    original_reference_hashes.add(digest)
            fingerprints.add(digest)
    return study_ids, fingerprints, original_reference_hashes


def verify_subjects(cases, linkage, study_ids):
    target_ids = {r["subject_id"] for r in cases}
    if any(not s or s.strip() != s for s in target_ids) or len(target_ids) != len(cases):
        raise ValueError("Require one visit per distinct target participant.")
    for target in target_ids:
        match = re.fullmatch(r"(?:BraTS-GLI-)?(\d{5})(?:-\d{3})?", target, re.IGNORECASE)
        if match and match.group(1) in study_ids:
            raise ValueError("Target identifier directly overlaps with an original or supplemental participant.")
    links = {"pilot":{}, "target":{}}
    for row in linkage:
        cohort, subject, key = (row[k].strip() for k in ("cohort","subject_id","linkage_key"))
        if cohort not in links or not subject or not key or subject in links[cohort]:
            raise ValueError("Invalid or repeated crosswalk entry")
        links[cohort][subject] = key
    if set(links["pilot"]) != study_ids or set(links["target"]) != target_ids:
        raise ValueError("The crosswalk must cover all 40 original and supplemental subjects and every target subject.")
    keys = {group:set(data.values()) for group,data in links.items()}
    if any(len(keys[g]) != len(links[g]) for g in links) or keys["pilot"] & keys["target"]:
        raise ValueError("Shared or repeated cross-source subject identity")


def harmonize_mask(mask, et):
    if et not in (3,4) or not np.isin(mask, [0,1,2,et]).all():
        raise ValueError("Reference labels disagree with declared scheme")
    result = mask.astype("uint8")
    if et == 4:
        result[result == 4] = 3
    return result


def normalize(paths, reference):
    channels, support, first = [], None, None
    for kind in MODS:
        values, grid = read_grid(paths[kind])
        if first is None:
            first = grid
            if not np.allclose(first[2][:,:3], reference[2][:,:3], rtol=0, atol=1e-4):
                raise ValueError("Axis directions or voxel spacing differ from the checksum-verified pilot reference")
        else:
            match_grid(first, grid,kind)
        active = values != 0
        if not active.any():
            raise ValueError("MRI series has no foreground")
        lo,hi = np.quantile(values[active],[.25,.75])
        values[active] = np.clip((values[active]-np.median(values[active])) / max(hi-lo,1e-6),-8,8)
        channels.append(values)
        support = active if support is None else support | active
    mask, grid = read_grid(paths["seg"])
    match_grid(first,grid,"segmentation")
    return np.stack(channels,axis=-1),support,mask


def load_frozen():
    model_dir = ROOT / "segmentation/results/hybrid"
    state = model_dir / "weights.npz"
    if file_hash(state) != WEIGHT_HASH:
        raise ValueError("The locked primary hybrid weights did not match.")
    model = Model("hybrid",4,12,20261211)
    with np.load(state,allow_pickle=False) as weights:
        if set(weights.files)!=set(model.p):
            raise ValueError("Unexpected weight keys")
        for key,param in model.p.items():
            param[:] = weights[key]
    return model


def evaluate(args):
    cases = load_csv(args.cases,["subject_id",*MODS,"seg"])
    if not cases:
        return {"status":"no_external_cases_supplied","evaluated_subjects":0}
    if any(x is None for x in (args.source,args.linkage,args.reference_image)):
        raise ValueError("A nonempty cohort requires source metadata, linkage and a pilot reference image.")
    spec = json.loads(args.source.read_text())
    if any(not isinstance(spec.get(k),str) or not spec[k].strip() for k in SOURCE_KEYS):
        raise ValueError("Source and crosswalk provenance must be completed before comparison.")
    et = spec.get("enhancing_tumor_label")
    if et not in (3,4):
        raise ValueError("Declare whether label 3 or 4 denotes enhancing tumor.")
    study_ids, hashes, original_reference_hashes = source_exclusions()
    verify_subjects(cases,load_csv(args.linkage,["cohort","subject_id","linkage_key"]),study_ids)
    if file_hash(args.reference_image,True) not in original_reference_hashes:
        raise ValueError("Supply a T1n image from the checksum-verified original pilot.")
    _,reference = read_grid(args.reference_image)
    model = load_frozen()
    scores,cal = [],[]
    for row in cases:
        subject = row["subject_id"]
        paths = {k:args.cases.parent/row[k] for k in [*MODS,"seg"]}
        for kind,path in paths.items():
            digest = file_hash(path,True)
            if digest in hashes:
                raise ValueError(f"{subject}/{kind}: exact duplicate of an original, supplemental, or prior target input")
            hashes.add(digest)
        image,support,mask = normalize(paths,reference)
        truth = harmonize_mask(mask,et)
        indices=np.flatnonzero(support)
        pred=np.zeros(support.shape,dtype="uint8")
        wt=np.empty(len(indices),dtype="float32")
        for start in range(0,len(indices),2048):
            sl=slice(start,start+2048)
            probs=probabilities(model.forward(patches(image,indices[sl]))[0])
            pred.ravel()[indices[sl]] = probs.argmax(1)
            wt[sl] = 1-probs[:,0]
        regional,_ = region_scores(truth,pred)
        scores.extend({"subject":subject,"region":reg,**counts} for reg,counts in regional.items())
        c,_ = calibration(truth.ravel()[indices],wt)
        cal.append({"subject":subject,**c})
    means={}
    for region in ("WT","TC","ET"):
        vals = [r["dice"] for r in scores if r["region"]==region and r["dice"] is not None]
        means[region]={"defined_subjects":len(vals),"mean_subject_dice":float(np.mean(vals)) if vals else None}
    return {"status":"evaluated_with_supplied_provenance","source":{k:spec[k] for k in ("cohort_name","release","access_reference")},
            "source_metadata_sha256":file_hash(args.source),"linkage_manifest_sha256":file_hash(args.linkage),
            "frozen_weights_sha256":WEIGHT_HASH,"target_enhancing_tumor_label":et,
            "evaluated_subjects":len(cases),"target_subject_region_counts":scores,"target_wt_calibration":cal,
            "region_summary":means,"mean_subject_wt_brier":float(np.mean([c["wt_brier"] for c in cal])),
            "mean_subject_wt_ece10":float(np.mean([c["wt_ece_10"] for c in cal]))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",type=Path,required=True); p.add_argument("--source",type=Path)
    p.add_argument("--linkage",type=Path); p.add_argument("--reference-image",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    with threadpool_limits(1):
        result=evaluate(args)
    with args.out.open("x") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
        handle.write("\n")
    print(result["status"])


if __name__=="__main__":
    main()
