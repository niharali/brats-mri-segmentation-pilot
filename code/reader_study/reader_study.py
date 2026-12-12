"""Counterbalanced reader-study allocation and analysis. Templates contain no observations."""
import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import random
import secrets

import numpy as np

ARMS = ("mask_only", "mask_attribution")
FIELDS = ("trial_id", "reader_id", "period", "order", "case_id", "condition")


def load_csv(path, fields):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        table = csv.DictReader(handle)
        if table.fieldnames != list(fields):
            raise ValueError(f"{path}: expected columns {','.join(fields)}")
        return list(table)


def write_csv(path, fields, rows):
    with Path(path).open("x", newline="", encoding="utf-8") as handle:
        table = csv.DictWriter(handle, fieldnames=fields)
        table.writeheader()
        table.writerows(rows)


def identifiers(path, column):
    ids = [r[column].strip() for r in load_csv(path, [column])]
    if len(ids) < 2 or any(not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: supply at least two unique nonempty pseudonyms")
    return sorted(ids)


def allocate(args):
    readers = identifiers(args.readers, "reader_id")
    cases = identifiers(args.cases, "case_id")
    rng = random.Random(args.seed)
    first_attribution = set(rng.sample(readers, len(readers) // 2))
    design, used = [], set()
    for reader in readers:
        first_arm = int(reader in first_attribution)
        for period in (1, 2):
            case_order = cases.copy()
            rng.shuffle(case_order)
            for order, case in enumerate(case_order, start=1):
                trial = secrets.token_hex(8)
                while trial in used:
                    trial = secrets.token_hex(8)
                used.add(trial)
                design.append(dict(trial_id=trial, reader_id=reader, period=period, order=order,
                                   case_id=case, condition=ARMS[(first_arm + period - 1) % 2]))
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "private_assignment.csv", FIELDS, design)
    write_csv(args.out / "blank_ratings.csv", ("trial_id","confidence","clarity","error_present"),
              ({"trial_id": r["trial_id"]} for r in design))
    (args.out / "allocation.json").write_text(json.dumps({
        "seed":args.seed, "readers":len(readers), "cases":len(cases),
        "first_attribution_count":len(first_attribution),
        "note":"Assignment and order reproducible from lists and seed; trial aliases intentionally random."
    }, indent=2))
    print(f"Created {len(design)} scheduled presentations, with zero completed ratings.")


def integer(value, low, high, field):
    try:
        n = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid value for {field}") from exc
    if n not in range(low, high+1) or str(n) != value:
        raise ValueError(f"{field} must be an integer from {low} to {high}")
    return n


def analyze(args):
    schedule = load_csv(args.assignment, FIELDS)
    responses = load_csv(args.ratings, ["trial_id","confidence","clarity","error_present"])
    if not schedule:
        raise ValueError("No scheduled observations")
    ids = {r["trial_id"] for r in schedule}
    entered = {}
    for row in responses:
        t = row["trial_id"]
        if not t or t not in ids or t in entered:
            raise ValueError("Unknown, repeated, or blank trial ID in ratings")
        answers = [row[k] for k in ("confidence","clarity","error_present")]
        if any(v is None for v in answers):
            raise ValueError("Incomplete CSV row")
        entered[t] = answers
    readers = sorted({r["reader_id"] for r in schedule})
    cases = sorted({r["case_id"] for r in schedule})
    nr, nc = len(readers), len(cases)
    if nr<2 or nc<2 or len(schedule)!=len(ids) or len(ids)!=2*nr*nc or "" in ids:
        raise ValueError("Incomplete, invalid or duplicate schedule")
    if "" in readers or "" in cases:
        raise ValueError("Blank reader or case ID")
    first = np.full(nr, -1)
    scores = np.full((nr,nc,2,3), np.nan)
    seen = set()
    for row in schedule:
        i, j = readers.index(row["reader_id"]), cases.index(row["case_id"])
        period = integer(row["period"],1,2,"period")
        arm = ARMS.index(row["condition"])
        if (i,j,arm) in seen:
            raise ValueError("Duplicate arm in reader-case pair")
        seen.add((i,j,arm))
        sequence = arm if period==1 else 1-arm
        if first[i] not in (-1,sequence):
            raise ValueError("Inconsistent reader sequence")
        first[i] = sequence
        ans = entered.get(row["trial_id"],["","",""])
        for k,v in enumerate(ans):
            if v!="":
                scores[i,j,arm,k] = integer(v,0 if k==2 else 1,1 if k==2 else 5,"rating")
    if int(first.sum()) != nr//2:
        raise ValueError("Design is not the specified balanced reader-level allocation")
    total = int(np.isfinite(scores).any(axis=3).sum())
    result = {"status":"no_observations" if not total else "observations_present",
              "scheduled_presentations":len(ids), "responses_with_any_rating":total,
              "n_readers_scheduled":nr,"n_cases_scheduled":nc,
              "available_by_arm": {arm:{name:int(np.isfinite(scores[:,:,a,k]).sum()) for k,name in
               enumerate(("confidence","clarity","error_present"))} for a,arm in enumerate(ARMS)}}
    if total:
        result["scale_distributions"] = {arm:{name:{str(v):int((scores[:,:,a,k]==v).sum()) for v in range(1,6)}
                                            for k,name in enumerate(("confidence","clarity"))}
                                      for a,arm in enumerate(ARMS)}
        conf = scores[:,:,:,0]
        mask = np.isfinite(conf).all(axis=2)
        diff = (conf[:,:,1]>=4).astype(float) - (conf[:,:,0]>=4).astype(float)
        result["complete_primary_pairs"] = int(mask.sum())
        if mask.all():
            estimate = float(diff.mean())
            rng = np.random.default_rng(args.seed)
            # Crossed reader/case sampling; retain reader sequence counts and both conditions.
            groups = [np.flatnonzero(first==a) for a in (0,1)]
            boot = np.empty(10000)
            for k in range(len(boot)):
                ri = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
                ci = rng.integers(0,nc,nc)
                boot[k] = diff[np.ix_(ri,ci)].mean()
            # Under the sharp null, keep period outcomes fixed, then permute reader sequences.
            by_period = diff.mean(axis=1) * (2*first-1)  # period 1 minus period 2
            n1 = int(first.sum())
            nperm = math.comb(nr,n1)
            exact = nperm <= 100000
            draws = combinations(range(nr),n1) if exact else (
                rng.choice(nr,n1,replace=False) for _ in range(100000))
            count = 0
            for seq in draws:
                val = (2*by_period[list(seq)].sum()-by_period.sum()) / nr
                count += abs(val) >= abs(estimate)-1e-12
            result["primary"] = {"endpoint":"difference in proportion of confidence ratings 4 or 5, attribution minus mask only",
                "estimate":estimate,"exploratory_crossed_bootstrap_percentile_95":np.quantile(boot,[.025,.975]).tolist(),
                "bootstrap_draws":10000,"randomization_p_two_sided":count/nperm if exact else (count+1)/100001,
                "randomization_method":"exact sequence assignments" if exact else "100000 Monte Carlo sequence assignments",
                "analysis_seed":args.seed}
        else:
            result["primary_status"]="Incomplete confidence panel; report missingness. No primary inference computed."
        agreements={}
        for a,arm in enumerate(ARMS):
            panel=scores[:,:,a,2]
            if not np.isfinite(panel).all():
                agreements[arm]={"status":"incomplete error-rating panel"}
                continue
            yes=panel.sum(axis=0); no=nr-yes
            observed=float(((yes*(yes-1)+no*(no-1))/(nr*(nr-1))).mean())
            prevalence=float(panel.mean()); expected=prevalence**2+(1-prevalence)**2
            agreements[arm]={"raw_pair_agreement":observed,"fleiss_kappa":(observed-expected)/(1-expected) if expected<1 else None}
        result["interreader_binary_error_agreement"]=agreements
    with args.out.open("x",encoding="utf-8") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
        handle.write("\n")
    print(result["status"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("allocate"); a.add_argument("--readers",required=True); a.add_argument("--cases",required=True)
    a.add_argument("--seed",type=int,required=True); a.add_argument("--out",type=Path,required=True)
    a=sub.add_parser("analyze"); a.add_argument("--assignment",required=True); a.add_argument("--ratings",required=True)
    a.add_argument("--seed",type=int,required=True); a.add_argument("--out",type=Path,required=True)
    args=p.parse_args(); (allocate if args.action=="allocate" else analyze)(args)
