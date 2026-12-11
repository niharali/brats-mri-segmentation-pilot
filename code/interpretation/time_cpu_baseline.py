"""Benchmark local four-contrast volume segmentation using the trusted fitted CPU forest."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import sys
import time

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))
from cpu_baseline import collect, load_inputs, write_rows


def cpu_model():
    path = Path('/proc/cpuinfo')
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith('model name') and ':' in line:
                return line.split(':',1)[1].strip()
    return platform.processor() or 'unspecified'


def timed_volume(paths, modalities, estimator):
    t0 = time.perf_counter_ns()
    features, support, _ = load_inputs(paths, modalities)
    voxels = features[support]
    t1 = time.perf_counter_ns()
    probabilities = estimator.predict_proba(voxels)
    labels = np.zeros(support.shape, dtype=np.uint8)
    labels[support] = estimator.classes_[np.argmax(probabilities,axis=1)]
    t2 = time.perf_counter_ns()
    return ((t1-t0)/1e6,(t2-t1)/1e6,(t2-t0)/1e6)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True,type=Path)
    parser.add_argument('--pilot-results',required=True,type=Path)
    parser.add_argument('--trusted-local-model',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    if (args.out/'timing_summary.json').exists():
        raise FileExistsError('Choose a new output path')
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.pilot_results/'split_manifest.csv').open(newline='') as handle:
        test_ids = sorted(x['subject'] for x in csv.DictReader(handle) if x['split']=='test')
    modalities=json.loads((args.pilot_results/'config.json').read_text())['modalities']
    cases=collect(args.data,modalities)
    model=joblib.load(args.trusted_local_model)
    # Exercise the full code path once before time collection, on one held-out scan.
    timed_volume(cases[test_ids[0]][1],modalities,model)
    rng=np.random.default_rng(20261213)
    fields=['read_and_prepare_ms','forest_and_decode_ms','total_ms']
    rows=[]
    for repeat in range(1,4):
        for subject in rng.permutation(test_ids):
            timings=timed_volume(cases[subject][1],modalities,model)
            rows.append({'repeat':repeat,'subject':subject,**dict(zip(fields,timings))})
    write_rows(args.out/'timing_by_case.csv',rows)
    summary={'subjects':len(test_ids),'timed_runs':len(rows),'passes_per_subject':3,
             'warmup':'one untimed local volume through the full code path',
             'input':'four NIfTI MRI volumes per visit, local filesystem, 3D stride-two grid',
             'timed_from':'first MRI input load','timed_to':'decoded volumetric segmentation in memory',
             'operating_context':'shared CPU, warmed process, file cache not flushed; descriptive wall time',
             'cpu_reported':cpu_model(),'model_threads':model.n_jobs,'visible_cpus':os.cpu_count(),
             'output_excludes':['reference masks','XAI work','disk output','network/API','clinical dashboard','GPU','quantum circuit'],
             'milliseconds_all_timed_runs':{f:{'median':float(np.median([r[f] for r in rows])),
                                                   'p95':float(np.quantile([r[f] for r in rows],.95)),
                                                   'min':float(np.min([r[f] for r in rows])),
                                                   'max':float(np.max([r[f] for r in rows]))}
                                            for f in fields}}
    (args.out/'timing_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
