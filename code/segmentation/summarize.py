"""Create subject-paired seed-averaged summaries. Run after all 25 fits finish."""
import csv,itertools,json
from pathlib import Path
import numpy as np
import argparse
ROOT=Path(__file__).resolve().parent
SEEDS=[20261211,1,2,3,4]
MODELS=['cnn','transformer','hybrid','hybrid_classical','hybrid_vqc']
REGIONS=['WT','TC','ET']

def records(path):
    with path.open() as f:return list(csv.DictReader(f))
def write(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def collect_outputs():
    points={}; sums=[]
    for seed in SEEDS:
        for name in MODELS:
            folder=ROOT/'results'/name if seed==SEEDS[0] else ROOT/'sensitivity'/f'seed_{seed}'/name
            s=json.loads((folder/'summary.json').read_text())
            if s['model_seed']!=seed or s['model']!=name:raise ValueError('Mismatched model or seed')
            sums.append({'seed':seed,'model':name,'params':s['parameters'],'train_voxels':s['train_voxels'],
                **s['regional_macro_dice'],'wt_brier':s['mean_subject_wt_brier'],'wt_ece10':s['mean_subject_wt_ece10'],
                'training_sec':s['training_wall_seconds'],'median_volume_prediction_sec':s['median_subject_patch_to_prediction_seconds']})
            for r in records(folder/'heldout_regions.csv'):
                points[(seed,name,r['subject'],r['region'])]=float(r['dice']) if r['dice'] else np.nan
    return points,sums

def main():
    points,sums=collect_outputs()
    write(ROOT/'all_runs.csv',sums)
    subjects=sorted(set(k[2] for k in points))
    means=[]
    for name in MODELS:
        rows=[r for r in sums if r['model']==name]
        out={'model':name,'n_seeds':len(rows),'trainable_parameters':rows[0]['params']}
        for key in ['WT','TC','ET','wt_brier','wt_ece10','training_sec','median_volume_prediction_sec']:
            out[key+'_mean']=np.mean([r[key] for r in rows])
            out[key+'_min']=min(r[key] for r in rows)
            out[key+'_max']=max(r[key] for r in rows)
        means.append(out)
    write(ROOT/'model_means_across_seeds.csv',means)
    pairs=[];dists=[]
    for reg in REGIONS:
        delta=[]
        for sid in subjects:
            sub=[points[(seed,'hybrid_vqc',sid,reg)]-points[(seed,'hybrid_classical',sid,reg)] for seed in SEEDS]
            finite=np.asarray(sub)[np.isfinite(sub)]
            if len(finite)!=len(SEEDS):
                raise ValueError('Missing pair: requires prespecified handling')
            val=np.mean(finite)
            dists.append({'subject':sid,'region':reg,'five_seed_mean_paired_delta':val})
            delta.append(val)
        delta=np.array(delta)
        rng=np.random.default_rng(20261211)
        bootstrap=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
        choices=np.array(list(itertools.product([-1,1],repeat=len(delta))))
        p=(np.abs((choices*delta).mean(1)) >= abs(delta.mean())-1.e-12).mean()
        pairs.append({'region':reg,'direction':'simulated VQC minus parameter-matched classical head',
                      'subjects':len(delta),'training_seeds':len(SEEDS),'mean_delta':delta.mean(),
                      'ci95_low':np.quantile(bootstrap,.025),'ci95_high':np.quantile(bootstrap,.975),
                      'exact_paired_signflip_p':p,'holm_p':0.})
    prior=0.
    for i,row in enumerate(sorted(pairs,key=lambda r:r['exact_paired_signflip_p'])):
        prior=max(prior,min(1.,(len(pairs)-i)*row['exact_paired_signflip_p']))
        row['holm_p']=prior
    write(ROOT/'paired_deltas_by_subject.csv',dists)
    write(ROOT/'paired_head_comparison.csv',pairs)
    print(pairs)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT,help='Directory containing results and sensitivity subdirectories')
    ROOT=parser.parse_args().root.resolve()
    main()
