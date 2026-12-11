"""Held-out WT patch saliency: signed gradient-times-input and cumulative deletion."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'segmentation'))
from networks import Model
from run_model import load_case, collect, patches, probabilities, MODS, write_rows
EPSILON=0.005
N_SAMPLES=96
RANDOM_ORDERS=16
SEED=20261212


def wt(model,tiles):
    return 1.-probabilities(model.forward(tiles)[0])[:,0].astype('f8')


def ranks_from_local_derivatives(model, tiles):
    # d/dt p_WT(x0,...,(1+t)*x_j,...,x8)|t=0 =
    # sum_c x[j,c] * partial p_WT / partial x[j,c].
    score=np.empty((len(tiles),9))
    for j in range(9):
        upper,lower=tiles.copy(),tiles.copy()
        upper[:,j,:] *= 1+EPSILON
        lower[:,j,:] *= 1-EPSILON
        score[:,j]=(wt(model,upper)-wt(model,lower))/(2*EPSILON)
    return np.argsort(-score,axis=1,kind='stable'), score


def deletion_curve(model, tiles, order):
    values=[wt(model,tiles)]
    current=tiles.copy()
    rows=np.arange(len(tiles))
    for j in range(9):
        current[rows,order[:,j],:]=0.
        values.append(wt(model,current))
    return np.stack(values,axis=1)


def area(curve):
    return np.mean((curve[:,:-1]+curve[:,1:])*.5,axis=1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--model',type=Path,default=HERE.parent/'segmentation/results/hybrid')
    p.add_argument('--out',type=Path,default=HERE/'results')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    spec=json.loads((args.model/'protocol.json').read_text())
    if spec['name']!='hybrid' or spec['modalities']!=MODS:
        raise ValueError('Expected classical CNN–attention hybrid with matching input channels.')
    net=Model('hybrid',len(MODS),spec['width'],spec['model_seed'])
    random_net=Model('hybrid',len(MODS),spec['width'],SEED)
    weights=args.model/'weights.npz'
    with np.load(weights,allow_pickle=False) as w:
        if set(w.files)!=set(net.p): raise ValueError('Checkpoint parameters mismatch architecture')
        for k in w.files:
            net.p[k][...]=w[k]
    visits=collect(args.data,MODS)
    with (args.model/'split.csv').open() as f:
        split=[r for r in csv.DictReader(f) if r['split']=='test']
    bysubject=[]; bypatch=[]; curves=[]
    for row in split:
        s=row['subject']; rng=np.random.default_rng(SEED+int(s))
        if visits[s][0]!=row['visit']: raise ValueError('Mismatch in visit identity')
        img,brain,_=load_case(visits[s][1])
        foreground=np.flatnonzero(brain); positives=[]
        for start in range(0,len(foreground),2048):
            indices=foreground[start:start+2048]
            positive=wt(net,patches(img,indices)) >= .5
            positives.append(indices[positive])
        candidates=np.concatenate(positives)
        if len(candidates)==0:
            raise ValueError('No eligible predicted-positive patch for '+s)
        selected=np.sort(rng.choice(candidates,min(N_SAMPLES,len(candidates)),replace=False))
        tiles=patches(img,selected)
        rank,score=ranks_from_local_derivatives(net,tiles)
        ranrank,ranscore=ranks_from_local_derivatives(random_net,tiles)
        trained=deletion_curve(net,tiles,rank)
        randomweight=deletion_curve(net,tiles,ranrank)
        randomcurves=[]
        for _ in range(RANDOM_ORDERS):
            order=np.argsort(rng.random((len(tiles),9)),axis=1)
            randomcurves.append(deletion_curve(net,tiles,order))
        shuffled=np.mean(randomcurves,axis=0)
        # Position-only control: center first, remaining tokens in a random order.
        centercurves=[]
        for _ in range(RANDOM_ORDERS):
            values=rng.random((len(tiles),9)); values[:,4]=-1.
            centercurves.append(deletion_curve(net,tiles,np.argsort(values,axis=1)))
        center=np.mean(centercurves,axis=0)
        # Average-rank Spearman for each patch, excluding undefined constant vectors.
        rs,rt=rankdata(score,axis=1),rankdata(ranscore,axis=1)
        rs-=rs.mean(1,keepdims=True); rt-=rt.mean(1,keepdims=True)
        denom=(np.sum(rs**2,axis=1)*np.sum(rt**2,axis=1))**.5
        rho=np.divide(np.sum(rs*rt,axis=1),denom,out=np.full(len(rs),np.nan),where=denom>0)
        vals={'trained_derivative':trained,'random_order':shuffled,'random_weight_derivative':randomweight,'center_first':center}
        auc={k:area(v) for k,v in vals.items()}
        for i,idx in enumerate(selected):
            bypatch.append({'subject':s,'flat_stride2_xyz_index':int(idx),'p_wt':trained[i,0],
                            'trained_order':','.join(map(str,rank[i])),'random_weight_order':','.join(map(str,ranrank[i])),
                            **{f'{k}_auc':v[i] for k,v in auc.items()}})
        for k,values in vals.items():
            for j,v in enumerate(values.mean(0)):
                curves.append({'subject':s,'ranking':k,'tokens_removed':j,'removed_fraction':j/9,'mean_wt_probability':v})
        bysubject.append({'subject':s,'eligible_predicted_positive':len(candidates),'n_patches':len(tiles),
            **{f'{k}_auc':v.mean() for k,v in auc.items()},
            'random_minus_trained_auc':np.mean(auc['random_order']-auc['trained_derivative']),
            'center_minus_trained_auc':np.mean(auc['center_first']-auc['trained_derivative']),
            'random_weight_minus_trained_auc':np.mean(auc['random_weight_derivative']-auc['trained_derivative']),
            'mean_trained_vs_randomweight_spearman':float(np.nanmean(rho)),'defined_patch_spearman':int(np.isfinite(rho).sum()),
            'fraction_center_ranked_first':float(np.mean(rank[:,0]==4))})
    write_rows(args.out/'subject_scores.csv',bysubject)
    write_rows(args.out/'deletion_curves.csv',curves)
    write_rows(args.out/'patch_scores.csv',bypatch)
    fields=[k for k in bysubject[0] if k.endswith('auc') or 'spearman' in k and not k.startswith('defined') or k=='fraction_center_ranked_first']
    avg={k:float(np.mean([s[k] for s in bysubject])) for k in fields}
    delta=np.array([s['random_minus_trained_auc'] for s in bysubject])
    rng=np.random.default_rng(SEED)
    quant=np.percentile(rng.choice(delta,size=(2000,len(delta)),replace=True).mean(1),[2.5,97.5])
    summary={'architecture':spec['name'],'checkpoint_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
             'model_seed':spec['model_seed'],'analysis_seed':SEED,'subjects':len(split),'analyzed_patches':len(bypatch),
             'n_eligible_predicted_positive':sum(r['eligible_predicted_positive'] for r in bysubject),
             'equal_weight_subject_means':avg,'random_minus_trained_2000_subject_bootstrap_percentile_95ci':quant.tolist(),
             'subjects_with_lower_trained_auc_than_random_order':int((delta>0).sum()),
             'subjects_with_lower_trained_auc_than_center_first':sum(bool(r['center_minus_trained_auc']>0) for r in bysubject),
             'subjects_with_lower_trained_auc_than_random_weights':sum(bool(r['random_weight_minus_trained_auc']>0) for r in bysubject),
             'selection':'Up to 96 uniform random patches whose trained model whole tumor probability >= 0.5 per subject from full MRI-derived foreground; ground-truth label not used',
             'ranking':'signed directional gradient-times-input approximation (central multiplicative step 0.005) of WT probability per token, all four channels jointly',
             'deletion':'set selected tokens to zero in standardized space, cumulatively 0 through 9; calculate trapezoidal area under the probability curve on [0,1]. Lower AUC indicates faster confidence loss.',
             'controls':'16 random permutations per patch; untrained independent same-architecture checkpoint rankings on original inputs; center-first averaged over 16 random orderings of remaining tokens. Evaluate all deletions with original trained network.'}
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    with threadpool_limits(1): main()
