"""Exact four-modality interventional Shapley values for the saved classical hybrid."""
import argparse,itertools,math,time,json
from pathlib import Path
from run_model import (MODS,WIDTH,SEED,load_case,patches,Model,collect,probabilities,partition,write_rows,
                       np,threadpool_limits)
from cpu_baseline import read_grid, match_grid,load_mask

def prepare_mri(paths):
    # The timed preprocessor is MRI-only. Reference mask loading is excluded.
    ref=None
    support=None
    channels=[]
    for mod in MODS:
        im,g=read_grid(paths[mod])
        if ref is None:ref=g
        else:match_grid(ref,g,mod)
        active=im!=0
        med=np.median(im[active])
        lo,hi=np.quantile(im[active],[.25,.75])
        im[active]=np.clip((im[active]-med)/max(hi-lo,1.e-6),-8,8)
        channels.append(im)
        support=active if support is None else (support|active)
    return np.stack(channels,-1),support,ref

def decompose(x,net):
    n=len(x)
    f=np.empty((n,16),'f')
    columns=np.arange(4)
    masks=np.arange(16)
    for subset in masks:
        enabled=(subset & (1<<columns))!=0
        if subset==0:
            f[:,0]=1-probabilities(net.forward(np.zeros_like(x[:1]))[0])[0,0]
        else:
            f[:,subset]=1-probabilities(net.forward(x*enabled)[0])[:,0]
    phi=np.zeros((n,4),'f')
    for i in columns:
        for mask in masks[(masks & (1<<i))==0]:
            s=int(mask).bit_count()
            coeff=math.factorial(s)*math.factorial(3-s)/24
            phi[:,i]+=coeff*(f[:,mask|(1<<i)]-f[:,mask])
    # Delete high signed contributions first. Average equally across all 24 orders for the control.
    rank=np.argsort(-phi,axis=1,kind='stable')
    remaining=np.full(n,15,dtype='i')
    seq=f[:,15].copy()*.5
    random=f[:,15].copy()*.5
    for k in (1,2,3):
        remaining-=1<<rank[:,k-1]
        seq+=f[np.arange(n),remaining]
        subsets=[m for m in masks if int(m).bit_count()==4-k]
        random+=f[:,subsets].mean(1)
    seq=(seq+.5*f[:,0])/4
    random=(random+.5*f[:,0])/4
    return f,phi,seq,random

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    ids=set(a.cases.read_text().splitlines())
    visits={s:v for s,v in collect(a.data,MODS).items() if v[0] in ids}
    if len(visits)!=len(ids):raise ValueError('Missing MRI series')
    _,test=partition(visits)
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    net=Model('hybrid',len(MODS),WIDTH,SEED)
    with np.load(a.weights,allow_pickle=False) as weights:
        for k,v in net.p.items(): v[:]=weights[k]
    by_subject,by_mod,samples=[],[],[]
    for sid in test:
        visit,paths=visits[sid]
        t=time.perf_counter()
        image,brain,ref=prepare_mri(paths)
        prep_s=time.perf_counter()-t
        ix=np.flatnonzero(brain)
        n=len(ix)
        target=load_mask(paths['seg'],ref).ravel()[ix]>0
        all_phi=np.empty((n,4),'f')
        original=np.empty(n,'f')
        deletion=np.empty((n,2),'f')
        worst_gap=0.
        t=time.perf_counter()
        for start in range(0,n,2048):
            sl=slice(start,start+2048)
            inp=patches(image,ix[sl])
            f,phi,seq,rand=decompose(inp,net)
            all_phi[sl]=phi;original[sl]=f[:,15]
            deletion[sl,0]=seq;deletion[sl,1]=rand
            base=float(f[0,0])
            worst_gap=max(worst_gap,float(np.max(np.abs((f[:,15]-base)-phi.sum(1)))))
        xai_s=time.perf_counter()-t
        by_subject.append({'subject':sid,'visit':visit,'brain_voxels':n,'mask_positive_voxels':int(target.sum()),
                           'empty_coalition_wt_prob':base,'max_shap_additivity_error':worst_gap,
                           'shap_descending_deletion_auc':float(deletion[:,0].mean()),'mean_random_order_deletion_auc':float(deletion[:,1].mean()),
                           'deletion_auc_difference_shap_minus_random':float((deletion[:,0]-deletion[:,1]).mean()),
                           'read_and_preprocess_mri_seconds':prep_s,'whole_grid_shap_and_deletion_seconds':xai_s,
                           'local_mri_to_explanation_and_deletion_seconds':prep_s+xai_s})
        for i,mod in enumerate(MODS):
            by_mod.append({'subject':sid,'modality':mod,'mean_abs_phi':float(np.abs(all_phi[:,i]).mean()),
                           'mean_signed_phi_tumor':float(all_phi[target,i].mean()) if target.any() else None,
                           'mean_signed_phi_nontumor':float(all_phi[~target,i].mean())})
        rng=np.random.default_rng(SEED+int(sid))
        for pos in rng.choice(n,min(128,n),replace=False):
            ijk=np.unravel_index(ix[pos],brain.shape)
            samples.append({'subject':sid,'grid_i':int(ijk[0]),'grid_j':int(ijk[1]),'grid_k':int(ijk[2]),
                            'original_wt_prob':float(original[pos]),'reference_wt':int(target[pos]),
                            'all_modalities_omitted_wt_prob':base,**{f'phi_{m}':float(all_phi[pos,j]) for j,m in enumerate(MODS)}})
    write_rows(out/'subject_explanation.csv',by_subject)
    write_rows(out/'modality_by_subject.csv',by_mod)
    write_rows(out/'examples_128_per_subject.csv',samples)
    summary={'n_test_subjects':len(by_subject),'evaluated_brain_voxels':sum(r['brain_voxels'] for r in by_subject),
             'sum_reference_wt_voxels':sum(r['mask_positive_voxels'] for r in by_subject),
             'max_additivity_error':max(r['max_shap_additivity_error'] for r in by_subject)}
    for name in ['shap_descending_deletion_auc','mean_random_order_deletion_auc','deletion_auc_difference_shap_minus_random']:
        summary['macro_'+name]=float(np.mean([r[name] for r in by_subject]))
    for name in ['read_and_preprocess_mri_seconds','whole_grid_shap_and_deletion_seconds','local_mri_to_explanation_and_deletion_seconds']:
        summary['median_'+name]=float(np.median([r[name] for r in by_subject]))
    summary['scope']='Four input contrasts as groups, fixed zero standardized intensity reference for each omitted channel, 16 coalitions, WT marginal probability at each brain voxel, single trained primary hybrid seed; all 24 random deletion orders averaged per voxel. Runtime includes local image reading, normalization, patch construction, all coalition predictions, Shapley decomposition and deletion arithmetic; excludes disk writes, network and UI.'
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)
if __name__=='__main__':
    with threadpool_limits(1):main()
