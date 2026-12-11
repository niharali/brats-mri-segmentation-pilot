"""Train and evaluate one axial patch segmenter on a fixed independent-subject split."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import argparse,hashlib,json,platform,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pilot'))
from cpu_baseline import collect,read_grid,match_grid,load_mask,partition,region_scores,write_rows,calibration
from networks import Model

MODELS=['cnn','transformer','hybrid','hybrid_classical','hybrid_vqc']
MODS=['t1c','t1n','t2f','t2w']
SEED=20261211
WIDTH=12
EPOCHS=8
PER_BRAIN=2000
PER_TUMOR_CLASS=150
MINIBATCH=256
LEARNING_RATE=.003

def load_case(paths):
    channels=[]
    brain=None
    ref=None
    for name in MODS:
        im,grid=read_grid(paths[name])
        if ref is None: ref=grid
        else: match_grid(ref,grid,name)
        active=im!=0
        center=np.median(im[active])
        lo,hi=np.quantile(im[active],[.25,.75])
        im[active]=np.clip((im[active]-center)/max(hi-lo,1.e-6),-8,8)
        channels.append(im)
        brain=active if brain is None else (brain|active)
    return np.stack(channels,-1),brain,load_mask(paths['seg'],ref)

def patches(image,indices):
    ii,jj,kk=np.unravel_index(indices,image.shape[:3])
    return np.stack([image[np.clip(ii+i,0,image.shape[0]-1),np.clip(jj+j,0,image.shape[1]-1),kk]
                     for i in (-1,0,1) for j in (-1,0,1)],axis=1)

def training_cases(visits,train):
    X,Y=[],[]
    for sid in train:
        image,brain,mask=load_case(visits[sid][1])
        rng=np.random.default_rng(SEED+int(sid))
        bi=np.flatnonzero(brain)
        choices=[rng.choice(bi,min(PER_BRAIN,len(bi)),replace=False)]
        for label in (1,2,3):
            ix=np.flatnonzero(brain & (mask==label))
            if len(ix): choices.append(rng.choice(ix,min(PER_TUMOR_CLASS,len(ix)),replace=False))
        selected=np.unique(np.concatenate(choices))
        X.append(patches(image,selected))
        Y.append(mask.ravel()[selected])
    return np.concatenate(X),np.concatenate(Y)

def probabilities(logit):
    p=np.exp(logit-logit.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--data',type=Path,required=True)
    a.add_argument('--cases',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--model',choices=MODELS,required=True)
    a.add_argument('--seed',type=int,default=SEED,help='Model/optimization seed; fixes subject split and voxel samples separately')
    args=a.parse_args()
    out=args.out
    if (out/'summary.json').exists(): raise ValueError('Choose an unused output path')
    out.mkdir(parents=True,exist_ok=True)
    ids=[s.strip() for s in args.cases.read_text().splitlines() if s.strip()]
    visits={s:v for s,v in collect(args.data,MODS).items() if v[0] in ids}
    if len(visits)!=len(ids): raise ValueError(f'Expected {len(ids)} unique subjects/visits; found {len(visits)}')
    train,test=partition(visits)
    write_rows(out/'split.csv',[dict(subject=s,visit=visits[s][0],split=k) for k,split in [('train',train),('test',test)] for s in split])
    spec={'name':args.model,'modalities':MODS,'labels':[0,1,2,3],'sample_seed':SEED,'model_seed':args.seed,'epochs':EPOCHS,
          'width':WIDTH,'subject_uniform_foreground_train_samples':PER_BRAIN,'additional_per_tumor_class_train_samples':PER_TUMOR_CLASS,
          'minibatch':MINIBATCH,'lr':LEARNING_RATE,'optimizer':'Adam beta1=.9 beta2=.999 eps=1e-8, no weight decay',
          'sample_grid':'native origin and every second voxel along all 3 axes',
          'normalized_input':'each MRI per-subject nonzero median and IQR, clipped +/-8; 3x3 axial tile on sampled grid; edge padding',
          'inference':'full nonzero union-of-modalities support; zero segmentation outside; masks used only for scoring at inference',
          'cpu_threads_blas':1,'python':platform.python_version(),'numpy':np.__version__,'machine':platform.machine(),
          'processor':next((l.split(':')[-1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),platform.processor()) if Path('/proc/cpuinfo').exists() else platform.processor(),
          'settings_selection':'fixed before pilot; no validation split, hyperparameter search, early stop or test-time tuning',
          'cases_sha256':hashlib.sha256(args.cases.read_bytes()).hexdigest()}
    (out/'protocol.json').write_text(json.dumps(spec,indent=2)+'\n')
    X,Y=training_cases(visits,train)
    model=Model(args.model,len(MODS),WIDTH,args.seed)
    rng=np.random.default_rng(args.seed)
    history=[]
    st=time.perf_counter()
    for epoch in range(EPOCHS):
        ix=rng.permutation(len(Y))
        value=0.
        for start in range(0,len(ix),MINIBATCH):
            idx=ix[start:start+MINIBATCH]
            value+=len(idx)*model.learn(X[idx],Y[idx],LEARNING_RATE)
        history.append({'epoch':epoch+1,'loss':value/len(Y)})
    train_seconds=time.perf_counter()-st
    np.savez_compressed(out/'weights.npz',**model.p)
    write_rows(out/'training_loss.csv',history)
    rows,cal_rows,timings=[],[],[]
    for sid in test:
        t=time.perf_counter()
        image,brain,mask=load_case(visits[sid][1])
        prep=time.perf_counter()-t
        ix=np.flatnonzero(brain)
        yp=np.zeros(mask.shape,dtype='u1')
        pred=np.zeros(len(ix),'u1')
        pwt=np.empty(len(ix),'f')
        t=time.perf_counter()
        for j in range(0,len(ix),2048):
            sl=slice(j,j+2048)
            x=patches(image,ix[sl])
            p=probabilities(model.forward(x)[0])
            pred[sl]=p.argmax(1)
            pwt[sl]=1-p[:,0]
        elapsed=time.perf_counter()-t
        yp.ravel()[ix]=pred
        regions,_=region_scores(mask,yp)
        for region,counts in regions.items():
            rows.append({'subject':sid,'visit':visits[sid][0],'model':args.model,'region':region,**counts})
        cal,_=calibration(mask.ravel()[ix],pwt)
        cal_rows.append({'subject':sid,'model':args.model,**cal})
        timings.append({'subject':sid,'model':args.model,'n_support_voxels':len(ix),'load_normalize_and_mask_seconds':prep,
                        'patch_extraction_forward_softmax_seconds':elapsed})
    write_rows(out/'heldout_regions.csv',rows)
    write_rows(out/'heldout_calibration.csv',cal_rows)
    write_rows(out/'timings.csv',timings)
    summary={'model':args.model,'train_subjects':len(train),'test_subjects':len(test),'train_voxels':len(Y),
             'train_voxel_label_counts':dict(enumerate(np.bincount(Y,minlength=4).tolist())),
             'parameters':sum(v.size for v in model.p.values()),'epochs':EPOCHS,'model_seed':args.seed,
             'training_wall_seconds':train_seconds,'regional_macro_dice':{},
             'mean_subject_wt_brier':float(np.mean([r['wt_brier'] for r in cal_rows])),
             'mean_subject_wt_ece10':float(np.mean([r['wt_ece_10'] for r in cal_rows])),
             'median_subject_patch_to_prediction_seconds':float(np.median([r['patch_extraction_forward_softmax_seconds'] for r in timings]))}
    for region in ('WT','TC','ET'):
        vals=[r['dice'] for r in rows if r['region']==region and r['dice'] is not None]
        summary['regional_macro_dice'][region]=float(np.mean(vals)) if vals else None
    temp=out/'summary.json.tmp'
    temp.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    temp.replace(out/'summary.json')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    with threadpool_limits(1): main()
