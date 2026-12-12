"""Fixed CPU reference for BraTS 2023 GLI; reports regional Dice per held-out subject.

Raw images are not included. Input paths may be nested. Source files must use the
BraTS-GLI-NNNNN-VVV-{t1c,t1n,t2f,t2w,seg}.nii[.gz] naming convention. The
command fails on duplicates or incompatible NIfTI grids rather than mixing cases.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import re
import struct
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix

PATTERN = re.compile(r'^(BraTS-GLI-(\d{5})-(\d{3}))-(t1c|t1n|t2f|t2w|seg)\.nii(\.gz)?$', re.I)
DTYPES = {2:'u1', 4:'i2', 8:'i4', 16:'f4', 64:'f8', 256:'i1', 512:'u2', 768:'u4'}
REGIONS = {'WT':[1,2,3], 'TC':[1,3], 'ET':[3]}
SEED = 20261211
GRID_STRIDE = 2
TRAIN_SAMPLES = 30000


def read_grid(path, *, stride=GRID_STRIDE):
    """Read one 3D NIfTI-1 image at the requested positive native-index stride."""
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")
    op = gzip.open if str(path).endswith('.gz') else open
    with op(path,'rb') as stream:
        hdr = stream.read(348)
        if len(hdr) != 348:
            raise ValueError(f'Short NIfTI header: {path.name}')
        endian = '<' if struct.unpack_from('<i', hdr)[0] == 348 else '>'
        def fields(fmt, offset):
            return struct.unpack_from(endian+fmt, hdr, offset)
        if fields('i',0)[0] != 348 or hdr[344:348] != b'n+1\0':
            raise ValueError(f'Expected single-file NIfTI-1: {path.name}')
        dims = fields('8h',40)
        if not (3 <= dims[0] <= 7 and all(x==1 for x in dims[4:1+dims[0]])):
            raise ValueError(f'Expected 3D volume: {path.name} {dims}')
        shape = tuple(dims[1:4])
        code, bits = fields('hh',70)
        if code not in DTYPES:
            raise ValueError(f'Unsupported NIfTI type: {code}')
        dtype = np.dtype(endian+DTYPES[code])
        if dtype.itemsize*8 != bits or any(x <= 0 or x > 1024 for x in shape):
            raise ValueError(f'Malformed dimensions or datatype: {path.name}')
        offset = int(fields('f',108)[0])
        if offset < 352:
            raise ValueError('Invalid NIfTI data offset')
        stream.seek(offset)
        expected = math.prod(shape)*dtype.itemsize
        data = stream.read(expected)
        if len(data)!=expected:
            raise ValueError(f'Truncated NIfTI: {path.name}')
        arr = np.frombuffer(data,dtype).reshape(shape,order='F')
        out = np.asarray(arr[::stride,::stride,::stride], dtype=np.float32).copy()
        slope, intercept = fields('2f',112)
        if np.isfinite(slope) and slope!=0:
            out = out*slope + intercept
        if not np.all(np.isfinite(out)):
            raise ValueError(f'Nonfinite intensities: {path.name}')
        # Match grid in physical space. Prefer sform when supplied.
        qcode,scode = fields('2h',252)
        zoom = fields('8f',76)
        if scode > 0:
            affine = np.asarray(fields('12f',280),dtype='f8').reshape(3,4)
        elif qcode > 0:
            b,c,d,tx,ty,tz=fields('6f',256)
            norm_sq=b*b+c*c+d*d
            a=np.sqrt(max(0.,1.-norm_sq))
            rot=Rotation.from_quat([b,c,d,a]).as_matrix()
            scales=[zoom[1],zoom[2],zoom[3]*(-1 if zoom[0]<0 else 1)]
            affine=np.column_stack((rot @ np.diag(scales), [tx,ty,tz]))
        else:
            raise ValueError(f'Missing voxel-to-world transform: {path.name}')
        return out, (shape, 'voxel-to-world', affine)


def match_grid(a,b,name):
    if a[0]!=b[0] or not np.allclose(a[2],b[2],rtol=0,atol=1e-4):
        raise ValueError('Mismatch in native grid/coordinate transform: '+name)


def collect(root,mods):
    visits = defaultdict(dict)
    for path in sorted(root.rglob('*.nii*')):
        match=PATTERN.fullmatch(path.name)
        if match:
            visit,subject,timepoint,kind,_ = match.groups()
            slot=visits[(subject,timepoint,visit)]
            if kind in slot: raise ValueError(f'Duplicate file {path.name}')
            slot[kind] = path
    subjects={}
    for (subject,_,visit),paths in sorted(visits.items()):
        if all(typ in paths for typ in [*mods,'seg']) and subject not in subjects:
            subjects[subject]=(visit,paths)
    return subjects


def load_inputs(paths,mods):
    channels=[]; reference=None; brain=None
    for modality in mods:
        image,grid=read_grid(paths[modality])
        if reference is None: reference=grid
        else: match_grid(reference,grid,modality)
        active = image!=0
        if active.sum()<100: raise ValueError('Insufficient image foreground')
        brain = active if brain is None else (brain|active)
        center=np.median(image[active])
        q25,q75=np.quantile(image[active],[.25,.75])
        scale=max(float(q75-q25),1e-6)
        standardized=np.zeros_like(image)
        standardized[active]=np.clip((image[active]-center)/scale,-8.,8.)
        channels += [standardized,gaussian_filter(standardized,1.),gaussian_filter(standardized,2.)]
    return np.stack(channels,axis=-1), brain, reference


def load_mask(path,ref):
    y,grid=read_grid(path)
    match_grid(ref,grid,path.name)
    if not np.isin(y,[0,1,2,3]).all(): raise ValueError(f'Unexpected label vocabulary in {path.name}')
    return y.astype('u1')


def write_rows(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)


def region_scores(y,p):
    cm=confusion_matrix(y.ravel(),p.ravel(),labels=[0,1,2,3])
    results={}
    for region,labels in REGIONS.items():
        overlap=int(cm[np.ix_(labels,labels)].sum())
        true=int(cm[labels,:].sum());pred=int(cm[:,labels].sum())
        results[region]={'reference_voxels':true,'predicted_voxels':pred,'intersection_voxels':overlap,
                         'dice':2*overlap/(true+pred) if true+pred>0 else None}
    return results,cm.tolist()


def calibration(y,probability):
    """Binary calibration for the WT event in the MRI-derived brain foreground."""
    error=0.
    rows=[]
    indicators=(y>0).astype(float)
    assignments=np.minimum((probability*10).astype(int),9)
    for i in range(10):
        member=(assignments==i)
        n=int(member.sum())
        if n:
            pr=float(probability[member].mean())
            obs=float(indicators[member].mean())
            error+=n*abs(pr-obs)/len(y)
        else:
            pr=None;obs=None
        rows.append({'bin':i,'lower':i/10,'upper':(i+1)/10,'n_voxels':n,'mean_probability':pr,'event_fraction':obs})
    return {'n_foreground_voxels':len(y),'n_positive_voxels':int(indicators.sum()),
            'wt_brier':float(np.mean((probability-indicators)**2)),'wt_ece_10':float(error)},rows


def partition(subjects):
    ids=sorted(subjects,key=lambda s:hashlib.sha256(f'{SEED}/{s}'.encode()).hexdigest())
    n_test=max(2,math.ceil(len(ids)/3))
    return ids[n_test:],ids[:n_test]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True,type=Path);parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--save-model',type=Path,help='Optional joblib file for matching follow-up inference')
    parser.add_argument('--modalities',nargs='+',choices=['t1c','t2f','t2w','t1n'],default=['t1c','t2f'])
    args=parser.parse_args()
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists(): raise ValueError('Choose a fresh output folder.')
    subjects=collect(args.data,args.modalities)
    if len(subjects)<4: raise ValueError('At least four independent, complete subjects required')
    train,test = partition(subjects)
    split=[{'subject':s,'visit':subjects[s][0],'split':role}
           for role,ids in [('train',train),('test',test)] for s in ids]
    write_rows(out/'split_manifest.csv',split)
    config={'modalities':args.modalities,'seed':SEED,'grid_stride_each_axis':GRID_STRIDE,
            'base_sampling':'uniform without replacement up to 30000 foreground voxels per training subject',
            'enrichment':'additional unique sample up to 1200 foreground voxels per nonzero reference label per training subject',
            'trees':40,'max_depth':16,'min_samples_leaf':10,'brain_support':'union of nonzero image voxels',
            'classes':[0,1,2,3],'regions':REGIONS,'dice_empty_both':'NA omitted from regional mean',
            'calibration':'Whole tumor binary Brier and equal-width 10-bin ECE per held-out subject, over nonzero MR foreground only; plain macro means across subjects, uncalibrated forest probabilities',
            'grid':'native index 0 then every other voxel in each axis; integer label samples',
            'split':'independent participant IDs; earliest complete available visit; SHA256 rank of seed/subject, first max(2,ceil(n/3)) for test',
            'features':'each channel robust-centered and scaled on that image foreground, clipped to [-8,8], plus Gaussian-smoothed copies with SD 1 and 2 working-grid voxels',
            'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__}}
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    t=time.monotonic()
    features=[];labels=[]
    for s in train:
        _,paths=subjects[s]
        x,brain,grid=load_inputs(paths,args.modalities)
        y=load_mask(paths['seg'],grid)
        rng=np.random.default_rng(SEED+int(s))
        idf=np.flatnonzero(brain)
        choice=[rng.choice(idf,size=min(TRAIN_SAMPLES,len(idf)),replace=False)]
        for label in (1,2,3):
            idc=np.flatnonzero(brain&(y==label))
            if len(idc): choice.append(rng.choice(idc,min(len(idc),1200),replace=False))
        selected=np.unique(np.concatenate(choice))
        features.append(x.reshape(-1,x.shape[-1])[selected]); labels.append(y.ravel()[selected])
    X=np.concatenate(features);Y=np.concatenate(labels)
    model=ExtraTreesClassifier(n_estimators=40,max_depth=16,min_samples_leaf=10,max_features='sqrt',n_jobs=2,random_state=SEED)
    model.fit(X,Y)
    if args.save_model:
        import joblib
        args.save_model.parent.mkdir(exist_ok=True,parents=True)
        temp=args.save_model.with_suffix('.writing')
        joblib.dump(model,temp,compress=2)
        temp.replace(args.save_model)
    results=[]; matrices={}; cal_cases=[]; cal_bins=[]
    for s in test:
        visit,paths=subjects[s]
        x,brain,grid=load_inputs(paths,args.modalities)
        pred=np.zeros(brain.shape,dtype='u1')
        # Inference operates across the image foreground, before the reference mask is opened.
        probability=model.predict_proba(x[brain])
        pred[brain]=model.classes_[probability.argmax(axis=1)]
        wt_probability=probability[:,model.classes_>0].sum(axis=1).clip(0.,1.)
        y=load_mask(paths['seg'],grid)
        scores,bins=calibration(y[brain],wt_probability)
        cal_cases.append({'subject':s,**scores})
        cal_bins.extend([{'subject':s,**b} for b in bins])
        scored,cm=region_scores(y,pred); matrices[s]=cm
        for r,m in scored.items(): results.append({'subject':s,'visit':visit,'region':r,**m})
    write_rows(out/'heldout_counts.csv',results)
    write_rows(out/'heldout_calibration.csv',cal_cases)
    write_rows(out/'heldout_calibration_bins.csv',cal_bins)
    (out/'confusion_by_subject.json').write_text(json.dumps(matrices,indent=2)+'\n')
    summary={}
    for region in REGIONS:
        d=[v['dice'] for v in results if v['region']==region and v['dice'] is not None]
        ci=None
        if len(d) >= 5:
            rng=np.random.default_rng(SEED)
            boot=rng.choice(d,size=(2000,len(d)),replace=True).mean(1)
            ci=np.quantile(boot,[.025,.975]).tolist()
        summary[region]={'n_defined':len(d),'mean':float(np.mean(d)) if d else None,'median':float(np.median(d)) if d else None,'mean_ci_95_subject_bootstrap_percentile':ci}
    report={'model':'ExtraTrees voxel classifier, fixed CPU reference','n_train_subjects':len(train),'n_test_subjects':len(test),
            'n_training_voxels':int(len(Y)),'label_counts_training':np.bincount(Y,minlength=4).tolist(),
            'subject_macro_dice':summary,'subject_macro_whole_tumor_calibration':{
                'brier':float(np.mean([x['wt_brier'] for x in cal_cases])),
                'ece_10_bins':float(np.mean([x['wt_ece_10'] for x in cal_cases]))},
            'bootstrap':'2000 resamples of held-out subjects, percentile 95%, fixed SEED; omit when under five defined subjects','run_seconds_including_io':round(time.monotonic()-t,2),
            'scope':'Selected local cases only; exploratory Dice on a fixed 2x subsampled grid; no independent validation cohort or hyperparameter selection.'}
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
