"""Fit a prespecified small volumetric U-Net and score original and same-source extension folds."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'segmentation'))
sys.path.insert(0,str(ROOT/'unseen_evaluation'))
from run_model import MODS,collect,load_case,region_scores,write_rows
from evaluate import select_extra
from volume_net import VolumeNet
from check_gradients import check

SEED=20261212
CROP=20
MARGIN=6
BATCH=2
EPOCHS=10
TILE=32


def read_table(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))


def file_digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def get_crops(data,records,rng):
    examples=[];labels=[];active=[]
    for r in records:
        label=r['subject'];visit,paths=data[label]
        if visit!=r['visit']: raise ValueError('Visit mismatch')
        image,support,mask=load_case(paths)
        foreground=np.flatnonzero(support);any_tumor=np.flatnonzero(support&(mask>0))
        tumor_fallback=any_tumor if len(any_tumor) else foreground
        chosen=list(rng.choice(foreground,size=6,replace=False))
        for subtype in (1,2,3):
            group=np.flatnonzero(support & (mask==subtype))
            chosen.extend(rng.choice(group if len(group) else tumor_fallback,size=2,replace=(len(group)==1)))
        for point in chosen:
            center=np.array(np.unravel_index(point,support.shape))
            start=2*(np.clip(center-CROP//2,0,np.array(support.shape)-CROP)//2)
            extent=tuple(slice(q,q+CROP) for q in start)
            middle=tuple(slice(q+MARGIN,q+CROP-MARGIN) for q in start)
            examples.append(image[extent].copy());labels.append(mask[middle].copy())
            active.append(support[middle].copy())
    return np.stack(examples),np.stack(labels),np.stack(active)


def fit(data,train):
    rng=np.random.default_rng(SEED)
    x,y,support=get_crops(data,train,rng)
    counts=np.bincount(y[support],minlength=4)
    if np.any(counts==0): raise ValueError('Training sample missing a class')
    weights=(1/np.sqrt(counts)).astype('f')
    model=VolumeNet(SEED)
    m={k:np.zeros_like(v) for k,v in model.p.items()}
    v={k:np.zeros_like(a) for k,a in model.p.items()}
    losslog=[];step=0
    for epoch in range(EPOCHS):
        losses=[];order=rng.permutation(len(x))
        for j in range(0,len(x),BATCH):
            idx=order[j:j+BATCH]
            logits,cache=model.forward(x[idx],training=True)
            central=(slice(None),slice(MARGIN,-MARGIN),slice(MARGIN,-MARGIN),slice(MARGIN,-MARGIN))
            z=logits[central].reshape(-1,4).copy()
            target=y[idx].ravel();w=weights[target]*support[idx].ravel()
            if w.sum()==0: continue
            w/=w.sum()
            z-=z.max(1,keepdims=True);probs=np.exp(z);probs/=probs.sum(1,keepdims=True)
            losses.append(float(-np.sum(w*np.log(np.maximum(probs[np.arange(len(z)),target],1e-20)))))
            probs[np.arange(len(z)),target]-=1
            grad=np.zeros_like(logits)
            grad[central]=(probs*w[:,None]).reshape(grad[central].shape)
            gradients=model.backward(grad,cache);step+=1
            for key,param in model.p.items():
                g=gradients[key]
                m[key]=.9*m[key]+.1*g;v[key]=.999*v[key]+.001*g*g
                param-=.003*(m[key]/(1-.9**step))/(np.sqrt(v[key]/(1-.999**step))+1e-8)
        mean=float(np.mean(losses))
        if not np.isfinite(mean): raise ValueError('Non-finite training loss')
        losslog.append(dict(epoch=epoch+1,mean_minibatch_weighted_loss=mean))
        print('epoch',epoch+1,'loss',mean,flush=True)
    return model,losslog,counts


def predict(model,im,support):
    out=np.zeros(support.shape,'u1')
    for ix in np.ndindex(*np.ceil(np.array(out.shape)/TILE).astype(int)):
        start=np.array(ix)*TILE; stop=np.minimum(start+TILE,np.array(out.shape))
        center=tuple(slice(a,b) for a,b in zip(start,stop))
        if not support[center].any(): continue
        lo=np.maximum(0,start-MARGIN);hi=np.minimum(np.array(out.shape),stop+MARGIN)
        border=tuple(slice(a,b) for a,b in zip(lo,hi))
        inner=tuple(slice(a,b) for a,b in zip(start-lo,stop-lo))
        out[center]=model.forward(im[border][None])[0][inner].argmax(-1)
    out[~support]=0
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('train','original-test','extension'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    protocol_digest=file_digest(HERE/'protocol.json')
    gradient=check()
    visits=read_table(ROOT/'segmentation/results/hybrid/split.csv')
    train=[r for r in visits if r['split']=='train'];test=[r['visit'] for r in visits if r['split']=='test']
    ext,_=select_extra()
    if len(train)!=16 or len(test)!=8 or len(ext)!=16:raise ValueError('Unexpected study split')
    train_data=collect(args.train,MODS)
    native_hashes={(r['visit'],r['modality']):r['sha256'] for r in read_table(ROOT/'reproduce/verified_files.csv')}
    for source, selected in [(train_data,[r['visit'] for r in train]),(collect(args.original_test,MODS),test)]:
        for visit in selected:
            name,paths=source[visit.split('-')[2]]
            if name!=visit or any(file_digest(paths[k])!=native_hashes[visit,k] for k in [*MODS,'seg']):
                raise ValueError('Data differs from archived pilot')
    with threadpool_limits(1):
        model,history,counts=fit(train_data,train)
        np.savez_compressed(args.out/'weights.npz',**model.p)
        write_rows(args.out/'training_loss.csv',history)
        summary={};rows=[]
        for fold,directory,keys in [('original',args.original_test,test),('extension',args.extension,ext)]:
            d=collect(directory,MODS);foldrows=[]
            for visit in keys:
                sid=visit.split('-')[2];name,paths=d[sid]
                if name!=visit:raise ValueError('Incorrect scoring visit')
                image,support,y=load_case(paths);pred=predict(model,image,support)
                scores,_=region_scores(y,pred)
                foldrows.extend(dict(fold=fold,subject=sid,visit=visit,region=region,**entry) for region,entry in scores.items())
            rows.extend(foldrows)
            summary[fold]={region:float(np.mean([r['dice'] for r in foldrows if r['region']==region and r['dice'] is not None])) for region in ('WT','TC','ET')}
            print(fold,summary[fold],flush=True)
        write_rows(args.out/'heldout_regions.csv',rows)
    report=dict(protocol_sha256=protocol_digest,fitted_checkpoint_sha256=file_digest(args.out/'weights.npz'),
                train_subjects=16,train_cubes=192,cube_width=20,central_scored_width=8,training_target_counts=counts.tolist(),
                trainable_parameters=sum(p.size for p in model.p.values()),gradient_check=gradient,
                seed=SEED,epochs=EPOCHS,original_test=8,same_source_extension=16,subject_macro_dice=summary)
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
