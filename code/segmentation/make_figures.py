"""Plot measured comparisons and one preselected explanatory image without source MRI intensities."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from explain_neural import decompose,prepare_mri
from run_model import MODS,WIDTH,SEED,read_grid,collect,partition,patches,probabilities,Model,load_mask,np

def numeric():
    folder=Path(__file__).resolve().parent
    fig,ax=plt.subplots(1,2,figsize=(10,3.6),gridspec_kw={'width_ratios':[1.7,1]},layout='constrained')
    names=['cnn','transformer','hybrid','hybrid_classical','hybrid_vqc']
    labels=['CNN','Attention','Hybrid','Classical head','Circuit head']
    rows=list(csv.DictReader((folder/'model_means_across_seeds.csv').open()))
    for j,(reg,col) in enumerate(zip(['WT','TC','ET'],['#286B85','#CE6929','#67538B'])):
        x=np.arange(5)+.14*(j-1)
        mean=np.array([float(r[f'{reg}_mean']) for r in rows])
        lo=np.array([float(r[f'{reg}_min']) for r in rows])
        hi=np.array([float(r[f'{reg}_max']) for r in rows])
        ax[0].errorbar(x,mean,yerr=np.stack([mean-lo,hi-mean]),label=reg,color=col,fmt='o',capsize=3,markersize=4)
    ax[0].set_xticks(np.arange(5),labels,rotation=18,ha='right')
    ax[0].set_ylabel('Mean participant Dice')
    ax[0].legend(ncols=3,frameon=False,fontsize=8)
    ax[0].set_title('A   Segmentation on eight held-out participants',loc='left',fontsize=10)
    pairs=list(csv.DictReader((folder/'paired_head_comparison.csv').open()))
    for i,row in enumerate(pairs):
        ave,lo,hi=[float(row[k]) for k in ['mean_delta','ci95_low','ci95_high']]
        ax[1].errorbar(ave,2-i,xerr=[[ave-lo],[hi-ave]],fmt='o',color='#353535',capsize=4)
    ax[1].axvline(0,ls='--',color='gray',lw=1)
    ax[1].set_yticks([0,1,2],['ET','TC','WT'])
    ax[1].set_ylim(-.6,2.6)
    ax[1].set_xlabel('Dice difference (circuit minus classical)')
    ax[1].set_title('B   Matched head comparison',loc='left',fontsize=10)
    for a in ax:
        a.spines[['top','right']].set_visible(False)
        a.grid(axis='y',alpha=.12)
    return fig

def qualitative(data,cases,weights):
    ids=set(cases.read_text().splitlines())
    visits={s:v for s,v in collect(data,MODS).items() if v[0] in ids}
    _,test=partition(visits)
    sid=test[0]
    visit,paths=visits[sid]
    image,brain,ref=prepare_mri(paths)
    y=load_mask(paths['seg'],ref)
    k=brain.shape[2]//2
    ix2=np.argwhere(brain[:,:,k])
    ix=np.ravel_multi_index((ix2[:,0],ix2[:,1],np.full(len(ix2),k)),brain.shape)
    model=Model('hybrid',4,WIDTH,SEED)
    with np.load(weights,allow_pickle=False) as data:
        for name,arr in model.p.items(): arr[:]=data[name]
    mask=np.zeros(brain.shape[:2],'u1')
    contributions=np.full((*brain.shape[:2],4),np.nan,'f')
    for start in range(0,len(ix),2048):
        sl=slice(start,start+2048)
        xx=patches(image,ix[sl])
        p=probabilities(model.forward(xx)[0])
        _,phi,_,_=decompose(xx,model)
        ii,jj=ix2[sl].T
        mask[ii,jj]=p.argmax(1)
        contributions[ii,jj]=phi
    fig,ax=plt.subplots(2,3,figsize=(8.2,5.6),layout='constrained')
    cmap=ListedColormap(['#22272a','#e8a942','#55b0b2','#b55d80'])
    norm=BoundaryNorm(np.arange(-.5,4,1),4)
    ax[0,0].imshow(y[:,:,k].T,cmap=cmap,norm=norm,origin='lower',interpolation='nearest')
    ax[0,1].imshow(mask.T,cmap=cmap,norm=norm,origin='lower',interpolation='nearest')
    axes=[ax[0,2],ax[1,0],ax[1,1],ax[1,2]]
    scale=np.nanmax(abs(contributions))
    for i,a in enumerate(axes):
        im=a.imshow(contributions[:,:,i].T,cmap='RdBu_r',vmin=-scale,vmax=scale,origin='lower',interpolation='nearest')
    lo=np.maximum(ix2.min(0)-5,0)
    hi=np.minimum(ix2.max(0)+5,np.array(brain.shape[:2])-1)
    for a,title in zip(ax.flatten(),['Reference labels','Hybrid prediction','T1 postcontrast','T1 precontrast','T2 FLAIR','T2 weighted']):
        a.set_title(title,fontsize=10)
        a.axis('off')
        a.set_xlim(lo[0],hi[0])
        a.set_ylim(lo[1],hi[1])
    fig.colorbar(im,ax=list(ax.flat),shrink=.7,label='Signed contribution to whole tumor probability')
    return fig,visit,k
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True); p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    f=numeric()
    f.savefig(args.out/'segmentation_comparison.png',dpi=210);plt.close(f)
    fig,visit,k=qualitative(args.data,args.cases,args.weights)
    fig.savefig(args.out/'heldout_example.png',dpi=210);plt.close(fig)
    print(visit,k)
