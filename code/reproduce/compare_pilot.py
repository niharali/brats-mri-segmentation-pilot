"""Rebuild patient-wise paired model comparisons and the Dice figure from count files."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES={"forest":"ExtraTrees","cnn":"Local CNN","transformer":"Patch attention","hybrid":"CNN + attention","hybrid_classical":"Hybrid + classical head","hybrid_vqc":"Hybrid + circuit head"}
REGIONS=("WT","TC","ET")

def load_run(study):
    frames=[]
    for model in NAMES:
        path=study/"pilot/results/heldout_counts.csv" if model=="forest" else study/f"segmentation/results/{model}/heldout_regions.csv"
        table=pd.read_csv(path, dtype={"subject":str});table["model"]=model
        denominator=table["reference_voxels"]+table["predicted_voxels"]
        values=2*table["intersection_voxels"]/denominator.where(denominator>0)
        if not np.allclose(values,table["dice"],equal_nan=True): raise ValueError(f"Dice count mismatch for {model}")
        if table.duplicated(["subject","region"]).any():raise ValueError("Repeated subject and region")
        frames.append(table)
    result=pd.concat(frames,ignore_index=True)
    g=result.groupby(["subject","region"])
    if (g["reference_voxels"].nunique()!=1).any() or (g["model"].nunique()!=len(NAMES)).any():raise ValueError("Reference counts or case sets differ")
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--study",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    d=load_run(a.study);summ=d.groupby(["model","region"]).dice.agg(["mean","median","count"])
    summ.to_csv(a.out/"pilot_dice_summary.csv")
    # Paired differences are exploratory. Resample participants, retaining each participant's two predictions.
    rows=[]
    for reg in REGIONS:
        pv=d[d.region==reg].pivot(index="subject",columns="model",values="dice")
        delta=(pv.hybrid_vqc-pv.hybrid_classical).dropna().to_numpy()
        rng=np.random.default_rng(20261211)
        b=rng.choice(delta,(10000,len(delta)),replace=True).mean(1)
        rows.append(dict(region=reg,n_subjects=len(delta),vqc_minus_classical=delta.mean(),ci025=np.quantile(b,.025),ci975=np.quantile(b,.975),resamples=10000,seed=20261211))
    pd.DataFrame(rows).to_csv(a.out/"matched_circuit_comparison.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(10.6,4.5),sharey=True)
    for ax,region,title,color in zip(axes,REGIONS,["Whole tumor","Tumor core","Enhancing tumor"],["#1a666a","#245691","#90364c"]):
        for i,m in enumerate(NAMES):
            z=d[(d.model==m)&(d.region==region)].sort_values("subject").dice.dropna().values
            ax.scatter(z,i+np.linspace(-.13,.13,len(z)),s=17,color=color,alpha=.53,edgecolor="none")
            ax.scatter([z.mean()],[i],s=56,marker="D",c="#142331",zorder=4,edgecolor="white",lw=.65)
        ax.set(xlim=(-.035,1.035),ylim=(5.6,-.6),xticks=[0,.25,.5,.75,1],title=title,xlabel="Dice coefficient")
        ax.grid(axis="x",lw=.6,alpha=.3);ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0)
    axes[0].set_yticks(range(len(NAMES)),labels=list(NAMES.values()))
    fig.subplots_adjust(left=.20,right=.985,top=.82,bottom=.19,wspace=.12)
    fig.text(.02,.96,"BraTS 2023 segmentation pilot",fontsize=16,fontweight="bold",va="top")
    fig.text(.02,.891,"Eight held-out subjects. Each dot represents one subject. Diamonds show the mean.",fontsize=10)
    fig.text(.02,.054,"All models used the same held-out volumes and evaluation grid. Only the two hybrid head variants were parameter-matched.",fontsize=8.5)
    fig.savefig(a.out/"heldout_dice.pdf",bbox_inches="tight");fig.savefig(a.out/"heldout_dice.png",dpi=190,bbox_inches="tight");plt.close(fig)

if __name__=="__main__":main()
