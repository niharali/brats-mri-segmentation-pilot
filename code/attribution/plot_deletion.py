"""Plot subject-weighted curves in the held-out primary hybrid sensitivity analysis."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent/'results'
d=pd.read_csv(root/'deletion_curves.csv')
fig,ax=plt.subplots(figsize=(6.2,3.6),layout='constrained')
style=[('trained_derivative','Trained gradient × input','#005C72','-','o'),
       ('center_first','Center first','#B24D1B','--','s'),
       ('random_order','Random order','#586475','-.','D'),
       ('random_weight_derivative','Randomized weights','#814785',':','^')]
for key,label,color,ls,marker in style:
    curve=d[d.ranking==key].groupby('tokens_removed')['mean_wt_probability'].mean()
    ax.plot(curve.index,curve.values,label=label,color=color,ls=ls,marker=marker,ms=3,lw=1.65)
ax.set_xlabel('Spatial tokens removed from each patch')
ax.set_ylabel('Mean predicted whole-tumour probability')
ax.set_xticks(range(10))
ax.set_ylim(0,1)
ax.grid(axis='y',lw=.5,color='#d4d8dc')
ax.spines[['top','right']].set_visible(False)
ax.legend(frameon=False,fontsize=8)
fig.savefig(root/'hybrid_deletion_curves.png',dpi=300)
fig.savefig(root/'hybrid_deletion_curves.pdf')
