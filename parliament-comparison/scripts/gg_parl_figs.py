# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Inputs: $GG_OUT_DIR (gg_parl_scores.parquet, us_chamber.parquet, merged.parquet) and $TG_RUNS (tg V4 scores, runs/tg_affect_v4).
import os; O=os.environ.get('GG_OUT_DIR','outputs')+'/'; TG=os.environ.get('TG_RUNS','runs/tg_affect_v4')
import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999','axes.labelcolor':'#191919',
  'xtick.color':'#666','ytick.color':'#666','axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':.6,'figure.dpi':150})
C={'assemblee':'#257de0','senat':'#f47230','uk_commons':'#00b894','us_congress':'#f2a600'}
N={'assemblee':'Assemblée','senat':'Sénat','uk_commons':'Communes','us_congress':'Congrès US'}
M={'raw_A':'NRC (traduction anglaise)','model_A_cal':'Modèle gg (features anglaises)','tg_A':'Lexique tg (langue source)'}
d=pd.read_parquet(O+'merged.parquet'); d=d[d.n>=1]; d['tg_A']=d['direct_A_mean']
t=pd.read_csv(O+'t3_annuel.csv')
fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
for ax,(m,lab) in zip(axs,M.items()):
    ends=[]
    for s in C:
        g=t[(t.source==s)&(t.mesure==m)&(t['size']>=1000)]
        lang=['assemblee','senat'] if s in ('assemblee','senat') else ['uk_commons','us_congress']
        ref=d[d.source.isin(lang)][m]
        y=(g['mean']-ref.mean())/ref.std()
        ax.plot(g.year,y,color=C[s],lw=2); ends.append([y.iloc[-1],g.year.iloc[-1],N[s]])
    ends.sort()
    for i in range(1,len(ends)):
        if ends[i][0]-ends[i-1][0]<.035: ends[i][0]=ends[i-1][0]+.035
    for yy,xx,nm in ends: ax.text(xx+.5,yy,nm,color='#191919',fontsize=8,va='center')
    ax.set_title(lab,fontsize=10,loc='left'); ax.set_xlim(1987,2031)
axs[0].set_ylabel('Arousal annuel, ajusté longueur\n(écart à la moyenne de la langue, en SD)')
fig.suptitle("Arousal par parlement et par année, selon trois instruments",x=.01,ha='left',fontsize=12)
fig.text(.01,-.02,"Niveaux comparables à l'intérieur d'une langue seulement (FR : Assemblée/Sénat ; EN : Communes/Congrès). Années < 1 000 discours masquées.",fontsize=8,color='#666')
fig.tight_layout(); fig.savefig(O+'fig/f1_arousal_annuel.png',bbox_inches='tight')
# F2 Senate - AN gap
f=d[d.lang=='fr'].copy(); fig,ax=plt.subplots(figsize=(7,3.6)); cols=['#257de0','#f47230','#00b894']
for (m,lab),c in zip(M.items(),cols):
    f['r']=f[m]-f.groupby('lenbin',observed=True)[m].transform('mean')
    y=f[(f.year>=2007)&(f.year<=2024)].groupby(['year','source'])['r'].mean().unstack(); g=(y.senat-y.assemblee)/f[m].std()
    ax.plot(g.index,g.values,color=c,lw=2,marker='o',ms=4); ax.text(2024.4,g.values[-1],lab,fontsize=8,va='center')
ax.axhline(0,color='#999',lw=1); ax.set_xlim(2006,2033)
ax.set_ylabel('Sénat − Assemblée (SD)'); ax.set_title("Le Sénat est moins activé que l'Assemblée, chaque année et pour les trois instruments",fontsize=10,loc='left')
fig.text(.01,-.03,"Arousal ajusté par tranche de longueur ; écart en écarts-types de la mesure sur les deux chambres.",fontsize=8,color='#666')
fig.tight_layout(); fig.savefig(O+'fig/f2_ecart_senat_an.png',bbox_inches='tight')
# F3 agreement
a=pd.read_csv(O+'t0_accord_mesures.csv'); fig,axs=plt.subplots(1,2,figsize=(9,3.2),sharey=True)
for ax,ax_ in zip(axs,['V','A']):
    g=a[a.axe==ax_]; x=np.arange(len(g)); w=.26
    for k,(c,col) in enumerate(zip(['nrc~gg','nrc~tg','gg~tg'],cols)):
        ax.bar(x+(k-1)*w,g[c],w*.92,color=col,label=c.replace('~',' / '))
    ax.set_xticks(x,[N[s] for s in g.source]); ax.set_title({'V':'Valence','A':'Arousal'}[ax_],loc='left',fontsize=10); ax.set_ylim(0,1)
axs[0].set_ylabel('Corrélation de Spearman\nentre instruments'); axs[1].legend(frameon=False,fontsize=8,loc='upper left')
fig.suptitle("Les instruments s'accordent peu, surtout en français",x=.01,ha='left',fontsize=12); fig.tight_layout(); fig.savefig(O+'fig/f3_accord_instruments.png',bbox_inches='tight')
print('ok')
