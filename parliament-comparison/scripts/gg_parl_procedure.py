# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
import os
import pandas as pd, numpy as np, re, warnings; warnings.filterwarnings('ignore')
import statsmodels.formula.api as smf
D=os.environ.get('GG_DATA_DIR','data')+'/'
BROAD=r"\b(?:rectifi[ée]|amendements?|alin[ée]a|ins[ée]rer|r[ée]dig[ée]|libell[ée]|sous-amendement|explications? de vote|scrutin|commission|rapporteur|avis|adopt[ée]|retir[ée]|article\s+\d+|n°)\b"
STRICT=r"(?:\bamendements?\s+n[°o]|\brectifi[ée]e?s?\b|\bsous-amendements?\b|\balin[ée]as?\b|\bins[ée]rer\b|\br[ée]dig[ée]e?s?\b|\blibell[ée]e?s?\b|\bexplications? de vote\b|\bscrutin public\b|\bl'article\s+\d+)"
CHAIR=r"\bla parole est (?:à|a)\b|\bje mets aux voix\b|\bla séance est (?:ouverte|levée|suspendue|reprise)\b|\bquel est l'avis\b"
fl=[]
for sp in ['train','test']:
    for ch in pd.read_csv(D+f'x_{sp}_final.csv',usecols=['id','source','clean_text'],chunksize=200000):
        ch=ch[ch.source.isin(['assemblee','senat'])]; t=ch.clean_text.fillna('').str.lower()
        fl.append(pd.DataFrame({'id':ch.id.astype(str),'split':sp,'broad':t.str.count(BROAD),'strict':t.str.count(STRICT),'chair':t.str.count(CHAIR)}))
fl=pd.concat(fl); fl.to_parquet('fr_proc2.parquet')
d=pd.read_parquet('merged.parquet'); d=d[(d.lang=='fr')&(d.n>=1)].merge(fl,on=['id','split'])
d['tg_A']=d['direct_A_mean']; d['tg_V']=d['ridge0.1_V_mean']; d['haute']=(d.source=='senat').astype(int)
defs={'large (actuelle)':d.broad>0,'stricte ≥1':d.strict>0,'stricte ≥2 ou présidence':(d.strict>=2)|(d.chair>0),'stricte ≥1 ou présidence':(d.strict>0)|(d.chair>0)}
rows=[]
for name,proc in defs.items():
    for sub,mask in [('tous',np.ones(len(d),bool)),('non procéduraux',~proc),('procéduraux',proc)]:
        g=d[mask]
        for m in ['raw_A','model_A_cal','tg_A']:
            h=g[[m,'haute','lenbin','year','date']].dropna()
            f=smf.ols(f'Q("{m}") ~ haute + C(lenbin)+C(year)',h).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(h.date)[0]})
            sd=d[m].std(); rows.append({'definition':name,'sous_ensemble':sub,'mesure':m,'n':len(h),'part_proc_AN':proc[d.haute==0].mean(),'part_proc_Senat':proc[d.haute==1].mean(),
                'ecart_sd':f.params['haute']/sd,'ic_bas':f.conf_int().loc['haute',0]/sd,'ic_haut':f.conf_int().loc['haute',1]/sd})
r=pd.DataFrame(rows).round(3); r.to_csv('a2_procedure_sensibilite.csv',index=False)
pd.set_option('display.width',250); print(r.to_string())
