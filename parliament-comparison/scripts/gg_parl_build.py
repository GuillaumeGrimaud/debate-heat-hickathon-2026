# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Inputs: $GG_OUT_DIR (gg_parl_scores.parquet, us_chamber.parquet, merged.parquet) and $TG_RUNS (tg V4 scores, runs/tg_affect_v4).
import os; O=os.environ.get('GG_OUT_DIR','outputs')+'/'; TG=os.environ.get('TG_RUNS','runs/tg_affect_v4')
# Merge per-speech scores: NRC raw, gg universal model, tg V4 lexicon (original language), US chamber.
import pandas as pd, numpy as np, glob
gg=pd.read_parquet(O+'gg_parl_scores.parquet')
gg=gg[gg.source!='italia'].copy(); gg['id']=gg.id.astype('int64').astype(str)
tg=[]
for lang in ['fr','en']:
    for sp in ['train','test']:
        for p in sorted(glob.glob(f'{TG}/{lang}/{sp}/*.parquet')):
            z=pd.read_parquet(p,columns=['id','words','hits','coverage','segments','reaction_count','exclaim','question',
                'ridge0.1_V_mean','ridge1_V_mean','direct_A_mean','ridge0.1_A_mean','ridge0.1_mean_60_V','direct_mean_60_A'])
            z['split']=sp; tg.append(z)
tg=pd.concat(tg); tg['id']=tg.id.astype(str)
d=gg.merge(tg,on=['split','id'],how='left',validate='1:1')
us=pd.read_parquet(O+'us_chamber.parquet'); us['id']=us.id.astype(str)
d=d.merge(us,on=['split','id'],how='left',validate='1:1')
d['year']=pd.to_datetime(d.date,errors='coerce').dt.year
d['lang']=np.where(d.source.isin(['assemblee','senat']),'fr','en')
d['chamber']=d.source.map({'assemblee':'basse','senat':'haute','uk_commons':'basse'})
d.loc[d.us_chamber=='us_house','chamber']='basse'; d.loc[d.us_chamber=='us_senate','chamber']='haute'
d['words_src']=np.expm1(d.log_n_words).round()
d['lenbin']=pd.cut(d.words_src,[-1,10,30,60,120,250,1e9],labels=['≤10','11-30','31-60','61-120','121-250','>250'])
d.to_parquet(O+'merged.parquet',index=False)
print(d.shape); print(d.isna().mean()[d.isna().mean()>0].round(3))
