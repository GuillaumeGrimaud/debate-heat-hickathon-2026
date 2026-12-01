# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
import os
import sys, re, numpy as np, pandas as pd, multiprocessing as mp
sys.path.insert(0,os.environ.get('TG_CODE','tg_affect_v4')); sys.argv=['x']
import run as v4
MASK=set('president speaker gentleman gentlewoman gentlelady senator senators chairman chairwoman madam presiding officer tempore yield yields yielded colleague colleagues distinguished lady mr mrs ms house senate floor congressman congresswoman member members'.split())
lex=pd.read_csv(os.environ.get('TG_RUNS','runs/tg_affect_v4')+'/en/lexicon.csv'); cols=[m+'_'+a for m in v4.MODELS for a in ['V','A']]
look={w:(float(c),bool(s),bool(n),np.array(v).reshape(-1,2)) for w,c,s,n,*v in lex[['word','confidence','seed','neutral']+cols].itertuples(index=False,name=None) if w not in MASK}
D=os.environ.get('GG_DATA_DIR','data')+'/'
us=pd.read_parquet(os.environ.get('GG_OUT_DIR','outputs')+'/us_chamber.parquet'); us['id']=us.id.astype(str)
out=[]
with mp.Pool(4,initializer=v4.init,initargs=(look,'en')) as pool:
    for sp in ['train','test']:
        for ch in pd.read_csv(D+f'x_{sp}_final.csv',usecols=['id','source','clean_text'],chunksize=100000):
            ch=ch[ch.source=='us_congress']
            if not len(ch): continue
            f=pd.DataFrame(pool.map(v4.extract,ch.clean_text.fillna(''),chunksize=256))[['ridge0.1_V_mean','direct_A_mean','hits']]
            f.columns=['tgm_V','tgm_A','hits_m']; f['id']=ch.id.astype(str).values; f['split']=sp; out.append(f); print(sp,len(f),flush=True)
pd.concat(out).to_parquet(os.environ.get('GG_OUT_DIR','outputs')+'/us_masked.parquet',index=False)
