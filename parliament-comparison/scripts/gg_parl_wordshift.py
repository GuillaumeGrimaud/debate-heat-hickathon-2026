# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
import os
# Exact word-shift decomposition of a gap in corpus-level mean lexicon score between two groups.
import pandas as pd, numpy as np, re, collections, sys
D=os.environ.get('GG_DATA_DIR','data')+'/'
WORD=re.compile(r'[^\W\d_]+',re.UNICODE)
def lex(lang,axis):
    z=pd.read_csv(os.environ.get('TG_RUNS','runs/tg_affect_v4')+f'/{lang}/lexicon.csv')
    col={'A':'direct_A','V':'ridge0.1_V'}[axis]
    z=z[(z.confidence>=.3)&~z.neutral.astype(bool)]
    return dict(zip(z.word,z[col]))
def counts(texts,L):
    c=collections.Counter()
    for t in texts:
        c.update(w for w in WORD.findall(str(t).casefold().replace('’',"'")) if w in L)
    return c
def shift(cA,cB,L):
    w=sorted(set(cA)|set(cB)); s=np.array([L[x] for x in w])
    pA=np.array([cA[x] for x in w],float); pA/=pA.sum(); pB=np.array([cB[x] for x in w],float); pB/=pB.sum()
    mA=(pA*s).sum(); contrib=(pB-pA)*(s-mA)
    return pd.DataFrame({'word':w,'score':s,'pA':pA,'pB':pB,'contrib':contrib}).sort_values('contrib'), (pB*s).sum()-mA
tr=pd.read_csv(D+'x_train_final.csv',usecols=['source','date','clean_text'])
for lang,(a,b),mask in [('fr',('assemblee','senat'),None),('en',('us_house','us_senate'),None)]:
    pass
