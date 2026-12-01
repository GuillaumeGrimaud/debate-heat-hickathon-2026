# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# Inputs: $GG_OUT_DIR (gg_parl_scores.parquet, us_chamber.parquet, merged.parquet) and $TG_RUNS (tg V4 scores, runs/tg_affect_v4).
import os; O=os.environ.get('GG_OUT_DIR','outputs')+'/'; TG=os.environ.get('TG_RUNS','runs/tg_affect_v4')
# Cross-parliament comparison of emotionality. Writes tables (csv) and figures (png) to $GG_OUT_DIR.
import pandas as pd, numpy as np, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
d=pd.read_parquet(O+'merged.parquet')
d=d[d.n>=1].copy()                           # at least one NRC word (≈99.7 %)
d['tg_V']=d['ridge0.1_V_mean']; d['tg_A']=d['direct_A_mean']
MEAS={'V':['raw_V','model_V_cal','tg_V'],'A':['raw_A','model_A_cal','tg_A']}
LAB={'raw_V':'NRC (trad. EN)','model_V_cal':'modèle gg','tg_V':'lexique tg (langue source)',
     'raw_A':'NRC (trad. EN)','model_A_cal':'modèle gg','tg_A':'lexique tg (langue source)'}
SRC=['assemblee','senat','uk_commons','us_congress']; R={}
# z-scores within language for tg (levels not comparable across languages), pooled for NRC/gg
for m in sum(MEAS.values(),[]):
    d['z_'+m]=(d[m]-d[m].mean())/d[m].std()
# 0. agreement between measures, per parliament
agr=[]
for s in SRC:
    g=d[d.source==s]
    for ax,ms in MEAS.items():
        c=g[ms].corr(method='spearman')
        agr.append({'source':s,'axe':ax,'nrc~gg':c.iloc[0,1],'nrc~tg':c.iloc[0,2],'gg~tg':c.iloc[1,2],'tg_couverture':g[ms[2]].notna().mean()})
agr=pd.DataFrame(agr).round(3); agr.to_csv(O+'t0_accord_mesures.csv',index=False); print(agr)
# 1. distribution per parliament, raw and length-standardised (reweight each source to pooled length mix)
pool=d.lenbin.value_counts(normalize=True)
rows=[]
for s in SRC:
    g=d[d.source==s]; w=g.lenbin.map(pool/g.lenbin.value_counts(normalize=True)).astype(float)
    for m in sum(MEAS.values(),[]):
        x=g[m]; ok=x.notna()
        rows.append({'source':s,'mesure':m,'moyenne':x.mean(),'ecart_type':x.std(),'q10':x.quantile(.1),'q90':x.quantile(.9),
                     'moyenne_longueur_std':np.average(x[ok],weights=w[ok]),'mots_median':g.words_src.median()})
t1=pd.DataFrame(rows); t1.to_csv(O+'t1_distribution.csv',index=False)
print(t1.pivot(index='source',columns='mesure',values='moyenne_longueur_std').round(4))
# length-bin profile
t1b=d.groupby(['source','lenbin'],observed=True)[sum(MEAS.values(),[])].mean().round(4); t1b.to_csv(O+'t1b_par_longueur.csv'); print(t1b)
# 2. upper vs lower chamber within country, controlling length bin and year (OLS, effect in SD of the measure within country)
rows=[]
for pays,mask in {'France':d.lang.eq('fr'),'États-Unis':d.source.eq('us_congress')&d.chamber.notna()}.items():
    g=d[mask].copy(); g['haute']=(g.chamber=='haute').astype(int)
    for m in sum(MEAS.values(),[]):
        gg_=g[[m,'haute','lenbin','year']].dropna(); sd=gg_[m].std()
        r0=gg_.groupby('haute')[m].mean()
        f=smf.ols(f'Q("{m}") ~ haute + C(lenbin) + C(year)',data=gg_).fit(cov_type='HC1')
        rows.append({'pays':pays,'mesure':m,'n_haute':int(gg_.haute.sum()),'n_basse':int((1-gg_.haute).sum()),
                     'diff_brute_sd':(r0[1]-r0[0])/sd,'diff_ajustee_sd':f.params['haute']/sd,
                     'ic95_bas':f.conf_int().loc['haute',0]/sd,'ic95_haut':f.conf_int().loc['haute',1]/sd})
t2=pd.DataFrame(rows).round(3); t2.to_csv(O+'t2_chambres.csv',index=False); print(t2)
# 3. time: yearly length-adjusted means (residual on lenbin within source) + slope per decade on 2007-2019
rows=[]; slopes=[]
for s in SRC:
    g=d[d.source==s].copy()
    for m in sum(MEAS.values(),[]):
        g['r']=g[m]-g.groupby('lenbin',observed=True)[m].transform('mean')+g[m].mean()
        y=g.groupby('year')['r'].agg(['mean','size']); y['source']=s; y['mesure']=m; rows.append(y.reset_index())
        for per,(a,b) in {'commune_2007_2019':(2007,2019),'complete':(0,3000)}.items():
            h=g[(g.year>=a)&(g.year<=b)][['r','year']].dropna(); sd=g[m].std()
            f=smf.ols('r ~ year',data=h).fit(cov_type='HC1')
            slopes.append({'source':s,'mesure':m,'periode':per,'pente_sd_par_decennie':10*f.params['year']/sd,'ic95':10*1.96*f.bse['year']/sd,
                           'annees':f"{int(h.year.min())}-{int(h.year.max())}"})
t3=pd.concat(rows); t3.to_csv(O+'t3_annuel.csv',index=False)
t3s=pd.DataFrame(slopes).round(3); t3s.to_csv(O+'t3_pentes.csv',index=False); print(t3s[t3s.periode=='commune_2007_2019'])
# 4. rhetorical markers: rate per parliament + within-parliament association with arousal (spearman)
MK={'question':'question_density','exclamation':'exclamation_density','reaction_salle':'reaction_count',
    'applaudissements':'native_applause_cue','rires':'native_laughter_cue','interruption':'native_interruption_cue',
    'confrontation':'en_confrontation_density','cooperation':'en_cooperation_density','nous':'en_pronoun_we_density',
    'vous':'en_pronoun_you_density','je':'en_pronoun_i_density','negation':'en_negation_density','intensifieurs':'en_intensifier_density',
    'remerciements':'en_thanks_density','politesse':'en_polite_address_density'}
rows=[]
for s in SRC:
    g=d[d.source==s]
    for k,c in MK.items():
        rows.append({'source':s,'marqueur':k,'moyenne':g[c].mean(),'part_discours>0':(g[c]>0).mean(),
                     'rho_arousal_nrc':g[[c,'raw_A']].corr('spearman').iloc[0,1],'rho_arousal_tg':g[[c,'tg_A']].corr('spearman').iloc[0,1],
                     'rho_valence_nrc':g[[c,'raw_V']].corr('spearman').iloc[0,1],'rho_valence_tg':g[[c,'tg_V']].corr('spearman').iloc[0,1]})
t4=pd.DataFrame(rows).round(4); t4.to_csv(O+'t4_marqueurs.csv',index=False)
print(t4.pivot(index='marqueur',columns='source',values='part_discours>0').round(3))
print(t4.pivot(index='marqueur',columns='source',values='rho_arousal_tg').round(3))
# 5. extreme speeches: share of speeches in the top decile of the pooled-within-language distribution (tg) / pooled (NRC)
rows=[]
for m in ['raw_V','raw_A','tg_V','tg_A','model_V_cal','model_A_cal']:
    for lang in ['fr','en']:
        g=d[d.lang==lang]; base=d if not m.startswith('tg') else g
        hi,lo=base[m].quantile(.9),base[m].quantile(.1)
        for s,h in g.groupby('source'):
            rows.append({'mesure':m,'source':s,'reference':'langue' if m.startswith('tg') else 'tous','part_top10':(h[m]>hi).mean(),'part_bas10':(h[m]<lo).mean()})
t5=pd.DataFrame(rows).round(3); t5.to_csv(O+'t5_extremes.csv',index=False); print(t5)
