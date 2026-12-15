"""[사후 분석 — 판단 없음] 실제 덜덜(0dB 한 창, 대표=rattle) vs 정상 회차 rattle 대표 창의 기기별 새로움 점수 분리도(AUC)."""
import os,sys,json,numpy as np
sys.path.insert(0,'.')
import rep_veto as V, rep_self as S, rep_real as RR
from sklearn.metrics import roc_auc_score
normal=sorted(f[:-4] for f in os.listdir('rep18/cyc') if f.endswith('.npz'))
C={c:np.load(f'rep18/cyc/{c}.npz') for c in normal}
E=RR.enroll(normal,C)
out={}
for dev in ('KUBO-1','KUNFT','becken'):
    e=E[dev]; neg=[];pos={-6:[],0:[],6:[]}
    for c in normal:
        if V.machine(c)!=dev or c in e['en']: continue
        m=C[c]['labels']=='rattle_buzz'
        if m.any(): neg+=list(S.knn_score(e['bank'],(C[c]['z'][m].astype(float)-e['mu'])/e['sd']))
        d=json.load(open(f'rep21/{c}.json'))
        for x in d['W']:
            if x['label']=='rattle_buzz': pos[x['level']].append(S.knn_score(e['bank'],(np.array([x['z']])-e['mu'])/e['sd'])[0])
    out[dev]={f'{lv:+d}dB':dict(AUC=round(float(roc_auc_score([0]*len(neg)+[1]*len(p),neg+p)),3),n_pos=len(p)) for lv,p in pos.items() if p}
    out[dev]['정상_덜덜창수']=len(neg)
print(json.dumps(out,ensure_ascii=False,indent=1)); json.dump(out,open('rep21_auc.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
