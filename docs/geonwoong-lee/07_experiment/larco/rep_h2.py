"""
[프로토콜 17b — 결과 보기 전 고정] 거름 H2 = 덜덜 진동(rattle_buzz)·베어링(bearing_wear)만 {헹굼, 최종탈수} 기간 ±10초로 제한,
급수(inlet)·금속(coin)은 거르지 않음. 그 밖은 프로토콜 17과 동일(같은 rep17/ 결과 재사용, 새 계산 없음).
판단: 새 기종에서 H 대비 H2의 R2 금속 통과율 회복과 회차 오경보(F3) 증가량을 그대로 보고.
"""
import os,sys,json,numpy as np
sys.path.insert(0,'.')
import rep_eval as R, gate2 as G2
G2.H_ALLOWED={"rattle_buzz":{1,2},"bearing_wear":{1,2}}
from collections import Counter
normal=[f[:-5] for f in os.listdir('rep17') if f.endswith('.json') and f!='positives.json' and f[:-5] not in R.TRAIN_CYCLES]
ctx={}
for c in normal:
    z=np.load(f'pred13/A_{c}.npz'); ce=z['CE-lag10'].astype(int); ctx[c]=(z['gt'].astype(int),ce,G2.period(ce))
D={c:json.load(open(f'rep17/{c}.json')) for c in normal}
res={}
for g in ('새기종','becken'):
    cs=[c for c in normal if R.group(c)==g]
    a=np.array([R.fa_metrics(R.votes_rep(D[c]['labels'],'H',ctx[c])) for c in cs],float)
    res[f'{g}|REP|H2']=dict(창오경보_원시=round(a[:,0].mean(),4),최종오경보=round(a[:,1].mean(),4),경보난_정상회차=round(a[:,2].mean(),4))
    out={}
    for t in R.REFS:
        for lv in R.LEVELS:
            hit=[]
            for c in cs:
                ins=next(x for x in D[c]['ins'] if x['type']==t and x['level']==lv)
                lab=list(D[c]['labels']); lab[ins['start']:ins['start']+5]=ins['labels']
                v=R.votes_rep(lab,'H',ctx[c]); dps=range(max(4,ins['start']),min(len(lab),ins['start']+9))
                hit.append(any(t in R.passes(v,d) for d in dps))
            out[f'{t}@{lv:+d}dB']=round(float(np.mean(hit)),3)
    res[f'{g}|R2 통과|H2']=out
pos=json.load(open('rep17/positives.json'))
for g in ('새기종','becken'):
    by={}
    for q in pos:
        if R.group(q['cid'])!=g: continue
        by.setdefault(q['type'],[]).append(any(G2.keep(q['type'],q['start']+on,q['start']+off,'H',*ctx[q['cid']]) for on,off in q['REP']))
    res[f'{g}|R1 REP|H2']={t:round(float(np.mean(v)),3) for t,v in by.items()}
json.dump(res,open('rep17b_result.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
print(json.dumps(res,ensure_ascii=False,indent=1))
