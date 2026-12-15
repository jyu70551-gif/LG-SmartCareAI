"""[사후 분석 — 판단 없음] 베어링 제외 / 치우침·동전·진동 묶음 시 프로토콜 17 정상 오경보. rep17 결과 재사용."""
import os,sys,json,numpy as np
sys.path.insert(0,'.')
import rep_eval as R, gate2 as G2
G2.H_ALLOWED={"rattle_buzz":{1,2},"bearing_wear":{1,2}}
normal=[f[:-5] for f in os.listdir('rep17') if f.endswith('.json') and f!='positives.json' and f[:-5] not in R.TRAIN_CYCLES]
ctx={}
for c in normal:
    z=np.load(f'pred13/A_{c}.npz'); ce=z['CE-lag10'].astype(int); ctx[c]=(z['gt'].astype(int),ce,G2.period(ce))
D={c:json.load(open(f'rep17/{c}.json')) for c in normal}
GROUP={"unbalance_knock":"impact","coin_hits":"impact","rattle_buzz":"impact"}
def run(drop_bearing,merge,gv):
    out={}
    for g in ('새기종','becken'):
        rows=[]
        for c in normal:
            if R.group(c)!=g: continue
            lab=['normal' if (drop_bearing and l=='bearing_wear') else l for l in D[c]['labels']]
            v=R.votes_rep(lab,gv,ctx[c])
            if merge: v=[{GROUP.get(x,x) for x in s} for s in v]
            rows.append(R.fa_metrics(v))
        a=np.array(rows,float); out[g]=dict(최종오경보=round(a[:,1].mean(),4),경보난_정상회차=round(a[:,2].mean(),4))
    return out
res={}
for gv,gn in (('none','none'),('H','H2')):
    res[f'기본|{gn}']=run(False,False,gv)
    res[f'베어링제외|{gn}']=run(True,False,gv)
    res[f'베어링제외+충격묶음|{gn}']=run(True,True,gv)
print(json.dumps(res,ensure_ascii=False,indent=1))
json.dump(res,open('rep_merge_result.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
