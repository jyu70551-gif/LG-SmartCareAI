import os,sys,json,numpy as np
sys.path.insert(0,'.')
import rep_eval as R, gate2 as G2
from collections import Counter
out={}
for gv in ('none','H'):
  for g in ('새기종','becken'):
    cyc=Counter(); n=0
    for f in os.listdir('rep17'):
      if not f.endswith('.json') or f=='positives.json': continue
      c=f[:-5]
      if c in R.TRAIN_CYCLES or R.group(c)!=g: continue
      z=np.load(f'pred13/A_{c}.npz'); ce=z['CE-lag10'].astype(int); ctx=(z['gt'].astype(int),ce,G2.period(ce))
      d=json.load(open('rep17/'+f)); v=R.votes_rep(d['labels'],gv,ctx); n+=1
      ps=set().union(*[R.passes(v,k) for k in range(4,len(v))]) if len(v)>4 else set()
      for t in ps: cyc[t]+=1
      cyc['(아무 종류)']+=bool(ps)
    out[f'{g}|{gv}']={k:round(x/n,3) for k,x in cyc.most_common()}
json.dump(out,open('rep17_bytype.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
print(json.dumps(out,ensure_ascii=False,indent=1))
