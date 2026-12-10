"""Joint 10s representative classifier and one-label 3-of-5 voting."""
import numpy as np
import torch
from torch import nn

LABELS=['normal','inlet_hiss','unbalance_knock','rattle_buzz','coin_hits','snag_squeal','bearing_wear']
ARCHITECTURE='joint-10s-representative-conv-v1'


class RepresentativeHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(192)
        self.local=nn.Sequential(nn.Conv1d(192,64,5,padding=2),nn.ReLU(),nn.Dropout(.1),
                                 nn.Conv1d(64,32,3,padding=1),nn.ReLU())
        self.out=nn.Sequential(nn.Linear(204,96),nn.ReLU(),nn.Dropout(.15),nn.Linear(96,len(LABELS)))

    def forward(self,frames,extra):
        if frames.ndim!=3 or frames.shape[1:]!=(250,192) or extra.shape!=(len(frames),140):
            raise ValueError('Expected 250x192 CRNN features and 140 descriptors per 10s')
        if not torch.isfinite(frames).all() or not torch.isfinite(extra).all():raise ValueError('Nonfinite features')
        h=self.local(self.norm(frames).transpose(1,2))
        return self.out(torch.cat([h.mean(-1),h.amax(-1),extra],-1))


def choose_representatives(probabilities,min_probability=.6,min_margin=.1):
    p=np.asarray(probabilities)
    if p.ndim!=2 or p.shape[1]!=len(LABELS) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-5):
        raise ValueError('Expected normalized seven-class probabilities')
    rows=[]
    for i,values in enumerate(p):
        order=np.argsort(-values);a,b=map(int,order[:2]);score=float(values[a]);margin=score-float(values[b])
        label=LABELS[a] if score>=min_probability and margin>=min_margin else 'hold'
        rows.append(dict(start_s=i*10,end_s=(i+1)*10,label=label,top_kind=LABELS[a],score=score,margin=margin,
                         probabilities={k:float(v) for k,v in zip(LABELS,values)}))
    return rows


def majority_decisions(representatives):
    if len(representatives)!=5 or any(r['label'] not in LABELS+['hold'] for r in representatives):
        raise ValueError('Five representative windows required')
    result=[]
    for label in LABELS[1:]:
        active=[r['label']==label for r in representatives];count=sum(active)
        result.append(dict(label=label,raw_candidate=bool(count),positive_windows=active,count=count,passed=count>=3,
                           peak_score=max((r['score'] for r in representatives if r['label']==label),default=None)))
    assert sum(r['passed'] for r in result)<=1
    return result
