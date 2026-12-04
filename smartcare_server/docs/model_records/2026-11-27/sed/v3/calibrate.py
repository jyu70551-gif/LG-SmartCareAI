"""Cycle-level alert calibration on the VALIDATION set only.
For each scenario-1 type: pick an event-score threshold so that background clips (no added sound, or only normal
operating sounds) show this type in <= 0.5% of clips, then the smallest per-cycle clip count k such that a normal
40-clip cycle would trigger with probability <= 1% (binomial). Saves calibration.json."""
import json, numpy as np, pandas as pd
from scipy.stats import binom
import os
DATA = '/home/claude/sedm3'; W = os.environ.get('SEDW', '/home/claude/sedm3/fa'); D = '/home/claude/sed_ds4'
TYPES = ['coin_hits', 'unbalance_knock', 'rattle_buzz', 'snag_squeal', 'inlet_hiss', 'bearing_wear']
NORMAL = {'door_lock', 'door_unlock', 'gear_click'}
N_CYCLE = 40; P_CLIP_MAX = 0.005; P_CYCLE_MAX = 0.01
det = json.load(open(f'{W}/val_detections.json'))
CL = pd.read_csv(f'{D}/meta/clips_val.csv'); CL['cid'] = CL.filename.str.replace('.flac', '', regex=False)
CL['true'] = CL.types.fillna('').apply(lambda s: set(t for t in s.split(',') if t))
bg = CL[CL.true.apply(lambda s: s <= NORMAL)]
best = lambda c, t: max([e['score'] for e in det[c] if e['event_label'] == t], default=0.0)
cal = {}
for t in TYPES:
    sb = np.array([best(c, t) for c in bg.cid]); pos = CL[CL.true.apply(lambda s: t in s)]; sp = np.array([best(c, t) for c in pos.cid])
    grid = np.round(np.arange(0.30, 0.99, 0.01), 2)
    ok = [g for g in grid if (sb >= g).mean() <= P_CLIP_MAX]
    thr = ok[0] if ok else grid[-1]
    p = max((sb >= thr).mean(), 1 / (2 * len(sb)))                    # avoid p = 0 (small-sample floor)
    k = next(k for k in range(1, 10) if binom.sf(k - 1, N_CYCLE, p) <= P_CYCLE_MAX)
    cal[t] = dict(score_thr=float(thr), min_clips=int(k), val_bg_clip_fp=round(float((sb >= thr).mean()), 4),
                  val_clip_recall=round(float((sp >= thr).mean()), 3), n_bg=len(sb), n_pos=len(sp))
json.dump(cal, open(f'{W}/calibration.json', 'w'), indent=1)
print(pd.DataFrame(cal).T)
