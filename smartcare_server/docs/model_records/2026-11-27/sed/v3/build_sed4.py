"""Build the SED synthetic dataset.
usage: python3 build_sed.py index            -> base_index.csv (eligible base clips per type, split by recording)
       python3 build_sed.py plan             -> plan.csv (one row per output clip: base clip + events + levels + seed)
       python3 build_sed.py render <split> <worker> <nworkers>   -> audio (16 kHz FLAC) + per-clip label json
"""
import sys, os, json, numpy as np, pandas as pd

OUT = '/home/claude/sed_ds4'
SPLIT = {'test': ['180316towel quilt2.4KG.mp3', 'ordinary clothes-75X37t.mp3', '180304_underwear1.8kg.mp3',
                  '6.14bed quilt cover2.3KG.mp3', '7.6summer clothes2.55KG.mp3', '6.27shirt2KG.mp3',      # other model (B)
                  '170405_2040.mp3', '190923_1936.mp3', '191016_2011.mp3', '191105_2043.mp3'],           # 2017 / 2019 (C)
         'val': ['180309 sheet1kg.mp3', 'ordinary clothes-sOjhQ5.mp3', '6.25Thin coat2.85KG.mp3', '170918_0816.mp3', '190921_1003.mp3']}
# clips per type and split (each output clip carries >=1 event of its target type; extras are added at random)
N_PER_TYPE = {'train': 900, 'val': 100, 'test': 150}
N_RARE = {'train': 300, 'val': 40, 'test': 60}          # door lock / unlock: only 1 base clip per recording exists
N_NEG = {'train': 2500, 'val': 400, 'test': 600}        # clips with no added sound (all stages)
N_UNKNOWN_TEST = 120
P_SECOND = 0.2                                          # chance of a second, different event in the same clip


def split_of(f):
    for s, L in SPLIT.items():
        if f in L: return s
    return 'train'


def cmd_index():
    L = pd.read_csv('/mnt/user-data/uploads/세탁기_오디오_데이터셋_r9984s6rxd-1/10초_라벨링_결과/labels_10s.csv')
    L = L[[os.path.exists(f'/home/claude/exp/audio/{f}.32000.npy') for f in L.file]]
    L = L.sort_values(['file', 'clip_idx']).reset_index(drop=True)
    rows = []
    for f, g in L.groupby('file'):
        g = g.reset_index(drop=True); hi = g.reliability.iat[0].startswith('높음')
        seg = (g.state.fillna('') != g.state.fillna('').shift()).cumsum()
        seg_start = g.groupby(seg).start_s.transform('min')
        seg_n = g.groupby(seg).start_s.transform('size'); pos = g.groupby(seg).cumcount(); rem = seg_n - 1 - pos
        spin_clips = g.index[g.state == '탈수']
        for i, r in g.iterrows():
            st = r.state if isinstance(r.state, str) else ''
            if st not in ('급수', '세탁', '불림', '탈수'): continue
            # low-confidence recordings: only clips inside a stable segment (>=60 s, >=20 s from both boundaries);
            # boundary-dependent sounds (door lock/unlock, gear click) only from high-confidence recordings
            if not hi and not (seg_n.iat[i] >= 6 and pos.iat[i] >= 2 and rem.iat[i] >= 2): continue
            prev = g.state.iat[i - 1] if i > 0 else None
            rows.append(dict(file=f, split=split_of(f), group=g.group.iat[0], hi_conf=hi, clip_idx=r.clip_idx, start_s=r.start_s, state=st,
                             t_in_segment=r.start_s - seg_start.iat[i],
                             seg_first=hi and (prev != st), cycle_first=hi and (i == 0 and st == '급수'),
                             cycle_last=hi and (len(spin_clips) > 0 and i == spin_clips[-1])))
    B = pd.DataFrame(rows)
    # seconds of drum rotation in each base clip (same detector as the renderer)
    from synth_v6 import rotation_mask, SR
    rot = []; cache = {}
    for r in B.itertuples():
        if r.file not in cache: cache = {r.file: np.load(f'/home/claude/exp/audio/{r.file}.{SR}.npy', mmap_mode='r')}
        x = cache[r.file][int(r.start_s * SR):int((r.start_s + 10) * SR)].astype(np.float64) / 32768
        rot.append(round(float(rotation_mask(x).mean() * len(x) / SR), 2))
    B['rot_s'] = rot
    B.to_csv(f'{OUT}/base_index.csv', index=False)
    print(B.groupby(['split', 'state']).size().unstack(), '\n', B.groupby('split')[['seg_first', 'cycle_first', 'cycle_last']].sum())


def eligible(B, t):
    from synth_v6 import TYPES
    R = B.rot_s >= 3.0 if TYPES[t].get('rot') else True
    s = {'inlet_hiss': B.state == '급수',
         'unbalance_knock': (B.state == '탈수') & (B.t_in_segment < 60),
         'rattle_buzz': B.state == '탈수', 'coin_hits': B.state == '탈수',
         'snag_squeal': B.state.isin(['세탁', '탈수']),
         'bearing_wear': (B.state == '탈수') & (B.t_in_segment >= 60),
         'door_lock': B.cycle_first, 'door_unlock': B.cycle_last,
         'gear_click': B.seg_first & B.state.isin(['세탁', '탈수']),
         'unknown_grind': B.state.isin(['세탁', '탈수'])}[t]
    return B[s & R]


def cmd_plan():
    from synth_v6 import TYPES
    B = pd.read_csv(f'{OUT}/base_index.csv'); rng = np.random.default_rng(2026); plan = []
    compatible = lambda t, r: t in TYPES and not TYPES[t].get('test_only') and (eligible(B.loc[[r.name]], t).shape[0] == 1)
    for split in ['train', 'val', 'test']:
        Bs = B[B.split == split]; k = 0
        def add(row, events):
            nonlocal k
            plan.append(dict(clip=f'{split}_{k:05d}', split=split, file=row.file, start_s=row.start_s, state=row.state,
                             events=json.dumps(events, ensure_ascii=False), seed=int(rng.integers(1 << 31)))); k += 1
        for t, cfg in TYPES.items():
            if cfg.get('test_only'):
                n = N_UNKNOWN_TEST if split == 'test' else 0
            else:
                n = (N_RARE if t in ('door_lock', 'door_unlock') else N_PER_TYPE)[split]
            E = eligible(Bs, t)
            for j in range(n):
                r = E.iloc[rng.integers(len(E))]
                ev = [dict(type=t, rise=None if cfg['rise'] is None else round(float(rng.uniform(*cfg['rise'])), 2))]
                if rng.random() < P_SECOND:     # a second, different sound that is allowed in this same clip
                    cand = [u for u in TYPES if u != t and not TYPES[u].get('test_only') and compatible(u, r)]
                    if cand:
                        u = cand[rng.integers(len(cand))]
                        ev.append(dict(type=u, rise=round(float(rng.uniform(*TYPES[u]['rise'])), 2)))
                add(r, ev)
        for j in range(N_NEG[split]):
            add(Bs.iloc[rng.integers(len(Bs))], [])
    P = pd.DataFrame(plan); P.to_csv(f'{OUT}/plan.csv', index=False)
    print(P.groupby('split').size())


def cmd_render(split, w, nw):
    import soundfile as sf
    from scipy.signal import resample_poly
    from synth_v6 import TYPES, SR, rotation_mask, rotation_core, mix_rise, intervals
    P = pd.read_csv(f'{OUT}/plan.csv'); P = P[P.split == split].iloc[w::nw]
    os.makedirs(f'{OUT}/audio/{split}', exist_ok=True); os.makedirs(f'{OUT}/lab/{split}', exist_ok=True)
    cache = {}
    BI = pd.read_csv(f'{OUT}/base_index.csv'); TIS = {(f, float(s)): t for f, s, t in zip(BI.file, BI.start_s, BI.t_in_segment)}
    for r in P.itertuples():
        if os.path.exists(f'{OUT}/lab/{split}/{r.clip}.json'): continue
        if r.file not in cache: cache = {r.file: np.load(f'/home/claude/exp/audio/{r.file}.{SR}.npy', mmap_mode='r')}
        a = cache[r.file]; s0 = int(r.start_s * SR)
        clean = a[s0:s0 + 10 * SR].astype(np.float64) / 32768
        if len(clean) < 10 * SR: clean = np.pad(clean, (0, 10 * SR - len(clean)))
        rng = np.random.default_rng(r.seed); rot = rotation_mask(clean); core = rotation_core(rot); y = clean.copy(); labs = []
        for e in json.loads(r.events):
            cfg = TYPES[e['type']]
            if cfg.get('rot') and core.sum() < 1.5 * SR:    # drum barely turns in this clip -> sound cannot occur
                continue
            kw = {}
            if cfg.get('rate_fn'):
                tis = TIS.get((r.file, float(r.start_s)), 999.0); kw['rate'] = cfg['rate_fn'](r.state, tis, rng)
            res = cfg['gen'](10 * SR, rng, core if cfg.get('rot') else rot, **kw)
            f, m = res[0], res[1]; band = res[2] if len(res) == 3 else cfg['band']
            if cfg.get('rot'): f = f * rot; m = m & rot      # nothing of a drum-driven sound outside rotation
            if not m.any(): continue
            y = mix_rise(clean, y, f, m, band, e['rise'], rng)
            for on, off in intervals(m, cfg['gap'], allowed=rot if cfg.get('rot') else None):
                labs.append(dict(type=e['type'], onset=on, offset=off, rise=e['rise']))
        pk = np.abs(y).max()
        y16 = resample_poly(y / max(1.0, pk / 0.98), 1, 2).astype(np.float32)
        sf.write(f'{OUT}/audio/{split}/{r.clip}.flac', y16, 16000, subtype='PCM_16')
        json.dump(dict(clip=r.clip, file=r.file, start_s=r.start_s, state=r.state, rotating_s=round(rot.mean() * 10, 2),
                       events=labs), open(f'{OUT}/lab/{split}/{r.clip}.json', 'w'), ensure_ascii=False)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    c = sys.argv[1]
    if c == 'index': cmd_index()
    elif c == 'plan': cmd_plan()
    elif c == 'render': cmd_render(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
