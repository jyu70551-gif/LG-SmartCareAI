"""Validate the SED dataset against the agreed rules and write the label files.
Outputs (in /home/claude/sed_ds/meta): strong_<split>.tsv (DCASE: filename onset offset event_label),
weak_<split>.tsv, clips_<split>.csv, summary.json
"""
import json, glob, os, numpy as np, pandas as pd, soundfile as sf
from synth_v6 import TYPES, rotation_mask, SR

D = '/home/claude/sed_ds4'; os.makedirs(f'{D}/meta', exist_ok=True)
STAGE_OK = {'inlet_hiss': {'급수'}, 'unbalance_knock': {'탈수'}, 'rattle_buzz': {'탈수'}, 'coin_hits': {'탈수'},
            'snag_squeal': {'세탁', '탈수'}, 'bearing_wear': {'탈수'}, 'door_lock': {'급수'}, 'door_unlock': {'탈수'},
            'gear_click': {'세탁', '탈수'}, 'enclosed_room': {'세탁'}, 'unknown_grind': {'세탁', '탈수'}}
CONTINUOUS = {'inlet_hiss', 'bearing_wear', 'enclosed_room'}
viol = []; summary = {}; cache = {}
for split in ['train', 'val', 'test']:
    labs = [json.load(open(f)) for f in sorted(glob.glob(f'{D}/lab/{split}/*.json'))]
    strong, weak, clips = [], [], []
    for d in labs:
        fn = f"{d['clip']}.flac"; info = sf.info(f'{D}/audio/{split}/{fn}')
        if info.samplerate != 16000 or abs(info.duration - 10) > 0.01: viol.append((fn, 'format', info.samplerate, info.duration))
        types = sorted({e['type'] for e in d['events']})
        # rule: stage
        for t in types:
            if d['state'] not in STAGE_OK[t]: viol.append((fn, 'stage', t, d['state']))
            if TYPES[t].get('test_only') and split != 'test': viol.append((fn, 'unknown outside test', t))
        # rule: drum-driven sounds only while turning (recompute rotation on the clean base clip)
        if any(TYPES[t].get('rot') for t in types):
            if d['file'] not in cache: cache = {d['file']: np.load(f"/home/claude/exp/audio/{d['file']}.{SR}.npy", mmap_mode='r')}
            x = cache[d['file']][int(d['start_s'] * SR):int((d['start_s'] + 10) * SR)].astype(np.float64) / 32768
            rot = rotation_mask(x)
            for e in d['events']:
                if TYPES[e['type']].get('rot'):
                    seg = rot[int(e['onset'] * SR):max(int(e['offset'] * SR), int(e['onset'] * SR) + 1)]
                    if seg.mean() < 0.9: viol.append((fn, 'not rotating', e['type'], round(float(seg.mean()), 2)))
        # rule: sporadic sounds must not fill the clip
        for t in types:
            if t in CONTINUOUS: continue
            cover = sum(e['offset'] - e['onset'] for e in d['events'] if e['type'] == t)
            if cover > 6.0: viol.append((fn, 'too continuous', t, round(cover, 1)))
        for e in d['events']:
            strong.append(dict(filename=fn, onset=e['onset'], offset=e['offset'], event_label=e['type']))
        weak.append(dict(filename=fn, event_labels=','.join(types)))
        clips.append(dict(filename=fn, split=split, source_recording=d['file'], source_start_s=d['start_s'], stage=d['state'],
                          rotating_s=d['rotating_s'], n_types=len(types), types=','.join(types),
                          band_rise_db=';'.join(f"{t}:{next(e['rise'] for e in d['events'] if e['type'] == t)}" for t in types if True)))
    S = pd.DataFrame(strong); W = pd.DataFrame(weak); Cc = pd.DataFrame(clips)
    S.to_csv(f'{D}/meta/strong_{split}.tsv', sep='\t', index=False); W.to_csv(f'{D}/meta/weak_{split}.tsv', sep='\t', index=False)
    Cc.to_csv(f'{D}/meta/clips_{split}.csv', index=False, encoding='utf-8-sig')
    per_type = {t: int((Cc.types.str.split(',').apply(lambda L: t in L)).sum()) for t in TYPES}
    summary[split] = dict(clips=len(Cc), hours=round(len(Cc) * 10 / 3600, 2), no_event_clips=int((Cc.n_types == 0).sum()),
                          multi_event_clips=int((Cc.n_types >= 2).sum()), clips_per_type=per_type,
                          events_per_type=S.event_label.value_counts().to_dict(),
                          recordings=sorted(Cc.source_recording.unique().tolist()))
summary['violations'] = len(viol)
json.dump(summary, open(f'{D}/meta/summary.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1)); print('violations:', viol[:20])
