"""Post-processing tuning (val) + test evaluation for the CRNN SED model."""
import json, glob, numpy as np, pandas as pd, warnings
from scipy.ndimage import median_filter
warnings.filterwarnings('ignore')
import sed_eval, dcase_util
import os
DATA = '/home/claude/sedm3'; W = os.environ.get('SEDW', '/home/claude/sedm3/fa'); D = '/home/claude/sed_ds4'
CLASSES = ['inlet_hiss', 'unbalance_knock', 'rattle_buzz', 'coin_hits', 'snag_squeal', 'bearing_wear', 'door_lock', 'door_unlock', 'gear_click']
C = len(CLASSES); FR = 0.04
GAP = {'inlet_hiss': 1.0, 'unbalance_knock': 0.8, 'rattle_buzz': 0.3, 'coin_hits': 0.25, 'snag_squeal': 0.8, 'bearing_wear': 0.5,
       'door_lock': 0.3, 'door_unlock': 0.3, 'gear_click': 0.5}


def labels(split):
    L = {json.load(open(f))['clip']: json.load(open(f)) for f in sorted(glob.glob(f'{D}/lab/{split}/*.json'))}
    return L


def to_events(prob_c, thr, med, gap):
    b = median_filter((prob_c >= thr).astype(np.uint8), size=med) if med > 1 else (prob_c >= thr).astype(np.uint8)
    d = np.diff(np.r_[0, b.astype(np.int16), 0]); on = np.flatnonzero(d == 1); off = np.flatnonzero(d == -1); ev = []
    for a, e in zip(on, off):
        if ev and (a - ev[-1][1]) * FR < gap: ev[-1][1] = e
        else: ev.append([a, e])
    return [(a * FR, e * FR) for a, e in ev if (e - a) * FR >= 0.04]


def seg_f1_class(prob_c, Yc, thr, med):
    P = np.stack([median_filter((p >= thr).astype(np.uint8), size=med) if med > 1 else (p >= thr) for p in prob_c]).astype(bool)
    P = P.reshape(len(P), 10, 25).max(2); G = Yc.reshape(len(Yc), 10, 25).max(2).astype(bool)
    tp = (P & G).sum(); fp = (P & ~G).sum(); fn = (~P & G).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def frame_targets(L, clips):
    Y = np.zeros((len(clips), 250, C), np.uint8)
    for i, c in enumerate(clips):
        for e in L[c]['events']:
            if e['type'] in CLASSES: Y[i, int(e['onset'] / FR):int(np.ceil(e['offset'] / FR)) + 1, CLASSES.index(e['type'])] = 1
    return Y


def tune(prob, Y):
    best = {}
    for k, c in enumerate(CLASSES):
        cand = [(seg_f1_class(prob[:, :, k], Y[:, :, k], t, m), t, m) for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7) for m in (1, 3, 5, 9)]
        f, t, m = max(cand); best[c] = dict(thr=t, med=m, val_segF1=round(float(f), 3))
    return best


def detect(prob, clips, pp):
    out = {}
    for i, c in enumerate(clips):
        out[c] = [dict(event_label=cl, onset=round(a, 2), offset=round(b, 2), filename=c,
                       score=round(float(prob[i, int(a / FR):max(int(b / FR), int(a / FR) + 1), k].mean()), 3))
                  for k, cl in enumerate(CLASSES) for a, b in to_events(prob[i, :, k], pp[cl]['thr'], pp[cl]['med'], GAP[cl])]
    return out


if __name__ == '__main__':
    clips_val = np.load(f'{DATA}/val.npz')['clips']; clips_te = np.load(f'{DATA}/test.npz')['clips']
    Lv, Lt = labels('val'), labels('test')
    pv = np.load(f'{W}/probs_val.npy').astype(np.float32); pt = np.load(f'{W}/probs_test.npy').astype(np.float32)
    pp = tune(pv, frame_targets(Lv, clips_val)); json.dump(pp, open(f'{W}/postproc.json', 'w'), indent=1)
    est = detect(pt, clips_te, pp)
    # ---- standard SED metrics on known classes (test)
    ev = sed_eval.sound_event.EventBasedMetrics(event_label_list=CLASSES, t_collar=0.2, percentage_of_length=0.2)
    sg = sed_eval.sound_event.SegmentBasedMetrics(event_label_list=CLASSES, time_resolution=1.0)
    for c in clips_te:
        ref = dcase_util.containers.MetaDataContainer([dict(event_label=e['type'], onset=e['onset'], offset=e['offset'], filename=c)
                                                       for e in Lt[c]['events'] if e['type'] in CLASSES])
        es = dcase_util.containers.MetaDataContainer([{k: v for k, v in e.items() if k != 'score'} for e in est[c]])
        ev.evaluate(ref, es); sg.evaluate(ref, es)
    er, sr = ev.results(), sg.results()
    rows = []
    for cl in CLASSES:
        e = er['class_wise'][cl]['f_measure']; s = sr['class_wise'][cl]['f_measure']
        rows.append(dict(type=cl, event_F1=round(e['f_measure'], 3), event_P=round(e['precision'], 3), event_R=round(e['recall'], 3),
                         segment_F1=round(s['f_measure'], 3), segment_P=round(s['precision'], 3), segment_R=round(s['recall'], 3)))
    M = pd.DataFrame(rows)
    # ---- clip-level detection (what scenario 1 needs: "did this sound occur in this cycle segment?")
    CL = pd.read_csv(f'{D}/meta/clips_test.csv'); CL['cid'] = CL.filename.str.replace('.flac', '', regex=False)
    CL['true'] = CL.types.fillna('').apply(lambda s: set(t for t in s.split(',') if t))
    CL['pred'] = CL.cid.map(lambda c: set(e['event_label'] for e in est[c]))
    clip_rows = []
    for cl in CLASSES:
        t = CL.true.apply(lambda s: cl in s); p = CL.pred.apply(lambda s: cl in s)
        tp, fp, fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
        clip_rows.append(dict(type=cl, clips=int(t.sum()), clip_recall=round(tp / max(tp + fn, 1), 3), clip_precision=round(tp / max(tp + fp, 1), 3),
                              false_alarm_on_no_event_clips=int((p & (CL.n_types == 0)).sum())))
    M = M.merge(pd.DataFrame(clip_rows), on='type')
    # ---- recall by level (band rise) for single-type clips
    def rise_of(r, cl):
        for kv in str(r).split(';'):
            if kv.startswith(cl + ':'): return float(kv.split(':')[1])
    lv = []
    for cl in CLASSES:
        sub = CL[CL.true.apply(lambda s: s == {cl})].copy(); sub['rise'] = sub.band_rise_db.apply(lambda r: rise_of(r, cl))
        qs = np.quantile(sub.rise, [0, 1 / 3, 2 / 3, 1])
        for lo, hi, nm in [(qs[0], qs[1], '약'), (qs[1], qs[2], '중'), (qs[2], qs[3] + 1e-9, '강')]:
            s2 = sub[(sub.rise >= lo) & (sub.rise < hi)]
            lv.append(dict(type=cl, level=nm, rise_range=f'{lo:.1f}~{hi:.1f}dB', n=len(s2), clip_recall=round(float(s2.pred.apply(lambda s: cl in s).mean()), 3)))
    LV = pd.DataFrame(lv)
    # ---- confusion on single-type clips + no-event clips
    conf = {}
    for cl in CLASSES + ['unknown_grind', '(none)']:
        sub = CL[CL.true.apply(lambda s: s == ({cl} if cl != '(none)' else set()))]
        cnt = {k: int(sub.pred.apply(lambda s: k in s).sum()) for k in CLASSES}; cnt['(nothing)'] = int(sub.pred.apply(lambda s: len(s) == 0).sum())
        conf[cl] = dict(n=len(sub), **cnt)
    CF = pd.DataFrame(conf).T
    unk = CL[CL.true.apply(lambda s: s == {'unknown_grind'})]
    summary = dict(event_macro_F1=round(er['class_wise_average']['f_measure']['f_measure'], 3),
                   segment_macro_F1=round(sr['class_wise_average']['f_measure']['f_measure'], 3),
                   no_event_clips=int((CL.n_types == 0).sum()),
                   no_event_clips_with_any_detection=int(((CL.n_types == 0) & CL.pred.apply(len).astype(bool)).sum()),
                   unknown_clips=len(unk), unknown_misattributed_to_known=int(unk.pred.apply(len).astype(bool).sum()))
    M.to_csv(f'{W}/metrics_per_type.csv', index=False); LV.to_csv(f'{W}/recall_by_level.csv', index=False); CF.to_csv(f'{W}/confusion_clip.csv')
    json.dump(summary, open(f'{W}/summary.json', 'w'), indent=1); json.dump(est, open(f'{W}/test_detections.json', 'w'))
    json.dump(detect(pv, clips_val, pp), open(f'{W}/val_detections.json', 'w'))
    print(json.dumps(summary, indent=1)); print(M.to_string(index=False)); print(LV.pivot(index='type', columns='level', values='clip_recall')); print(CF)
