"""Benchmark and fit the wash-level event alert policy (alert_policy.py).

Data (Git-excluded, set SMARTCARE_LABEL_ROOT if elsewhere): data/10초_라벨링_결과/10초_라벨링_결과
  - labels_10s.csv + 10초_클립/: full normal washes (43 unique recordings) rebuilt from consecutive 10 s clips
  - SED_합성데이터셋_v3/: synthetic event clips with labels (val: policy fitting, test: reporting)
  - SED_모델_CRNN_v3/dataset_v4_summary.json: which recordings the service CRNN used for training/validation/test

Steps
  python evaluate_wash_alerts.py dump                 # frame probabilities at 0/-6/+6 dB (cache, ~30 min CPU)
  python evaluate_wash_alerts.py fit --write-policy   # holdout: fit on 'val' washes, report 'test' -> assets/alert_policy.json
  python evaluate_wash_alerts.py fit --protocol cv    # cross-validation over all washes (only for a CRNN that was not
                                                      # trained on these washes; the 2026-12-08 CRNN was, see below)

Protocols. holdout (default): the service CRNN (2026-12-08, train_wash_negatives.py) was fine-tuned on the full normal
washes of the dataset_v4 'train' recordings, so rules are fitted only on its 'val' washes (5) and reported on its
'test' washes (10), which no model saw. cv: random 5-fold and leave-machine-group-out over all 43 washes, then refit
on all; used for the previous CRNN. The cache records the weights hash and is refused for other weights.

Policy family: for each abnormal type a threshold, a minimum number of active 40 ms frames in the 10 s window
(min_frames) and a number of qualifying windows per wash (repeats). Each type is chosen automatically (per fold):
  - normal side: worst case over volume 0/-6/+6 dB; the count ignores the `max_exceed` highest fitting washes so one
    outlier recording cannot dictate the policy; require repeats > that count
  - event side: synthetic validation clips, worst volume; wash recall >= 0.95 at M=10 and >= 0.80 at M=5
  - objective: largest margin (repeats - count), then recall. A shared min_frames/repeats variant was tried and was
    worse in leave-machine-group-out evaluation, so it is not offered.
Wash recall assumes a fault appears in M windows with independent detection: P(Binomial(M, p) >= repeats). M is an
assumption, not measured from real faults. Normal-wash numbers count washes with at least one notification.
"""
import argparse, csv, hashlib, json, os, sys
from collections import defaultdict
from datetime import date
from math import comb, gcd
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parent
DATA = Path(os.getenv('SMARTCARE_LABEL_ROOT', ROOT.parent / 'data/10초_라벨링_결과/10초_라벨링_결과'))
CACHE = ROOT / 'outputs' / 'wash_alert_eval'
SR, WIN = 16000, 160000
GAINS = {'0': 1.0, '-6': 10 ** (-6 / 20), '+6': 10 ** (6 / 20)}
THR = np.array([.5, .6, .7, .8, .85, .9, .93, .95, .97, .98, .99, .995, .998, .999])
MIN_FRAMES = np.array([1, 3, 5, 10, 15, 25, 50, 100])
REPEATS = np.arange(1, 21)
M_ASSUMED = (3, 5, 10, 20)


def detector_bits():
    sys.path.insert(0, str(ROOT))
    from detector import CLASSES, NORMAL
    return CLASSES, [c for c in CLASSES if c not in NORMAL]


# ---------- dump ----------
def to16k(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    y, sr = sf.read(path, dtype='float32', always_2d=True); y = y.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR); y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    return y


def full_washes():
    """Yield (recording, 16 kHz mono audio) rebuilt from consecutive clips plus the <10 s tail, as replay.py sends it."""
    rows = list(csv.DictReader(open(DATA / 'labels_10s.csv', encoding='utf-8-sig')))
    clips = DATA / '10초_클립'
    paths = {p.name: p for p in clips.rglob('*.mp3')}
    byfile = defaultdict(list)
    for r in rows: byfile[r['file']].append(r)
    tails = defaultdict(list)
    for p in (clips / '_자투리(10초 미만)').glob('*.mp3'): tails[p.name.rsplit('_seg_', 1)[0]].append(p)
    for name, rs in byfile.items():
        rs.sort(key=lambda r: int(r['clip_idx']))
        parts = [to16k(paths[r['clip_name']]) for r in rs if r['clip_name'] in paths]
        parts += [to16k(p) for p in sorted(tails.get(name.rsplit('.mp3', 1)[0], []))]
        yield name, np.concatenate(parts)


def dump():
    import soundfile as sf
    from detector import Detector
    det = Detector(); torch = det.torch; CLASSES, _ = detector_bits()
    CACHE.mkdir(parents=True, exist_ok=True)

    def probs(windows):
        out = {g: [] for g in GAINS}
        for i in range(0, len(windows), 32):
            for g, a in GAINS.items():
                pcm = [(np.clip(y * a, -1, 1) * 32767).astype('<i2').tobytes() for y in windows[i:i + 32]]
                with torch.inference_mode():
                    x = torch.cat([det.input_features(p) for p in pcm])
                    out[g].append(torch.sigmoid(det.net(x)).numpy().astype(np.float16))
        return {g: np.concatenate(v) for g, v in out.items()}

    syn = DATA / 'SED_합성데이터셋_v3'
    for split in ('val', 'test'):
        labels = defaultdict(set)
        for r in csv.DictReader(open(syn / f'meta/strong_{split}.tsv', encoding='utf-8'), delimiter='\t'):
            if r['event_label']: labels[r['filename']].add(r['event_label'])
        names = sorted(r['filename'] for r in csv.DictReader(open(syn / f'meta/clips_{split}.csv', encoding='utf-8-sig')))
        ys = []
        for n in names:
            y, sr = sf.read(syn / f'audio/{split}/{n}', dtype='float32'); assert sr == SR and y.ndim == 1
            ys.append(np.pad(y, (0, max(0, WIN - len(y))))[:WIN])
        P = probs(ys); Y = np.array([[c in labels[n] for c in CLASSES] for n in names])
        for g, p in P.items():
            np.savez_compressed(CACHE / f'synth_{split}_g{g}.npz', probs=p, Y=Y, names=np.array(names), weights=weights_sha())
        print('synthetic', split, len(names), flush=True)
    out, files = {g: [] for g in GAINS}, []
    for name, audio in full_washes():
        n = len(audio) // WIN
        for g, p in probs([audio[w * WIN:(w + 1) * WIN] for w in range(n)]).items(): out[g].append(p)
        files += [name] * n; print('wash', name, n, flush=True)
    for g, v in out.items():
        np.savez_compressed(CACHE / f'wash_g{g}.npz', probs=np.concatenate(v), files=np.array(files), weights=weights_sha())


# ---------- fit / evaluate ----------
def weights_sha(name='best.pt'):
    return hashlib.sha256((ROOT / 'assets' / name).read_bytes()).hexdigest()[:16]


def check_cache(d, path):
    if 'weights' not in d or str(d['weights']) != weights_sha():
        raise SystemExit(f'{path.name} was computed with other CRNN weights; rerun: python evaluate_wash_alerts.py dump')


def wash_recall(p, k, M):
    return 0.0 if k > M else float(sum(comb(M, i) * p ** i * (1 - p) ** (M - i) for i in range(int(k), M + 1)))


def active_frames(probs, abn, classes, postproc):
    """[N, type, thr] frames at/above threshold after the detector median filter (same as alert_policy.window_hits)."""
    A = np.zeros((len(probs), len(abn), len(THR)), np.uint8)
    for ti, t in enumerate(abn):
        p = probs[:, :, classes.index(t)].astype(np.float32)
        for j, th in enumerate(THR):
            A[:, ti, j] = median_filter((p >= th).astype(np.uint8), size=(1, postproc[t]['med']), mode='constant').sum(1)
    return A


def load_cache(abn, classes, postproc):
    counts, names = [], None
    for g in GAINS:
        d = np.load(CACHE / f'wash_g{g}.npz'); check_cache(d, CACHE / f'wash_g{g}.npz'); files = d['files']
        names = names or list(dict.fromkeys(files.tolist()))
        H = active_frames(d['probs'], abn, classes, postproc)[..., None] >= MIN_FRAMES        # [N, type, thr, d]
        counts.append(np.stack([H[files == f].sum(0) for f in names]).astype(np.int16))
    P = {}
    for split in ('val', 'test'):
        per = []
        for g in GAINS:
            d = np.load(CACHE / f'synth_{split}_g{g}.npz'); check_cache(d, CACHE / f'synth_{split}_g{g}.npz'); Y = d['Y']
            H = active_frames(d['probs'], abn, classes, postproc)[..., None] >= MIN_FRAMES
            per.append(np.stack([H[Y[:, classes.index(t)], ti].mean(0) for ti, t in enumerate(abn)]))
        P[split] = np.stack(per)                                                               # [gain, type, thr, d]
    return names, np.stack(counts), P                                                          # counts [gain, wash, type, thr, d]


def select(C, Pval, abn, postproc, max_exceed=1):
    """C: [gain, wash, type, thr, d] for fitting washes. Returns {type: (j, di, k)}."""
    count = np.sort(C.max(0), axis=0)[max(0, C.shape[1] - 1 - max_exceed)]   # [type, thr, d]
    worst_p = Pval.min(0)
    rule = {}
    for ti, t in enumerate(abn):
        best = None
        for j in range(len(THR)):
            if THR[j] < postproc[t]['thr']: continue          # never looser than the detector's own event threshold
            for di in range(len(MIN_FRAMES)):
                c, p = int(count[ti, j, di]), float(worst_p[ti, j, di])
                for k in REPEATS:
                    if k <= c: continue
                    r10, r5 = wash_recall(p, k, 10), wash_recall(p, k, 5)
                    if r10 < .95 or r5 < .80: continue
                    key = (int(k) - c, r5 + r10, p)
                    if best is None or key > best[0]: best = (key, j, di, int(k))
        if best is None: raise SystemExit(f'No feasible rule for {t}; raise --max-exceed or review the data')
        rule[t] = best[1:]
    return rule


def notify(Cw, rule, abn):
    """Cw: [wash, type, thr, d] -> [wash, type] would-notify."""
    return np.array([[Cw[w, ti, rule[t][0], rule[t][1]] >= rule[t][2] for ti, t in enumerate(abn)] for w in range(len(Cw))])


def as_policy_rules(rule):
    return {t: dict(threshold=float(THR[j]), min_frames=int(MIN_FRAMES[di]), repeats=k) for t, (j, di, k) in rule.items()}


def recall_report(P, rule, abn, postproc):
    out = {}
    for ti, t in enumerate(abn):
        j, di, k = rule[t]; pg = P[:, ti, j, di]
        out[t] = dict(previous_threshold=postproc[t]['thr'], clip_recall={g: round(float(x), 3) for g, x in zip(GAINS, pg)},
                      **{f'wash_recall_M{M}_worst': round(wash_recall(pg.min(), k, M), 3) for M in M_ASSUMED})
    return out


def fit(args):
    CLASSES, ABN = detector_bits()
    postproc = json.loads((ROOT / 'assets/postproc.json').read_text())
    split = json.loads((DATA / 'SED_모델_CRNN_v3/dataset_v4_summary.json').read_text(encoding='utf-8'))
    rec = {f: s for s in ('train', 'val', 'test') for f in split[s]['recordings']}
    group = {}
    for row in csv.reader(open(DATA / 'file_summary.csv', encoding='utf-8-sig')):
        if row[0] != 'file' and not row[1].startswith('중복'): group[row[0]] = row[1][0]
    names, C, P = load_cache(ABN, CLASSES, postproc)
    idx = {f: i for i, f in enumerate(names)}
    test = [f for f in names if rec.get(f) == 'test']; rest = [f for f in names if f not in test]
    base = {t: (int(np.argmin(abs(THR - postproc[t]['thr']))), 0, 1) for t in ABN}
    exceed = args.max_exceed if args.max_exceed is not None else (0 if args.protocol == 'holdout' else 1)
    report = dict(date=str(date.today()), protocol=args.protocol, max_exceed=exceed, washes=len(names), weights_sha256_16=weights_sha(),
                  machine_groups={G: sum(group[f] == G for f in names) for G in 'ABC'}, evaluation={})

    def held_out(name, fitw, held):
        rule = select(C[:, fitw], P['val'], ABN, postproc, exceed)
        alerts = {g: {} for g in GAINS}
        for gi, g in enumerate(GAINS):
            for w, a in zip(held, notify(C[gi, held], rule, ABN)):
                if a.any(): alerts[g][names[w]] = [t for t, x in zip(ABN, a) if x]
        return rule, alerts

    def summarize(alerts, held):
        any_gain = set().union(*map(set, alerts.values()))
        return dict(washes=len(held), normal_washes_notified={g: len(v) for g, v in alerts.items()}, any_volume=len(any_gain),
                    by_machine_group_any_volume={G: sum(group[f] == G for f in any_gain) for G in 'ABC'}, alerts=alerts)

    if args.protocol == 'holdout':
        val = [idx[f] for f in names if rec.get(f) == 'val']; held = [idx[f] for f in test]
        final, alerts = held_out('holdout', val, held)
        report['evaluation']['test_washes'] = summarize(alerts, held)
        report['evaluation']['test_washes']['detector_thresholds_k1'] = {
            g: int(notify(C[gi, held], base, ABN).any(1).sum()) for gi, g in enumerate(GAINS)}
    else:
        rng = np.random.default_rng(0); shuffled = rest[:]; rng.shuffle(shuffled)
        for pname, folds in {'random_5fold': [test] + [shuffled[i::4] for i in range(4)],
                             'leave_machine_group_out': [[f for f in names if group[f] == G] for G in 'ABC']}.items():
            merged = {g: {} for g in GAINS}
            for fold in folds:
                _, alerts = held_out(pname, [idx[f] for f in names if f not in fold], [idx[f] for f in fold])
                for g in GAINS: merged[g].update(alerts[g])
            report['evaluation'][pname] = summarize(merged, names)
        final = select(C, P['val'], ABN, postproc, exceed)          # deployment: refit on all washes
    report['policy'] = as_policy_rules(final)
    report['synthetic_test_recall'] = recall_report(P['test'], final, ABN, postproc)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f'report_{args.protocol}.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'evaluation'}, ensure_ascii=False, indent=1))
    for pname, r in report['evaluation'].items():
        print(pname, r['normal_washes_notified'], 'any volume', r['any_volume'], 'of', r['washes'], r['by_machine_group_any_volume'])
    if args.write_policy:
        policy = dict(format='wash-repeat-v1', created=str(date.today()), rules=as_policy_rules(final),
                      model=dict(weights_sha256_16=weights_sha(), postproc_sha256_16=weights_sha('postproc.json')),
                      fitted_on=dict(protocol=args.protocol, max_exceed=exceed,
                                     normal_washes='dataset_v4 val (5)' if args.protocol == 'holdout' else f'all ({len(names)})',
                                     recall_assumption='fault in >=5-10 windows per wash'),
                      evaluation={p: dict(washes=r['washes'], normal_washes_notified=r['normal_washes_notified'], any_volume=r['any_volume'])
                                  for p, r in report['evaluation'].items()})
        (ROOT / 'assets/alert_policy.json').write_text(json.dumps(policy, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        print('wrote assets/alert_policy.json')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('dump')
    f = sub.add_parser('fit'); f.add_argument('--write-policy', action='store_true')
    f.add_argument('--max-exceed', type=int, default=None, help='default 0 (holdout) / 1 (cv)')
    f.add_argument('--protocol', choices=('holdout', 'cv'), default='holdout')
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    dump() if args.cmd == 'dump' else fit(args)
