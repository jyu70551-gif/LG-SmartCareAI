"""Fine-tune the service CRNN with full normal washes as negatives (hard-negative retraining, plan B).

Why: on full normal washes the service CRNN flags 5-7% of 10 s windows, so every wash gets an alert. Its synthetic
training negatives came only from stable phases, so phase transitions, laundry friction and strong inlet water were
never shown as "not an event".

Data (Git-excluded, SMARTCARE_LABEL_ROOT to change): data/10초_라벨링_결과/10초_라벨링_결과
  - positives: SED_합성데이터셋_v3 train (labels), validation on its val split, report on its test split
  - negatives: full normal washes of the recordings that the service CRNN used for training (dataset_v4 'train');
    its 'val' recordings select the epoch and its 'test' recordings are only used for the final report
On normal washes only the six abnormal outputs are trained to zero; door/gear outputs are masked because real washes
contain unlabeled door and gear sounds.

  python train_wash_negatives.py features     # log-mel caches (0/-6/+6 dB for val/test), ~15 min
  python train_wash_negatives.py train        # fine-tune from assets/best.pt, checkpoints per epoch
  python train_wash_negatives.py evaluate     # baseline vs fine-tuned on unseen washes and synthetic test
Outputs: outputs/wash_negative_finetune/ (RUN env var to separate runs, EXCLUDE_GROUP=B to drop a machine group)
"""
import csv, json, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import evaluate_wash_alerts as bench  # noqa: E402

DATA = bench.DATA
FEAT = ROOT / 'outputs' / 'wash_negative_finetune' / 'features'
RUN = ROOT / 'outputs' / 'wash_negative_finetune' / os.getenv('RUN', 'run1')
GAINS = bench.GAINS
EPOCHS = int(os.getenv('EPOCHS', '8'))
SEED = 20261208


def classes():
    from detector import CLASSES, NORMAL
    return CLASSES, [c for c in CLASSES if c not in NORMAL]


def recording_split():
    split = json.loads((DATA / 'SED_모델_CRNN_v3/dataset_v4_summary.json').read_text(encoding='utf-8'))
    return {f: s for s in ('train', 'val', 'test') for f in split[s]['recordings']}


def machine_group():
    out = {}
    for row in csv.reader(open(DATA / 'file_summary.csv', encoding='utf-8-sig')):
        if row[0] != 'file' and not row[1].startswith('중복'): out[row[0]] = row[1][0]
    return out


# ---------- features ----------
def logmel_batch(windows, mel, torch):
    """Same input as Detector.input_features before normalization: PCM16-quantized, ln(mel + 1e-8)[:, :500]."""
    out = np.zeros((len(windows), 64, 500), np.float16)
    with torch.inference_mode():
        for i, y in enumerate(windows):
            q = (np.clip(y, -1, 1) * 32767).astype('<i2').astype(np.float32) / 32768
            out[i] = torch.log(mel(torch.from_numpy(q)) + 1e-8)[:, :500].numpy()
    return out


def features():
    import soundfile as sf, torch, torchaudio
    torch.set_num_threads(6)
    mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=1024, hop_length=320, n_mels=64, f_min=20, f_max=8000)
    CLASSES, _ = classes(); FEAT.mkdir(parents=True, exist_ok=True)
    syn = DATA / 'SED_합성데이터셋_v3'
    for split in ('train', 'val', 'test'):
        events = defaultdict(list)
        for r in csv.DictReader(open(syn / f'meta/strong_{split}.tsv', encoding='utf-8'), delimiter='\t'):
            if r['event_label']: events[r['filename']].append((float(r['onset']), float(r['offset']), r['event_label']))
        names = sorted(r['filename'] for r in csv.DictReader(open(syn / f'meta/clips_{split}.csv', encoding='utf-8-sig')))
        Y = np.zeros((len(names), 250, len(CLASSES)), np.uint8); U = np.zeros(len(names), bool)
        audio = []
        for i, n in enumerate(names):
            y, sr = sf.read(syn / f'audio/{split}/{n}', dtype='float32'); assert sr == 16000 and y.ndim == 1
            audio.append(np.pad(y, (0, max(0, 160000 - len(y))))[:160000])
            for on, off, lab in events[n]:
                if lab == 'unknown_grind': U[i] = True; continue
                Y[i, int(on / .04):int(np.ceil(off / .04)), CLASSES.index(lab)] = 1
        for g, a in (GAINS.items() if split != 'train' else [('0', 1.0)]):
            np.save(FEAT / f'synth_{split}_g{g}.npy', logmel_batch([x * a for x in audio], mel, torch))
        np.savez(FEAT / f'synth_{split}_meta.npz', Y=Y, unknown=U, names=np.array(names))
        print('synthetic', split, len(names), flush=True)
    rec = recording_split()
    per = {s: dict(X={g: [] for g in GAINS}, files=[], window=[]) for s in ('train', 'val', 'test')}
    for name, audio in bench.full_washes():
        s = rec.get(name, 'train'); n = len(audio) // 160000
        wins = [audio[w * 160000:(w + 1) * 160000] for w in range(n)]
        for g, a in (GAINS.items() if s != 'train' else [('0', 1.0)]):
            per[s]['X'][g].append(logmel_batch([x * a for x in wins], mel, torch))
        per[s]['files'] += [name] * n; per[s]['window'] += list(range(n))
        print('wash', s, name, n, flush=True)
    for s, d in per.items():
        for g, xs in d['X'].items():
            if xs: np.save(FEAT / f'wash_{s}_g{g}.npy', np.concatenate(xs))
        np.savez(FEAT / f'wash_{s}_meta.npz', files=np.array(d['files']), window=np.array(d['window']))


# ---------- model helpers ----------
def load_net(path=ROOT / 'assets/best.pt'):
    """Service Detector (CRNN + norm + postproc), optionally with other weights of the same architecture."""
    import torch
    from detector import Detector
    det = Detector()
    if Path(path) != ROOT / 'assets/best.pt':
        det.net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    torch.set_num_threads(int(os.getenv('THREADS', '6')))      # Detector pins 2 threads for serving
    return det


def predict(net, X, mu, sd, torch, bs=64):
    net.eval(); out = []
    with torch.inference_mode():
        for i in range(0, len(X), bs):
            x = torch.from_numpy(((X[i:i + bs].astype(np.float32) - mu) / sd).astype(np.float32))
            out.append(torch.sigmoid(net(x)).numpy().astype(np.float16))
    return np.concatenate(out)


def window_hits(probs, postproc, abn, CLASSES):
    """[N, abnormal type] window has >=1 active frame at the detector thresholds (= an event the server would emit)."""
    from scipy.ndimage import median_filter
    H = np.zeros((len(probs), len(abn)), bool)
    for ti, t in enumerate(abn):
        p = probs[:, :, CLASSES.index(t)].astype(np.float32) >= postproc[t]['thr']
        H[:, ti] = median_filter(p.astype(np.uint8), size=(1, postproc[t]['med']), mode='constant').any(1)
    return H


# ---------- train ----------
def filter_augment(x_raw, torch, db=(-6, 6), n_band=(3, 6), min_bw=6):
    """FilterAugment linear (as in SED_모델_CRNN_v3/crnn.py)."""
    B, F, _ = x_raw.shape; nb = np.random.randint(n_band[0], n_band[1] + 1)
    cuts = np.sort(np.random.randint(0, F - nb * min_bw + 1, nb - 1)) + np.arange(1, nb) * min_bw
    edges = np.r_[0, cuts, F]; w = np.zeros((B, F), np.float32)
    g = np.random.uniform(db[0], db[1], (B, nb + 1))
    for i in range(nb):
        a, b = edges[i], edges[i + 1]
        w[:, a:b] = g[:, i:i + 1] + (g[:, i + 1:i + 2] - g[:, i:i + 1]) * np.linspace(0, 1, b - a)[None]
    return x_raw + torch.from_numpy((w * np.log(10) / 10).astype(np.float32))[..., None]


def train():
    import torch, torch.nn as nn
    torch.set_num_threads(int(os.getenv('THREADS', '6'))); torch.manual_seed(SEED); np.random.seed(SEED)
    CLASSES, ABN = classes(); abn_idx = [CLASSES.index(t) for t in ABN]
    RUN.mkdir(parents=True, exist_ok=True)
    det = load_net(); net = det.net; mu, sd = det.mu.astype(np.float32), det.sd.astype(np.float32)
    postproc = det.config
    Xs = np.load(FEAT / 'synth_train_g0.npy', mmap_mode='r'); Ys = np.load(FEAT / 'synth_train_meta.npz')['Y']
    wm = np.load(FEAT / 'wash_train_meta.npz'); Xw = np.load(FEAT / 'wash_train_g0.npy', mmap_mode='r')
    keep = np.ones(len(Xw), bool)
    if os.getenv('EXCLUDE_GROUP'):
        g = machine_group(); keep = np.array([g[f] != os.getenv('EXCLUDE_GROUP') for f in wm['files']])
    # hard negatives: windows the service model already flags get 4x sampling weight
    base_hits = window_hits(predict(net, Xw, mu, sd, torch), postproc, ABN, CLASSES).any(1)
    weight = np.where(base_hits, 4.0, 1.0) * keep; weight /= weight.sum()
    print(f'negatives {keep.sum()} windows, flagged by service model {int((base_hits & keep).sum())}', flush=True)
    Xsv = np.load(FEAT / 'synth_val_g0.npy'); Ysv = np.load(FEAT / 'synth_val_meta.npz')['Y']
    Xwv = np.load(FEAT / 'wash_val_g0.npy'); wvf = np.load(FEAT / 'wash_val_meta.npz')['files']

    pos = Ys.mean((0, 1)); pw = torch.tensor(np.clip((1 - pos) / np.maximum(pos, 1e-6), 1, 30) ** .5, dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw, reduction='none')
    lr = float(os.getenv('LR', '3e-4'))
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    mask_neg = torch.zeros(len(CLASSES)); mask_neg[abn_idx] = 1           # normal washes: train abnormal outputs only
    muT, sdT = torch.from_numpy(mu), torch.from_numpy(sd)

    def evaluate_val(tag):
        ps = predict(net, Xsv, mu, sd, torch); pw_ = predict(net, Xwv, mu, sd, torch)
        Hs = window_hits(ps, postproc, ABN, CLASSES); Hw = window_hits(pw_, postproc, ABN, CLASSES)
        recall = {t: float(Hs[Ysv[:, :, CLASSES.index(t)].any(1), ti].mean()) for ti, t in enumerate(ABN)}
        per_wash = {f: int(Hw[wvf == f].any(1).sum()) for f in dict.fromkeys(wvf)}
        return dict(tag=tag, synth_val_recall=recall, mean_recall=float(np.mean(list(recall.values()))),
                    min_recall=float(min(recall.values())), val_window_fa=float(Hw.any(1).mean()),
                    val_window_fa_by_type={t: float(Hw[:, ti].mean()) for ti, t in enumerate(ABN)},
                    val_flagged_windows_per_wash=per_wash)

    hist = [evaluate_val('service')]; print(json.dumps(hist[-1], ensure_ascii=False), flush=True)
    n_neg = int(os.getenv('NEG_PER_EPOCH', str(len(Xs))))
    for ep in range(EPOCHS):
        net.train(); t0 = time.time(); tot = 0.0
        neg = np.random.choice(len(Xw), n_neg, p=weight)
        items = np.r_[np.arange(len(Xs)), -1 - neg]; np.random.shuffle(items)       # >=0 synthetic, <0 wash
        for b in range(0, len(items), 32):
            ib = items[b:b + 32]
            xr = np.stack([Xs[i] if i >= 0 else Xw[-1 - i] for i in ib]).astype(np.float32)
            y = np.stack([Ys[i] if i >= 0 else np.zeros((250, len(CLASSES)), np.uint8) for i in ib]).astype(np.float32)
            m = torch.stack([torch.ones(len(CLASSES)) if i >= 0 else mask_neg for i in ib])[:, None, :]
            x = torch.from_numpy(xr)
            x = x + torch.from_numpy((np.random.uniform(-6, 6, (len(ib), 1, 1)) * np.log(10) / 10).astype(np.float32))  # volume
            x = filter_augment(x, torch)
            x = (x - muT) / sdT; y = torch.from_numpy(y)
            for k in range(len(ib)):                                                 # circular time shift (labels follow)
                s = np.random.randint(0, 250); x[k] = torch.roll(x[k], 2 * s, -1); y[k] = torch.roll(y[k], s, 0)
            loss = (lossf(net(x), y) * m).sum() / m.expand_as(y).sum()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(ib)
        sched.step()
        torch.save(net.state_dict(), RUN / f'epoch{ep}.pt')
        hist.append(dict(evaluate_val(f'epoch{ep}'), loss=tot / len(items), sec=round(time.time() - t0)))
        print(json.dumps(hist[-1], ensure_ascii=False), flush=True)
        (RUN / 'history.json').write_text(json.dumps(hist, ensure_ascii=False, indent=1), encoding='utf-8')
    # epoch selection: keep synthetic recall close to the service model, then fewest flagged validation windows
    base = hist[0]
    ok = [h for h in hist[1:] if h['mean_recall'] >= base['mean_recall'] - .01 and h['min_recall'] >= base['min_recall'] - .03]
    best = min(ok or hist[1:], key=lambda h: (h['val_window_fa'], -h['mean_recall']))
    (RUN / 'selected.json').write_text(json.dumps(dict(selected=best['tag'], rule='recall within 0.01 mean / 0.03 min of service, then lowest validation-wash window FA',
                                                       recall_constraint_met=bool(ok)), ensure_ascii=False, indent=1), encoding='utf-8')
    print('selected', best['tag'], flush=True)


# ---------- evaluate ----------
def evaluate():
    import torch
    torch.set_num_threads(6)
    CLASSES, ABN = classes()
    sel = json.loads((RUN / 'selected.json').read_text(encoding='utf-8'))['selected']
    models = {'service': ROOT / 'assets/best.pt', 'finetuned': RUN / f'{sel}.pt'}
    rec, group = recording_split(), machine_group()
    out = dict(selected=sel, models={})
    sm = {s: np.load(FEAT / f'synth_{s}_meta.npz') for s in ('val', 'test')}
    for mname, path in models.items():
        det = load_net(path); mu, sd = det.mu.astype(np.float32), det.sd.astype(np.float32); postproc = det.config
        P = {}
        for s in ('val', 'test'):
            for g in GAINS:
                P[('wash', s, g)] = predict(det.net, np.load(FEAT / f'wash_{s}_g{g}.npy', mmap_mode='r'), mu, sd, torch)
                P[('synth', s, g)] = predict(det.net, np.load(FEAT / f'synth_{s}_g{g}.npy', mmap_mode='r'), mu, sd, torch)
        res = {}
        files = {s: np.load(FEAT / f'wash_{s}_meta.npz')['files'] for s in ('val', 'test')}
        # 1) server-equivalent windows and washes at detector thresholds, with a shared repeat count k
        for s in ('val', 'test'):
            names = list(dict.fromkeys(files[s]))
            for g in GAINS:
                H = window_hits(P[('wash', s, g)], postproc, ABN, CLASSES)
                counts = np.stack([H[files[s] == f].sum(0) for f in names])            # [wash, type]
                res[f'{s}_{g}dB'] = dict(window_fa=round(float(H.any(1).mean()), 4),
                                         window_fa_by_type={t: round(float(H[:, ti].mean()), 4) for ti, t in enumerate(ABN)},
                                         washes=len(names),
                                         washes_notified_by_repeats={k: int((counts >= k).any(1).sum()) for k in (1, 2, 3, 4, 5)},
                                         notified_washes_k1={f: [t for t, c in zip(ABN, counts[i]) if c >= 1] for i, f in enumerate(names) if (counts[i] >= 1).any()})
            for g in GAINS:
                Hs = window_hits(P[('synth', s, g)], postproc, ABN, CLASSES); Y = sm[s]['Y']
                res[f'synth_{s}_recall_{g}dB'] = {t: round(float(Hs[Y[:, :, CLASSES.index(t)].any(1), ti].mean()), 3) for ti, t in enumerate(ABN)}
                neg = ~Y[:, :, [CLASSES.index(t) for t in ABN]].any((1, 2)) & ~sm[s]['unknown']
                res[f'synth_{s}_negclip_fa_{g}dB'] = round(float(Hs[neg].any(1).mean()), 4)
        # 2) wash-level policy fitted on validation washes only (same procedure as evaluate_wash_alerts), reported on test
        C = {}; Pv = []
        for s in ('val', 'test'):
            names = list(dict.fromkeys(files[s])); per_g = []
            for g in GAINS:
                Hd = bench.active_frames(P[('wash', s, g)], ABN, CLASSES, postproc)[..., None] >= bench.MIN_FRAMES
                per_g.append(np.stack([Hd[files[s] == f].sum(0) for f in names]))
            C[s] = (names, np.stack(per_g).astype(np.int16))
        for split in ('val', 'test'):
            per_g = []
            for g in GAINS:
                Hd = bench.active_frames(P[('synth', split, g)], ABN, CLASSES, postproc)[..., None] >= bench.MIN_FRAMES
                Y = sm[split]['Y']
                per_g.append(np.stack([Hd[Y[:, :, CLASSES.index(t)].any(1), ti].mean(0) for ti, t in enumerate(ABN)]))
            Pv.append(np.stack(per_g))
        try:
            rule = bench.select(C['val'][1], Pv[0], ABN, postproc, max_exceed=0)
            names, Ct = C['test']
            res['fitted_policy'] = dict(rules=bench.as_policy_rules(rule),
                                        test_washes_notified={g: int(bench.notify(Ct[gi], rule, ABN).any(1).sum()) for gi, g in enumerate(GAINS)},
                                        synthetic_test_recall=bench.recall_report(Pv[1], rule, ABN, postproc))
        except SystemExit as e:
            res['fitted_policy'] = dict(error=str(e))
        out['models'][mname] = res
        print(mname, json.dumps({k: v for k, v in res.items() if 'notified_washes' not in k}, ensure_ascii=False)[:3000], flush=True)
    out['test_groups'] = {f: group[f] for f in dict.fromkeys(np.load(FEAT / 'wash_test_meta.npz')['files'])}
    (RUN / 'evaluation.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=int), encoding='utf-8')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    {'features': features, 'train': train, 'evaluate': evaluate}.get(cmd, lambda: sys.exit(__doc__))()
