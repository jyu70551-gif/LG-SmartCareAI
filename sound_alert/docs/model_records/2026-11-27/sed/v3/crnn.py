"""CRNN sound event detector (9 classes, 40 ms output frames).
usage: python3 crnn.py train [max_minutes]   (resumable, checkpoints every epoch)
       python3 crnn.py predict               (frame probabilities for val/test -> probs_<split>.npy)
"""
import sys, os, time, json, numpy as np, torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get('SEDTH', '2'))); torch.manual_seed(0); np.random.seed(0)
import os
DATA = '/home/claude/sedm3'; W = os.environ.get('SEDW', '/home/claude/sedm3/fa')
AUG = os.environ.get('SEDAUG', 'fa')        # fa | fams
CLASSES = ['inlet_hiss', 'unbalance_knock', 'rattle_buzz', 'coin_hits', 'snag_squeal', 'bearing_wear', 'door_lock', 'door_unlock', 'gear_click']
C = len(CLASSES); EPOCHS = 20


def load(split):
    d = np.load(f'{DATA}/{split}.npz')
    Y = d['Y'].reshape(len(d['Y']), 250, 2, C).max(2)          # 20 ms -> 40 ms targets
    return d['X'], Y, d['clips']


class CRNN(nn.Module):
    def __init__(s):
        super().__init__()
        def blk(ci, co, pf):
            return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(), nn.MaxPool2d((pf, 1)), nn.Dropout(0.1))
        s.cnn = nn.Sequential(blk(1, 16, 2), blk(16, 32, 2), blk(32, 64, 2), blk(64, 64, 2))   # F 64->4, T stays 250
        s.rnn = nn.GRU(64 * 4, 96, batch_first=True, bidirectional=True)
        s.out = nn.Linear(192, C)

    def forward(s, x):                       # x: (B, 64, 500) at 20 ms
        x = 0.5 * (x[..., 0::2] + x[..., 1::2])   # -> (B, 64, 250) at 40 ms
        h = s.cnn(x.unsqueeze(1))            # (B, 64, 4, 250)
        h = h.flatten(1, 2).transpose(1, 2)  # (B, 250, 256)
        h, _ = s.rnn(h)
        return s.out(h)                      # logits (B, 250, C)


def norm_stats():
    p = os.environ.get('SEDNORM', f'{DATA}/norm.npz')
    if not os.path.exists(p):
        X = np.load(f'{DATA}/train.npz')['X'][::5].astype(np.float32)
        np.savez(p, mu=X.mean((0, 2)), sd=X.std((0, 2)) + 1e-5)
    d = np.load(p); return d['mu'][:, None], d['sd'][:, None]


LN_DB = np.log(10) / 10                     # 1 dB in ln-power units (features are ln mel power)


def filter_augment(x_raw, db=(-6, 6), n_band=(3, 6), min_bw=6):
    """FilterAugment, linear type (Nam et al., ICASSP 2022; DCASE 2021 T4 3rd): 3-6 bands, +-6 dB, >=6 mel bins.
    Applied to the whole mixture, so an event's contrast against its own background is kept."""
    B, F, _ = x_raw.shape; nb = np.random.randint(n_band[0], n_band[1] + 1)
    cuts = np.sort(np.random.randint(0, F - nb * min_bw + 1, nb - 1)) + np.arange(1, nb) * min_bw
    edges = np.r_[0, cuts, F]; w = np.zeros((B, F), np.float32)
    g = np.random.uniform(db[0], db[1], (B, nb + 1))
    for i in range(nb):
        a, b = edges[i], edges[i + 1]
        w[:, a:b] = g[:, i:i + 1] + (g[:, i + 1:i + 2] - g[:, i:i + 1]) * np.linspace(0, 1, b - a)[None]
    return x_raw + torch.from_numpy((w * LN_DB).astype(np.float32))[..., None]


def freq_mixstyle(x, p=0.4, alpha=0.4, eps=1e-6):
    """Freq-MixStyle (Schmid et al. 2022; Morocutti et al. 2023): mix per-frequency mean/std between clips, alpha 0.4, p 0.4."""
    if np.random.rand() > p: return x
    mu = x.mean(2, keepdim=True); sig = (x.var(2, keepdim=True) + eps).sqrt()
    lam = torch.distributions.Beta(alpha, alpha).sample((x.shape[0], 1, 1)); perm = torch.randperm(x.shape[0])
    return (x - mu) / sig * (lam * sig + (1 - lam) * sig[perm]) + lam * mu + (1 - lam) * mu[perm]


def augment(x, y):
    """x: normalized features. time shift + level change (as v2); frequency masks replaced by FilterAugment
    (applied in the normalized domain as w/sd); optional Freq-MixStyle."""
    B = x.shape[0]
    for b in range(B):
        s = np.random.randint(0, 250)
        x[b] = torch.roll(x[b], 2 * s, -1); y[b] = torch.roll(y[b], s, 0)
        x[b] += np.random.uniform(-0.4, 0.4)
    return x, y


def seg_f1(prob, Y, thr=0.5):
    """segment-based macro F1 on 1 s segments (25 frames of 40 ms)."""
    P = (prob >= thr).reshape(len(prob), 10, 25, C).max(2); G = Y.reshape(len(Y), 10, 25, C).max(2)
    tp = (P & (G == 1)).sum((0, 1)); fp = (P & (G == 0)).sum((0, 1)); fn = (~P & (G == 1)).sum((0, 1))
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return float(f1.mean()), f1


def predict(net, X, mu, sd):
    net.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(X), 64):
            x = torch.from_numpy((X[b:b + 64].astype(np.float32) - mu) / sd)
            out.append(torch.sigmoid(net(x)).numpy())
    return np.concatenate(out)


if __name__ == '__main__':
    os.makedirs(W, exist_ok=True); mu, sd = norm_stats(); cmd = sys.argv[1]
    if cmd == 'train':
        budget = float(sys.argv[2]) * 60 if len(sys.argv) > 2 else 1e9; t0 = time.time()
        Xtr, Ytr, _ = load('train'); Xva, Yva, _ = load('val')
        net = CRNN(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
        pos = Ytr.mean((0, 1)); pw = torch.tensor(np.clip((1 - pos) / pos, 1, 30) ** 0.5, dtype=torch.float32)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        st = {'epoch': 0, 'best': -1, 'hist': []}
        if os.path.exists(f'{W}/ckpt_last.pt'):
            ck = torch.load(f'{W}/ckpt_last.pt', weights_only=False)
            net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); st = ck['st']
        for ep in range(st['epoch'], EPOCHS):
            if time.time() - t0 > budget: break
            net.train(); perm = np.random.permutation(len(Xtr)); tot = 0; te = time.time()
            for b in range(0, len(perm), 32):
                ib = perm[b:b + 32]
                xr = filter_augment(torch.from_numpy(Xtr[ib].astype(np.float32)))
                x = (xr - torch.from_numpy(mu)) / torch.from_numpy(sd); y = torch.from_numpy(Ytr[ib].astype(np.float32))
                x, y = augment(x, y)
                if AUG == 'fams': x = freq_mixstyle(x)
                loss = lossf(net(x), y); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(ib)
            sched.step()
            f1, per = seg_f1(predict(net, Xva, mu, sd), Yva)
            st['hist'].append(dict(epoch=ep, loss=tot / len(Xtr), val_segF1=f1, sec=round(time.time() - te)))
            if f1 > st['best']: st['best'] = f1; torch.save(net.state_dict(), f'{W}/best.pt')
            st['epoch'] = ep + 1
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), st=st), f'{W}/ckpt_last.pt')
            print(f'ep {ep} loss {tot / len(Xtr):.4f} val segF1 {f1:.3f} ({time.time() - te:.0f}s) per-class {np.round(per, 2)}', flush=True)
        json.dump(st['hist'], open(f'{W}/train_hist.json', 'w'), indent=1)
    elif cmd == 'predict':
        net = CRNN(); net.load_state_dict(torch.load(f'{W}/best.pt'))
        for split in ['val', 'test']:
            X, Y, clips = load(split); np.save(f'{W}/probs_{split}.npy', predict(net, X, mu, sd).astype(np.float16))
        print('saved probs')
