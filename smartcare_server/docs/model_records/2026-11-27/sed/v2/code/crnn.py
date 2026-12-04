"""CRNN sound event detector (9 classes, 40 ms output frames).
usage: python3 crnn.py train [max_minutes]   (resumable, checkpoints every epoch)
       python3 crnn.py predict               (frame probabilities for val/test -> probs_<split>.npy)
"""
import sys, os, time, json, numpy as np, torch, torch.nn as nn
torch.set_num_threads(2); torch.manual_seed(0); np.random.seed(0)
W = '/home/claude/sedm2'
CLASSES = ['inlet_hiss', 'unbalance_knock', 'rattle_buzz', 'coin_hits', 'snag_squeal', 'bearing_wear', 'door_lock', 'door_unlock', 'gear_click']
C = len(CLASSES); EPOCHS = 20


def load(split):
    d = np.load(f'{W}/{split}.npz')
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
    p = f'{W}/norm.npz'
    if not os.path.exists(p):
        X = np.load(f'{W}/train.npz')['X'][::5].astype(np.float32)
        np.savez(p, mu=X.mean((0, 2)), sd=X.std((0, 2)) + 1e-5)
    d = np.load(p); return d['mu'][:, None], d['sd'][:, None]


def augment(x, y):
    B = x.shape[0]
    for b in range(B):
        s = np.random.randint(0, 250)                                  # circular time shift (labels follow)
        x[b] = torch.roll(x[b], 2 * s, -1); y[b] = torch.roll(y[b], s, 0)
        for _ in range(2):                                             # frequency masks
            f0 = np.random.randint(0, 56); x[b, f0:f0 + np.random.randint(1, 8)] = 0
        x[b] += np.random.uniform(-0.4, 0.4)                           # small level change (log domain)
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
    mu, sd = norm_stats(); cmd = sys.argv[1]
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
                x = torch.from_numpy((Xtr[ib].astype(np.float32) - mu) / sd); y = torch.from_numpy(Ytr[ib].astype(np.float32))
                x, y = augment(x, y)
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
