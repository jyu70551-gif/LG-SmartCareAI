"""
[프로토콜 9 — 결과 보기 전 고정] 새 기종 동작 분류 개선 (정답 없는 새 기종 소리만 사용)
- 기준: T1(프로토콜 8 채택, 팽창 1~256, 3600초 구간). 디코더 v3. 평가 A(기종 빼기)만.
- U1 = T1 + 특징 비틀기(학습 구간마다): 멜 대역 이동 ±3칸(평균·표준편차 같이), 대역별 대비 배율 exp(N(0,0.3)) 를
       부드럽게(멜 축 8칸 이동평균) 곱함, 대역 가리기 1곳(최대 8칸, 0으로), 소리크기 특징 배율 exp(N(0,0.3)).
- U2 = U1 + 자기 학습: 새 기종 회차를 시드 0으로 반씩(가, 나) 나눔. 가의 소리에 U1+v3 예측 동작을 임시 정답으로,
       U1 출력 최대확률 < 0.6 인 초는 제외. U1 가중치에서 10에포크(배치 = 원래 기종 8 + 가 8 구간) 추가 학습 → 나 평가. 반대로도.
       추가 학습의 에포크 선택은 하지 않고 마지막 에포크 사용(새 기종 정답을 보지 않기 위해).
- 공정 비교를 위해 T1·U1도 같은 '나/가' 회차로 평가(모델은 반 나누기와 무관하므로 전체 회차 평가와 동일).
- 지표: 동작 정확도(6동작: 급수·가열·회전·배수·탈수·정지; 세탁·헹굼은 회전으로 합침), 동작 macro-F1, 7단계 macro-F1, 큰 기간 정확도.
- 합격: 평가 A 전체에서 (U2 - T1) 동작 정확도 회차 단위 짝지은 부트스트랩 95% CI 하한 > 0. U1-T1 은 보고만.
"""
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_larco as L  # noqa: E402
from seg_larco_tcn import macro_labels, norm  # noqa: E402
import seg_larco_tcn2 as P  # noqa: E402


def period(y):  # period_eval.py 와 같은 규칙 (세탁 기간 / 헹굼 기간 / 최종 탈수)
    p = np.zeros(len(y), int)
    spins = [(s, e) for t, s, e in L.runs(y) if t == 5 and e - s >= 30]
    if spins:
        p[spins[0][0]:] = 1
        p[spins[-1][0]:] = 2
    return p


HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(6)
DIL = [1, 2, 4, 8, 16, 32, 64, 128, 256]
CROP = 3600


def augment(x, rng):
    """x [T,129] 회차 정규화된 특징."""
    x = x.copy()
    k = rng.randint(-3, 4)
    if k:
        for a, b in ((0, 64), (64, 128)):
            x[:, a:b] = np.roll(x[:, a:b], k, axis=1)
            if k > 0:
                x[:, a:a + k] = x[:, a + k:a + k + 1]
            else:
                x[:, b + k:b] = x[:, b + k - 1:b + k]
    g = uniform_filter1d(rng.normal(0, 0.3, 64), 8, mode="nearest")
    g = np.exp(g).astype(np.float32)
    x[:, :64] *= g
    x[:, 64:128] *= g
    w = rng.randint(1, 9)
    s = rng.randint(0, 64 - w)
    x[:, s:s + w] = 0
    x[:, 64 + s:64 + s + w] = 0
    x[:, 128] *= np.float32(np.exp(rng.normal(0, 0.3)))
    return x


def macro_f1(p, g, K):
    f = [2 * ((p == k) & (g == k)).sum() / max(1, (p == k).sum() + (g == k).sum()) for k in range(K) if (g == k).any()]
    return float(np.mean(f))


def class_w(arrs):
    cnt = np.bincount(np.concatenate(arrs), minlength=6).astype(np.float32)
    return torch.tensor(cnt.sum() / (6 * np.maximum(cnt, 1)))


def batch_from(pool_ids, Xn, Y, n, rng, aug, M=None):
    xs, ys = [], []
    for _ in range(n):
        c = pool_ids[rng.randint(len(pool_ids))]
        s = rng.randint(0, max(1, len(Xn[c]) - CROP))
        x = Xn[c][s:s + CROP]
        y = Y[c][s:s + CROP].copy()
        if M is not None:
            y[~M[c][s:s + CROP]] = -100
        xs.append(augment(x, rng) if aug else x)
        ys.append(y)
    return xs, ys


def train_source(tr_ids, data, aug):
    rng = np.random.RandomState(0)
    ids = list(rng.permutation(tr_ids))
    nv = max(1, int(0.15 * len(ids)))
    va, tr = ids[:nv], ids[nv:]
    Xn = {c: norm(data[c]["X"]) for c in tr_ids}
    ya = {c: L.P7_TO_ACT[data[c]["y"]] for c in tr_ids}
    w = class_w([ya[c] for c in tr])
    torch.manual_seed(0)
    net = P.Net(DIL, False)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    best = (-1, None, -1)
    for ep in range(30):
        net.train()
        for b in range(25):
            xs, ys = batch_from(tr, Xn, ya, 16, rng, aug)
            m = min(len(v) for v in xs)
            x = torch.tensor(np.stack([v[:m] for v in xs]))
            y = torch.tensor(np.stack([v[:m] for v in ys]))
            loss = nn.functional.cross_entropy(net(x)[0].reshape(-1, 6), y.reshape(-1), weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(np.mean([macro_f1(net(torch.tensor(Xn[c])[None])[0][0].argmax(1).numpy(), ya[c], 6) for c in va]))
        if v > best[0]:
            best = (v, {k: t.clone() for k, t in net.state_dict().items()}, ep)
    net.load_state_dict(best[1])
    net.eval()
    return net, best[0], best[2], tr, Xn, ya, w


def adapt(net0, src, Xn_src, ya_src, w, tgt_ids, Xt, pseudo, mask):
    net = P.Net(DIL, False)
    net.load_state_dict(net0.state_dict())
    rng = np.random.RandomState(1)
    torch.manual_seed(1)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-3)
    for ep in range(10):
        net.train()
        for b in range(25):
            xs, ys = batch_from(src, Xn_src, ya_src, 8, rng, True)
            xt, yt = batch_from(tgt_ids, Xt, pseudo, 8, rng, True, mask)
            xs, ys = xs + xt, ys + yt
            m = min(len(v) for v in xs)
            x = torch.tensor(np.stack([v[:m] for v in xs]))
            y = torch.tensor(np.stack([v[:m] for v in ys]).astype(np.int64))
            loss = nn.functional.cross_entropy(net(x)[0].reshape(-1, 6), y.reshape(-1), weight=w, ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def infer(net, X, g3, pool, gts):
    with torch.no_grad():
        lps = [torch.log_softmax(net(torch.tensor(norm(x))[None])[0][0], 1).numpy() for x in X]
    return lps, pool.map(P.decode, [(lp, g3, gt) for lp, gt in zip(lps, gts)])


def metrics(pred7, gt7):
    pa, ga = L.P7_TO_ACT[pred7], L.P7_TO_ACT[gt7]
    return dict(act_acc=float((pa == ga).mean()), act_f1=macro_f1(pa, ga, 6), f1_7=macro_f1(pred7, gt7, 7),
                period_acc=float((period(pred7) == period(gt7)).mean()))


def run_machine(mch, ids, data, pool):
    te = [c for c in ids if L.machine(c) == mch]
    tr = [c for c in ids if L.machine(c) != mch]
    mn, mean, trans, st, _, _ = L.stats([data[c]["y"] for c in tr])
    g3 = L.grammar_v3(mn, mean, trans, st)
    gts = [data[c]["y"] for c in te]
    out = {c: {} for c in te}
    preds = {c: {} for c in te}
    t0 = time.time()
    netT1, vf, ep, *_ = train_source(tr, data, False)
    _, rs = infer(netT1, [data[c]["X"] for c in te], g3, pool, gts)
    for c, r in zip(te, rs):
        out[c]["T1"] = metrics(r["pred"], data[c]["y"]); preds[c]["T1"] = r["pred"]
    print(f"  [{mch}] T1 검증F1 {vf:.3f} ep{ep} {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    netU1, vf, ep, src, Xs, ys, w = train_source(tr, data, True)
    lps, rs = infer(netU1, [data[c]["X"] for c in te], g3, pool, gts)
    for c, r, lp in zip(te, rs, lps):
        out[c]["U1"] = metrics(r["pred"], data[c]["y"]); preds[c]["U1"] = r["pred"]
    print(f"  [{mch}] U1 검증F1 {vf:.3f} ep{ep} {time.time() - t0:.0f}s", flush=True)
    # U2
    pseudo = {c: L.P7_TO_ACT[r["pred"]].astype(np.int64) for c, r in zip(te, rs)}
    mask = {c: np.exp(lp).max(1) >= 0.6 for c, lp in zip(te, lps)}
    Xt = {c: norm(data[c]["X"]) for c in te}
    halves = list(np.random.RandomState(0).permutation(te))
    h = [halves[0::2], halves[1::2]]
    used = float(np.mean(np.concatenate([mask[c] for c in te])))
    for a, b in ((0, 1), (1, 0)):
        t0 = time.time()
        net = adapt(netU1, src, Xs, ys, w, h[a], Xt, pseudo, mask)
        _, rb = infer(net, [data[c]["X"] for c in h[b]], g3, pool, [data[c]["y"] for c in h[b]])
        for c, r in zip(h[b], rb):
            out[c]["U2"] = metrics(r["pred"], data[c]["y"]); preds[c]["U2"] = r["pred"]
        print(f"  [{mch}] U2 half{a}->{b} {time.time() - t0:.0f}s (임시정답 사용 비율 {used:.2f})", flush=True)
    return out, preds


def boot(d):
    d = np.asarray(d, float)
    bs = [d[np.random.RandomState(i).randint(0, len(d), len(d))].mean() for i in range(2000)]
    return [round(float(d.mean()), 4), [round(float(v), 4) for v in np.percentile(bs, [2.5, 97.5])]]


def summarize(out, label):
    S = {}
    for m in ["T1", "U1", "U2"]:
        S[m] = {k: round(float(np.mean([out[c][m][k] for c in out])), 4) for k in ["act_acc", "act_f1", "f1_7", "period_acc"]}
    for m in ["U1", "U2"]:
        for k in ["act_acc", "act_f1", "period_acc"]:
            S[f"{m}-T1 {k}"] = boot([out[c][m][k] - out[c]["T1"][k] for c in out])
    print(label, json.dumps(S, ensure_ascii=False), flush=True)
    return S


if __name__ == "__main__":
    data = {}
    for f in sorted(glob.glob(os.path.join(HERE, "feats", "*.npz"))):
        z = np.load(f)
        ph = z["ph"].astype(int)
        data[os.path.basename(f)[:-4]] = dict(X=z["X"], ph=ph, y=macro_labels(ph))
    ids = sorted(data)
    os.makedirs(os.path.join(HERE, "pred9A"), exist_ok=True)
    result, allout = {}, {}
    with Pool(7) as pool:
        for mch in sorted({L.machine(c) for c in ids}):
            out, preds = run_machine(mch, ids, data, pool)
            allout.update(out)
            result[f"A_{mch}"] = summarize(out, f"A[{mch}]")
            for c in preds:
                np.savez_compressed(os.path.join(HERE, "pred9A", c + ".npz"), gt=data[c]["y"].astype(np.int8), **preds[c])
            json.dump(result, open(os.path.join(HERE, "adapt_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    result["A_전체"] = summarize(allout, "A[전체]")
    json.dump(result, open(os.path.join(HERE, "adapt_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALLDONE")
