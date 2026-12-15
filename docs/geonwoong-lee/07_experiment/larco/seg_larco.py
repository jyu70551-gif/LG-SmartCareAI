"""
[프로토콜 5 — 결과 보기 전 고정] LARCO 드럼세탁기, 센서 정답으로 코스 안 단계 구분
- 정답: 센서 7단계(급수,가열,세탁,헹굼,배수,탈수,정지). becken 판정기 phase_labels와 같은 규칙.
- 소리 분류: 동작 6종(급수,가열,교반,배수,탈수,정지). 교반은 '첫 탈수 전=세탁, 후=헹굼'.
  분류기: 1초 특징 + ±5초·±30초 맥락, 로지스틱 회귀(클래스 균형). 학습 프레임은 5초 간격으로 표본.
- 디코더: raw / smooth(31초) / free(6동작 HMM, 모든 전이 허용, 최소길이 동일)
          / v3(학습형 코스 문법: (동작, 첫탈수 전후) 거시상태, 학습 녹음에서 관찰된 전이만 허용·빈도 비례)
  raw/smooth/free의 세탁·헹굼은 '30초 이상 첫 탈수' 전후 규칙으로 나눔.
- 평가 A: 기종 하나 빼기(becken[정상+고장], KUBO-1, KUNFT). 평가 B: 회차 단위 5겹(기종 섞임, 시드 0).
- 지표: 7단계 정확도, macro-F1, 단계별 재현율, 급수 재현율·정밀도, 급수↔탈수 혼동.
- 합격: v3 macro-F1 - free macro-F1 의 회차 단위 짝지은 부트스트랩 95% CI 하한 > 0 (평가 A, B 각각 보고).
"""
import collections
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
PH7 = ["급수", "가열", "세탁", "헹굼", "배수", "탈수", "정지"]
ACT = ["급수", "가열", "교반", "배수", "탈수", "정지"]
P7_TO_ACT = np.array([0, 1, 2, 2, 3, 4, 5])
SPIN = 4


def machine(cid):
    m = cid.split("_")[1]
    return "becken" if m.startswith("becken") else m


def featurize(X):
    X = (X - np.median(X, 0)) / (X.std(0) + 1e-6)
    red = np.hstack([X[:, 0:64:2], X[:, 64:128:4], X[:, 128:129]])
    m5 = uniform_filter1d(red, 11, axis=0, mode="nearest")
    s5 = np.sqrt(np.maximum(uniform_filter1d(red ** 2, 11, axis=0, mode="nearest") - m5 ** 2, 0))
    m30 = uniform_filter1d(red, 61, axis=0, mode="nearest")
    return np.hstack([X, m5, s5, m30]).astype(np.float32)


def runs(y):
    out, i = [], 0
    while i < len(y):
        j = i
        while j < len(y) and y[j] == y[i]:
            j += 1
        out.append((int(y[i]), i, j))
        i = j
    return out


def phase_of(act, min_spin):
    """첫 탈수(min_spin초 이상) 시작부터 1."""
    ph = np.zeros(len(act), int)
    for t, s, e in runs(act):
        if t == SPIN and e - s >= min_spin:
            ph[s:] = 1
            break
    return ph


def to7(act, ph):
    y = np.zeros(len(act), int)
    m = {0: 0, 1: 1, 3: 4, 4: 5, 5: 6}
    for a, v in m.items():
        y[act == a] = v
    y[(act == 2) & (ph == 0)] = 2
    y[(act == 2) & (ph == 1)] = 3
    return y


class Clf:
    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        A = torch.tensor((X - self.mu) / self.sd)
        cnt = np.bincount(y, minlength=6).astype(np.float32)
        self.logprior = np.log(np.maximum(cnt, 1) / cnt.sum())
        w = torch.tensor(cnt.sum() / (6 * np.maximum(cnt, 1)))
        torch.manual_seed(0)
        self.lin = torch.nn.Linear(A.shape[1], 6)
        opt = torch.optim.LBFGS(self.lin.parameters(), max_iter=200)
        yt = torch.tensor(y)

        def cl():
            opt.zero_grad()
            l = torch.nn.functional.cross_entropy(self.lin(A), yt, weight=w) + 1e-3 * (self.lin.weight ** 2).sum()
            l.backward()
            return l
        opt.step(cl)
        return self

    def logpost(self, X):
        with torch.no_grad():
            return torch.log_softmax(self.lin(torch.tensor((X - self.mu) / self.sd)), 1).numpy()


def build(macros, succ, starts, mn, mean):
    """macros: [(act, phase)], succ: {i: [(j, w)]}, starts: [(i, w)]"""
    first, last, n = {}, {}, 0
    for i, (a, p) in enumerate(macros):
        first[i] = n
        last[i] = n + mn[(a, p)] - 1
        n += mn[(a, p)]
    typ = np.zeros(n, int)
    pha = np.zeros(n, int)
    preds = [[] for _ in range(n)]
    for i, (a, p) in enumerate(macros):
        f, l = first[i], last[i]
        typ[f:l + 1] = a
        pha[f:l + 1] = p
        for s in range(f + 1, l + 1):
            preds[s].append((s - 1, 0.0))
        out = succ.get(i, [])
        stay = 1 - 1 / max(1.5, mean[(a, p)] - mn[(a, p)] + 1)
        if out:
            preds[l].append((l, np.log(stay)))
            tot = sum(w for _, w in out)
            for j, w in out:
                preds[first[j]].append((l, np.log((1 - stay) * w / tot)))
        else:
            preds[l].append((l, 0.0))
    pm = max(len(p) for p in preds)
    pi = np.zeros((n, pm), int)
    pl = np.full((n, pm), -np.inf)
    for s, p in enumerate(preds):
        for k, (a, v) in enumerate(p):
            pi[s, k] = a
            pl[s, k] = v
    start = np.full(n, -np.inf)
    tot = sum(w for _, w in starts)
    for i, w in starts:
        start[first[i]] = np.log(w / tot)
    return typ, pha, pi, pl, start


def viterbi(E, hmm):
    typ, pha, pi, pl, start = hmm
    T, n = len(E), len(typ)
    d = start + E[0, typ]
    bp = np.zeros((T, n), np.int32)
    ar = np.arange(n)
    for t in range(1, T):
        cand = d[pi] + pl
        k = cand.argmax(1)
        bp[t] = pi[ar, k]
        d = cand[ar, k] + E[t, typ]
    s = int(d.argmax())
    path = np.zeros(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s = bp[t, s]
    return typ[path], pha[path]


def stats(train_labels):
    """학습 정답(7단계)에서 거시상태 길이·전이·시작 빈도."""
    dur = collections.defaultdict(list)
    trans = collections.Counter()
    st = collections.Counter()
    dur_a = collections.defaultdict(list)
    for y7 in train_labels:
        act = P7_TO_ACT[y7]
        ph = (y7 == 3).cumsum() > 0
        first = np.argmax(act == SPIN) if (act == SPIN).any() else len(act)
        ph = (np.arange(len(act)) >= first).astype(int)
        seq = runs(act * 2 + ph)
        for k, (v, s, e) in enumerate(seq):
            a, p = v // 2, v % 2
            dur[(a, p)].append(e - s)
            dur_a[a].append(e - s)
            if k == 0:
                st[(a, p)] += 1
            else:
                pv = seq[k - 1][0]
                trans[((pv // 2, pv % 2), (a, p))] += 1
    mn = {k: int(np.clip(np.percentile(v, 5), 2, 60)) for k, v in dur.items()}
    mean = {k: float(np.mean(v)) for k, v in dur.items()}
    mna = {a: int(np.clip(np.percentile(v, 5), 2, 60)) for a, v in dur_a.items()}
    meana = {a: float(np.mean(v)) for a, v in dur_a.items()}
    return mn, mean, trans, st, mna, meana


def grammar_v3(mn, mean, trans, st):
    macros = sorted(mn)
    idx = {m: i for i, m in enumerate(macros)}
    succ = collections.defaultdict(list)
    for (a, b), c in trans.items():
        if a in idx and b in idx:
            succ[idx[a]].append((idx[b], c))
    starts = [(idx[m], c) for m, c in st.items()]
    return build(macros, dict(succ), starts, mn, mean)


def free_hmm(mna, meana):
    acts = sorted(mna)
    macros = [(a, 0) for a in acts]
    mn = {(a, 0): mna[a] for a in acts}
    mean = {(a, 0): meana[a] for a in acts}
    succ = {i: [(j, 1) for j in range(len(acts)) if j != i] for i in range(len(acts))}
    return build(macros, succ, [(i, 1) for i in range(len(acts))], mn, mean)


def evaluate(pred7, gt7):
    acc = float((pred7 == gt7).mean())
    f1 = []
    rec = {}
    for c in range(7):
        tp = ((pred7 == c) & (gt7 == c)).sum()
        fp = ((pred7 == c) & (gt7 != c)).sum()
        fn = ((pred7 != c) & (gt7 == c)).sum()
        if tp + fn > 0:
            f1.append(2 * tp / max(1, 2 * tp + fp + fn))
            rec[PH7[c]] = float(tp / (tp + fn))
    cm = np.zeros((7, 7), np.int64)
    np.add.at(cm, (gt7, pred7), 1)
    return dict(acc=acc, macro_f1=float(np.mean(f1)), recall=rec, cm=cm,
                n_seg=len(runs(pred7)), n_seg_gt=len(runs(gt7)))


def decode_one(args):
    lp, logprior, g3, fr, gt7 = args
    E = lp  # [수정] 클래스 균형 가중치로 학습했으므로 사전확률을 다시 빼지 않음 (이중 보정 오류 수정)
    out = {}
    a = lp.argmax(1)
    out["raw"] = to7(a, phase_of(a, 30))
    a = uniform_filter1d(np.exp(lp), 31, axis=0, mode="nearest").argmax(1)
    out["smooth"] = to7(a, phase_of(a, 30))
    a, _ = viterbi(E, fr)
    out["free"] = to7(a, phase_of(a, 30))
    a, p = viterbi(E, g3)
    out["v3"] = to7(a, p)
    return {k: evaluate(v, gt7) for k, v in out.items()}


def run_fold(train_ids, test_ids, data, pool):
    Xs, ys = [], []
    for c in train_ids:
        X, y7 = data[c]
        Xs.append(featurize(X)[::5])
        ys.append(P7_TO_ACT[y7][::5])
    clf = Clf().fit(np.concatenate(Xs), np.concatenate(ys))
    mn, mean, trans, st, mna, meana = stats([data[c][1] for c in train_ids])
    g3 = grammar_v3(mn, mean, trans, st)
    fr = free_hmm(mna, meana)
    jobs = [(clf.logpost(featurize(data[c][0])), clf.logprior, g3, fr, data[c][1]) for c in test_ids]
    return dict(zip(test_ids, pool.map(decode_one, jobs)))


def summarize(res, label):
    meth = ["raw", "smooth", "free", "v3"]
    out = {}
    for m in meth:
        cm = sum(r[m]["cm"] for r in res.values())
        rec = {PH7[c]: round(float(cm[c, c] / max(1, cm[c].sum())), 3) for c in range(7)}
        prec_w = round(float(cm[0, 0] / max(1, cm[:, 0].sum())), 3)
        out[m] = dict(acc_mean=round(float(np.mean([r[m]["acc"] for r in res.values()])), 4),
                      macro_f1_mean=round(float(np.mean([r[m]["macro_f1"] for r in res.values()])), 4),
                      recall_pooled=rec, water_precision=prec_w,
                      water_as_spin=int(cm[0, 5]), spin_as_water=int(cm[5, 0]),
                      seg_ratio=round(float(np.mean([r[m]["n_seg"] / r[m]["n_seg_gt"] for r in res.values()])), 2))
    d = np.array([res[c]["v3"]["macro_f1"] - res[c]["free"]["macro_f1"] for c in res])
    bs = [d[np.random.RandomState(i).randint(0, len(d), len(d))].mean() for i in range(2000)]
    out["v3-free_macroF1"] = [round(float(d.mean()), 4), [round(float(v), 4) for v in np.percentile(bs, [2.5, 97.5])]]
    d = np.array([res[c]["v3"]["macro_f1"] - res[c]["smooth"]["macro_f1"] for c in res])
    bs = [d[np.random.RandomState(i).randint(0, len(d), len(d))].mean() for i in range(2000)]
    out["v3-smooth_macroF1"] = [round(float(d.mean()), 4), [round(float(v), 4) for v in np.percentile(bs, [2.5, 97.5])]]
    print(label, json.dumps(out, ensure_ascii=False), flush=True)
    return out


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(HERE, "feats", "*.npz")))
    data = {}
    for f in files:
        z = np.load(f)
        data[os.path.basename(f)[:-4]] = (z["X"], z["ph"].astype(int))
    ids = sorted(data)
    print("cycles", len(ids), collections.Counter(machine(c) for c in ids), flush=True)
    result = {}
    with Pool(7) as pool:
        resA = {}
        for m in sorted({machine(c) for c in ids}):
            te = [c for c in ids if machine(c) == m]
            tr = [c for c in ids if machine(c) != m]
            r = run_fold(tr, te, data, pool)
            resA.update(r)
            result[f"A_기종빼기_{m}"] = summarize(r, f"A[{m}]")
        result["A_기종빼기_전체"] = summarize(resA, "A[전체]")
        rng = np.random.RandomState(0)
        perm = list(rng.permutation(ids))
        resB = {}
        for k in range(5):
            te = perm[k::5]
            tr = [c for c in ids if c not in te]
            resB.update(run_fold(tr, te, data, pool))
            print("B fold", k, flush=True)
        result["B_회차5겹"] = summarize(resB, "B")
    json.dump(result, open(os.path.join(HERE, "larco_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALLDONE")
