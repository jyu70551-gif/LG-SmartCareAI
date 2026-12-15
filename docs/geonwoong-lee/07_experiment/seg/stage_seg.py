"""
[프로토콜 3 — 결과 보기 전 고정] 코스 안 단계 구분
- 소리 동작 4종: 급수, 세탁(교반: 세탁·헹굼 공통), 불림(정지/불림), 탈수
- 코스 위치: 사이클 번호 c. c=0의 교반=세탁, c>=1의 교반=헹굼 → 5종(급수,세탁,헹굼,불림,탈수)
- 분류기: 1초 특징(+-5초/+-30초 맥락) 로지스틱 회귀, 클래스 균형 가중치
- 디코더: raw(argmax) / smooth(31초 이동평균) / free(순서 없는 HMM, 최소길이 동일)
          / ours(코스 문법: 급수→(교반·불림)*→탈수 를 1~5회, 사이클 수 모름)
          / fixed(71분 코스 순서 20개를 미리 앎, 상한선)
- 최소/평균 길이와 사전확률은 학습 녹음 라벨에서만 계산. 시험 녹음으로 튜닝하지 않음.
- 평가1: 사람 정답(xbiaoji) 녹음 1개, 학습에서 제외
- 평가2: 시험 녹음의 사이클을 잘라 붙인 변형 코스(원본/헹굼1회/헹굼3회/짧은 세탁), 녹음 하나씩 빼기(11겹)
- 지표: 5종 정확도, 4종 정확도, 탈수 사이클 수 일치, 경계 오차. 사이클 규칙(60초 이상 탈수) 동일 적용.
"""
import csv, json, os, sys
import numpy as np
import scipy.io as sio
import torch
from scipy.ndimage import uniform_filter1d

B = os.path.join(os.environ["USERPROFILE"], "Desktop", "3rd Project", "LG_audio_data")
FE = os.path.join(os.path.dirname(__file__), "feats")
TYPES = ["급수", "세탁", "불림", "탈수"]
G, W, P, S = 0, 1, 2, 3
GT_FILE = "ordinary clothes.mp3"
K = 5
rows = list(csv.DictReader(open(os.path.join(B, "10초_라벨링_결과", "labels_10s.csv"), encoding="utf-8-sig")))
A = sorted({r["file"] for r in rows if r["group"].startswith("A_")})
base = {f: np.load(os.path.join(FE, f + ".npy")) for f in A}


def sec_labels(fn, T):
    y = -np.ones(T, int)
    for r in rows:
        if r["file"] == fn and r["state"] in TYPES:
            s = int(float(r["start_s"]))
            y[s:s + 10] = TYPES.index(r["state"])
    return y


def gt_labels(T):
    g = sio.loadmat(os.path.join(B, "세탁기 오디오 데이터셋_r9984s6rxd-1", "r9984s6rxd-1", "code", "state-sequence", "xbiaoji.mat"))["xbiaoji"][0].astype(int)
    mp = {1: P, 2: G, 3: W, 4: S}
    y = -np.ones(T, int)
    for t in range(T):
        k = int(round((t + 0.5 - 1.0) / 0.5))
        if 0 <= k < len(g) and g[k] in mp:
            y[t] = mp[g[k]]
    return y


def featurize(X):
    X = (X - np.median(X, 0)) / (X.std(0) + 1e-6)
    red = np.hstack([X[:, 0:64:2], X[:, 64:128:4], X[:, 128:129]])
    m5 = uniform_filter1d(red, 11, axis=0, mode="nearest")
    s5 = np.sqrt(np.maximum(uniform_filter1d(red ** 2, 11, axis=0, mode="nearest") - m5 ** 2, 0))
    m30 = uniform_filter1d(red, 61, axis=0, mode="nearest")
    return np.hstack([X, m5, s5, m30]).astype(np.float32)


def runs(y):
    out = []
    i = 0
    while i < len(y):
        j = i
        while j < len(y) and y[j] == y[i]:
            j += 1
        out.append((int(y[i]), i, j))
        i = j
    return out


def cycles_by_rule(y):
    """60초 이상 탈수 구간이 끝날 때마다 사이클 번호 +1 (라벨 만들 때와 같은 규칙)."""
    c = np.zeros(len(y), int)
    cur = 0
    for t, s, e in runs(y):
        c[s:e] = cur
        if t == S and e - s >= 60:
            cur += 1
    return c


def five(y, c):
    """0 급수, 1 세탁, 2 헹굼, 3 불림, 4 탈수, -1 없음"""
    z = np.full(len(y), -1)
    z[y == G] = 0
    z[(y == W) & (c == 0)] = 1
    z[(y == W) & (c >= 1)] = 2
    z[y == P] = 3
    z[y == S] = 4
    return z


class Clf:
    def fit(self, X, y):
        m = y >= 0
        X, y = X[m], y[m]
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        A_ = torch.tensor((X - self.mu) / self.sd)
        cnt = np.bincount(y, minlength=4).astype(np.float32)
        self.logprior = np.log(cnt / cnt.sum())
        w = torch.tensor(cnt.sum() / (4 * np.maximum(cnt, 1)))
        torch.manual_seed(0)
        self.lin = torch.nn.Linear(A_.shape[1], 4)
        opt = torch.optim.LBFGS(self.lin.parameters(), max_iter=300)
        yt = torch.tensor(y)

        def cl():
            opt.zero_grad()
            l = torch.nn.functional.cross_entropy(self.lin(A_), yt, weight=w) + 1e-3 * (self.lin.weight ** 2).sum()
            l.backward()
            return l
        opt.step(cl)
        return self

    def logpost(self, X):
        with torch.no_grad():
            return torch.log_softmax(self.lin(torch.tensor((X - self.mu) / self.sd)), 1).numpy()


def durations(ys):
    d = {t: [] for t in range(4)}
    for y in ys:
        for t, s, e in runs(y):
            if t >= 0:
                d[t].append(e - s)
    mn = {t: int(np.clip(np.percentile(v, 5), 5, 60)) for t, v in d.items()}
    mean = {t: float(np.mean(v)) for t, v in d.items()}
    return mn, mean


def build(macros, succ, starts, mn, mean):
    """macro 상태를 최소길이 체인으로 펼친 HMM. macros: [(type, cycle)]"""
    sid = []
    preds = []
    first = {}
    last = {}
    n = 0
    for i, (t, c) in enumerate(macros):
        m = mn[t]
        first[i] = n
        last[i] = n + m - 1
        n += m
    typ = np.zeros(n, int)
    cyc = np.zeros(n, int)
    preds = [[] for _ in range(n)]
    for i, (t, c) in enumerate(macros):
        f, l = first[i], last[i]
        typ[f:l + 1] = t
        cyc[f:l + 1] = c
        for s in range(f + 1, l + 1):
            preds[s].append((s - 1, 0.0))
        stay = 1 - 1 / max(1.5, mean[t] - mn[t] + 1)
        if succ[i]:
            preds[l].append((l, np.log(stay)))
            ex = np.log((1 - stay) / len(succ[i]))
            for j in succ[i]:
                preds[first[j]].append((l, ex))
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
    for i in starts:
        start[first[i]] = -np.log(len(starts))
    return typ, cyc, pi, pl, start


def viterbi(E, hmm):
    typ, cyc, pi, pl, start = hmm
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
    return typ[path], cyc[path]


def grammar(mn, mean):
    macros, succ = [], []
    for c in range(K):
        macros += [(G, c), (W, c), (P, c), (S, c)]
    for c in range(K):
        g, w, p, s = 4 * c, 4 * c + 1, 4 * c + 2, 4 * c + 3
        succ += [[w, p], [p, s], [w, s], [4 * (c + 1)] if c < K - 1 else []]
    return build(macros, succ, [0, 1, 2, 3], mn, mean)


def grammar2(mn, mean):
    """[사후 수정 v2 — B 녹음을 보고 고침] 사이클은 반드시 급수/교반을 거쳐야 탈수로 감.
    불림·정지는 교반 뒤에만. 녹음 시작 전 대기(불림 타입) 상태 1개 추가."""
    macros, succ = [(P, 0)], [[1, 2]]
    for c in range(K):
        macros += [(G, c), (W, c), (P, c), (S, c)]
    for c in range(K):
        g, w, p, s = 1 + 4 * c, 2 + 4 * c, 3 + 4 * c, 4 + 4 * c
        succ += [[w], [p, s], [w, s], [1 + 4 * (c + 1)] if c < K - 1 else []]
    return build(macros, succ, [0, 1, 2], mn, mean)


def free(mn, mean):
    macros = [(t, 0) for t in range(4)]
    succ = [[u for u in range(4) if u != t] for t in range(4)]
    return build(macros, succ, [0, 1, 2, 3], mn, mean)


SEQ = [2, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 4, 2, 3, 1, 4, 2, 3, 1, 4]


def fixed(mn, mean):
    mp = {1: P, 2: G, 3: W, 4: S}
    macros = [(mp[b], 0) for b in SEQ]
    succ = [[i + 1] if i < len(SEQ) - 1 else [] for i in range(len(SEQ))]
    return build(macros, succ, [0], mn, mean)


def decode_all(clf, X, mn, mean):
    lp = clf.logpost(X)
    E = lp - clf.logprior
    out = {}
    y = lp.argmax(1)
    out["raw"] = (y, cycles_by_rule(y))
    sm = uniform_filter1d(np.exp(lp), 31, axis=0, mode="nearest").argmax(1)
    out["smooth"] = (sm, cycles_by_rule(sm))
    y, _ = viterbi(E, free(mn, mean))
    out["free"] = (y, cycles_by_rule(y))
    out["ours"] = viterbi(E, grammar(mn, mean))
    out["ours2"] = viterbi(E, grammar2(mn, mean))
    y, _ = viterbi(E, fixed(mn, mean))
    out["fixed"] = (y, cycles_by_rule(y))
    return out


def ffill(y):
    y = y.copy()
    for i in range(1, len(y)):
        if y[i] < 0:
            y[i] = y[i - 1]
    return y


def metrics(pred, gt):
    py, pc = pred
    gy = gt
    gc = cycles_by_rule(ffill(gy))
    m = gy >= 0
    p5, g5 = five(py, pc), five(gy, gc)
    gb = [s for _, s, _ in runs(ffill(gy))[1:]]
    pb = np.array([s for _, s, _ in runs(py)[1:]] or [10 ** 9])
    err = [float(np.abs(pb - b).min()) for b in gb]
    spins = lambda y: sum(1 for t, s, e in runs(y) if t == S and e - s >= 60)
    return dict(acc5=float((p5[m] == g5[m]).mean()), acc4=float((py[m] == gy[m]).mean()),
                n_seg=len(runs(py)), n_seg_gt=len(runs(ffill(gy))),
                spins=spins(py), spins_gt=spins(ffill(gy)),
                bnd_mae=float(np.mean(err)), bnd_within10=float(np.mean(np.array(err) <= 10)))


def splice_variants(X, y):
    sp = [(s, e) for t, s, e in runs(y) if t == S and e - s >= 60]
    if len(sp) < 3:
        return {}
    e1, e2 = sp[0][1], sp[1][1]
    c0, c1, c2 = (0, e1), (e1, e2), (e2, len(y))
    cut = lambda parts: (np.concatenate([X[a:b] for a, b in parts]), np.concatenate([y[a:b] for a, b in parts]))
    a0 = next(e for t, s, e in runs(y) if t == G)
    s0 = sp[0][0]
    L = s0 - a0
    return {"원본(헹굼2)": cut([c0, c1, c2]), "헹굼1회": cut([c0, c2]), "헹굼3회": cut([c0, c1, c1, c2]),
            "짧은세탁": cut([(0, a0 + int(.4 * L)), (s0 - int(.2 * L), e1), c1, c2])}


if __name__ == "__main__":
    res = {}
    # 평가1: 사람 정답
    tr = [f for f in A if f != GT_FILE]
    ys = [sec_labels(f, len(base[f])) for f in tr]
    mn, mean = durations(ys)
    clf = Clf().fit(np.concatenate([featurize(base[f]) for f in tr]), np.concatenate(ys))
    Xg = featurize(base[GT_FILE])
    gt = gt_labels(len(Xg))
    dec = decode_all(clf, Xg, mn, mean)
    res["평가1_사람정답"] = {k: metrics(v, gt) for k, v in dec.items()}
    np.save(os.path.join(os.path.dirname(__file__), "gt_decodes.npy"), {k: (v[0], v[1]) for k, v in dec.items()}, allow_pickle=True)
    print("min/mean dur", mn, {k: round(v) for k, v in mean.items()}, flush=True)
    print(json.dumps(res["평가1_사람정답"], ensure_ascii=False, indent=0), flush=True)
    # 평가2: 변형 코스, 녹음 하나씩 빼기
    agg = {}
    for f in tr:
        others = [o for o in A if o != f]
        ys2 = [sec_labels(o, len(base[o])) for o in others]
        mn2, mean2 = durations(ys2)
        clf2 = Clf().fit(np.concatenate([featurize(base[o]) for o in others]), np.concatenate(ys2))
        y = sec_labels(f, len(base[f]))
        for vn, (Xv, yv) in splice_variants(base[f], y).items():
            d = decode_all(clf2, featurize(Xv), mn2, mean2)
            for k, v in d.items():
                agg.setdefault(vn, {}).setdefault(k, []).append(metrics(v, yv))
        print("fold", f, flush=True)
    summ = {}
    for vn, dd in agg.items():
        summ[vn] = {}
        for k, lst in dd.items():
            summ[vn][k] = {m: round(float(np.mean([x[m] for x in lst])), 3) for m in ["acc5", "acc4", "bnd_mae", "bnd_within10"]}
            summ[vn][k]["spin_count_ok"] = round(float(np.mean([x["spins"] == x["spins_gt"] for x in lst])), 3)
    # ours - free, ours - smooth: 녹음 단위 짝지은 부트스트랩 (전체 변형 합쳐서)
    def paired(a, b):
        da = np.array([x["acc5"] for vn in agg for x in agg[vn][a]])
        db = np.array([x["acc5"] for vn in agg for x in agg[vn][b]])
        d = da - db
        bs = [d[np.random.RandomState(i).randint(0, len(d), len(d))].mean() for i in range(2000)]
        return round(float(d.mean()), 3), [round(float(v), 3) for v in np.percentile(bs, [2.5, 97.5])]
    res["평가2_변형코스"] = summ
    res["평가2_acc5차이_ours-free"] = paired("ours", "free")
    res["평가2_acc5차이_ours-smooth"] = paired("ours", "smooth")
    res["평가2_acc5차이_ours-fixed"] = paired("ours", "fixed")
    res["평가2_acc5차이_ours2-ours"] = paired("ours2", "ours")
    res["평가2_acc5차이_ours2-free"] = paired("ours2", "free")
    json.dump(res, open(os.path.join(os.path.dirname(__file__), "result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "평가1_사람정답"}, ensure_ascii=False, indent=1))
    print("ALLDONE")
