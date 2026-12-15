"""
[프로토콜 22 — 결과 보기 전 고정] 기기별 평소 소리 비교, 문턱 규칙 수정판 (프로토콜 21 사후 분석을 보고 만든 안 → 새 시드로만 판정)
- 바뀐 점(21 대비):
  1) 점수 맞추기: 평가 창 점수 = 등록 5회 중 하나씩 뺀 4회 은행 5벌 각각의 k=5 평균 거리의 평균.
     등록 창 점수(LOO, 자기 회차 뺀 4회 은행)와 같은 크기 은행에서 재므로 분포가 맞음.
  2) 문턱: 등록 회차 LOO 점수 중 대표가 rattle_buzz인 창의 99% 분위수(그런 창이 20개 미만이면 모든 창). 고장음 없이 정상만으로 정함.
- 그 밖(베어링 제외, 거름 H2, 특징, 표준화=등록 5회 평균·표준편차, 덜덜 대표 창에만 적용)은 20·21과 같음.
- 새 시드: 등록 회차 선택 RandomState(100)(안정성 확인 101~104), 실제 덜덜 삽입 시드 13000 + 회차번호.
  삽입 방식은 21과 같음(한 창 W, 지속 50초 P, -6/0/+6dB, 센서 탈수 80% 이상 창).
- 판단(새 기종 = KUBO-1·KUNFT, 등록 시드 100, 평가 회차 부트스트랩):
  F3(경보 난 정상 회차) 차이(self − base) CI 상한 < 0 그리고 P 0dB 재현율 차이 CI 하한 > -0.05 이면 '기기별 비교 채택 제안'.
  q=0.95·0.995, 등록 시드 101~104는 민감도로만 보고.
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gate2 as G2  # noqa: E402
import rep_eval as R  # noqa: E402
import rep_veto as V  # noqa: E402
import rep_real as RR  # noqa: E402

G2.H_ALLOWED = V.H2
RR.OUT = os.path.join(HERE, "rep22")
RT = "rattle_buzz"


class Dev:
    def __init__(self, en, C, q):
        from sklearn.neighbors import NearestNeighbors
        Z = {c: C[c]["z"].astype(np.float64) for c in en}
        allz = np.concatenate(list(Z.values()))
        self.mu, self.sd = allz.mean(0), allz.std(0) + 1e-6
        N = {c: (Z[c] - self.mu) / self.sd for c in en}
        self.nn = [NearestNeighbors(n_neighbors=5).fit(np.concatenate([N[o] for o in en if o != c])) for c in en]
        loo, loo_rt = [], []
        for c, nn in zip(en, self.nn):
            s = nn.kneighbors(N[c])[0].mean(1)
            loo.append(s)
            loo_rt.append(s[C[c]["labels"] == RT])
        lr = np.concatenate(loo_rt)
        self.base = lr if len(lr) >= 20 else np.concatenate(loo)
        self.thr = float(np.quantile(self.base, q))

    def score(self, z):
        x = (np.asarray(z, np.float64) - self.mu) / self.sd
        return np.mean([nn.kneighbors(x)[0].mean(1) for nn in self.nn], 0)


def setup(normal, C, seed, q):
    rng = np.random.RandomState(seed)
    out = {}
    for dev in ("KUBO-1", "KUNFT", "becken"):
        cs = sorted(c for c in normal if V.machine(c) == dev)
        en = list(rng.choice(cs, 5, replace=False))
        out[dev] = (set(en), Dev(en, C, q))
    return out


def evaluate(normal, C, ctx, E, P22):
    per, P = {}, {}
    for c in normal:
        en, dv = E[V.machine(c)]
        if c in en:
            continue
        lab = ["normal" if l == "bearing_wear" else l for l in C[c]["labels"]]
        new = list(lab)
        ix = [k for k, l in enumerate(lab) if l == RT]
        if ix:
            s = dv.score(C[c]["z"][ix])
            for j, k in enumerate(ix):
                if s[j] <= dv.thr:
                    new[k] = "normal"
        per[("base", c)] = R.fa_metrics(R.votes_rep(lab, "H", ctx[c]))
        per[("self", c)] = R.fa_metrics(R.votes_rep(new, "H", ctx[c]))
        d = P22.get(c)
        if d is None:
            continue
        for x in d["P"]:
            k0 = x["k0"]
            sc = dv.score(x["z"])
            ins = ["normal" if l == "bearing_wear" else l for l in x["labels"]]
            ins_self = ["normal" if (l == RT and s <= dv.thr) else l for l, s in zip(ins, sc)]
            r = []
            for labs, base_lab in ((ins, lab), (ins_self, new)):
                L = list(base_lab)
                L[k0:k0 + 5] = labs
                v = R.votes_rep(L, "H", ctx[c])
                r.append(any(RT in R.passes(v, dd) for dd in range(max(4, k0), min(len(L), k0 + 9))))
            P.setdefault((x["level"], c), []).append(tuple(r))
        for x in d["W"]:
            b = x["label"] == RT and G2.keep(RT, x["k"] * 10, x["k"] * 10 + 10, "H", *ctx[c])
            s = dv.score([x["z"]])[0]
            P.setdefault(("W", x["level"], c), []).append((b, b and s > dv.thr))
    return per, P


def summarize(per, P, devs):
    cs = sorted({c for (_, c) in per if V.machine(c) in devs})
    out = {}
    for vn in ("base", "self"):
        a = np.array([per[(vn, c)] for c in cs], float)
        out[vn] = dict(최종오경보=round(a[:, 1].mean(), 4), 경보난_정상회차=round(a[:, 2].mean(), 4))
    out["F3차"] = V.boot([per[("self", c)][2] for c in cs], [per[("base", c)][2] for c in cs])
    for lv in (-6, 0, 6):
        for nm, key in (("P지속50초", lambda c: (lv, c)), ("W한창", lambda c: ("W", lv, c))):
            rows = [r for c in cs for r in P.get(key(c), [])]
            out[f"{nm}{lv:+d}dB"] = dict(n=len(rows), base=round(float(np.mean([r[0] for r in rows])), 3),
                                        self=round(float(np.mean([r[1] for r in rows])), 3))
    rc = [c for c in cs if (0, c) in P]
    d = np.array([[sum(r[1] for r in P[(0, c)]) - sum(r[0] for r in P[(0, c)]), len(P[(0, c)])] for c in rc], float)
    bs = []
    for i in range(2000):
        ix = np.random.RandomState(i).randint(0, len(d), len(d))
        bs.append(d[ix, 0].sum() / d[ix, 1].sum())
    out["P0dB재현율차"] = [round(float(d[:, 0].sum() / d[:, 1].sum()), 4), [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]
    out["평가회차"] = len(cs)
    return out


if __name__ == "__main__":
    os.makedirs(RR.OUT, exist_ok=True)
    normal = sorted(f[:-4] for f in os.listdir(os.path.join(V.OUTD, "cyc")) if f.endswith(".npz"))
    C = {c: np.load(os.path.join(V.OUTD, "cyc", c + ".npz")) for c in normal}
    paths = {os.path.basename(a)[:-5]: a for a in glob.glob(os.path.join(G2.B, "audio", "washing_machine", "*", "*", "*.flac"))}
    ctx = {}
    for c in normal:
        z = np.load(os.path.join(HERE, "pred13", f"A_{c}.npz"))
        ce = z["CE-lag10"].astype(int)
        ctx[c] = (z["gt"].astype(int), ce, G2.period(ce))
    E = setup(normal, C, 100, 0.99)
    test = [c for c in normal if c not in E[V.machine(c)][0]]
    jobs = [(c, paths[c], ctx[c][0], 13000 + normal.index(c)) for c in test]
    with Pool(7) as p:
        for k, _ in enumerate(p.imap_unordered(RR.job, jobs), 1):
            if k % 20 == 0:
                print("회차", k, len(jobs), flush=True)
    P22 = {c: json.load(open(os.path.join(RR.OUT, c + ".json"))) for c in test}
    NEW = ("KUBO-1", "KUNFT")
    res = {"문턱": {d: round(E[d][1].thr, 3) for d in E}}
    per, P = evaluate(normal, C, ctx, E, P22)
    res["주판정|새기종"] = summarize(per, P, NEW)
    res["주판정|becken"] = summarize(per, P, ("becken",))
    res["판단_기기별비교_채택제안"] = bool(res["주판정|새기종"]["F3차"][1][1] < 0 and res["주판정|새기종"]["P0dB재현율차"][1][0] > -0.05)
    for q in (0.95, 0.995):
        Eq = setup(normal, C, 100, q)
        per, P = evaluate(normal, C, ctx, Eq, P22)
        s = summarize(per, P, NEW)
        res[f"민감도 q{q}|새기종"] = dict(경보회차=[s["base"]["경보난_정상회차"], s["self"]["경보난_정상회차"]], P0dB=s["P지속50초+0dB"])
    for sd in range(101, 105):
        Es = setup(normal, C, sd, 0.99)
        per, _ = evaluate(normal, C, ctx, Es, {})
        cs = sorted({c for (_, c) in per if V.machine(c) in NEW})
        res[f"등록시드{sd}|새기종 경보회차"] = [round(float(np.mean([per[("base", c)][2] for c in cs])), 3),
                                        round(float(np.mean([per[("self", c)][2] for c in cs])), 3)]
    json.dump(res, open(os.path.join(HERE, "rep22_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("ALLDONE")
