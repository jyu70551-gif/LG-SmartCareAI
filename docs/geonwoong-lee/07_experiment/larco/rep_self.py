"""
[프로토콜 20 — 결과 보기 전 고정] 기기별 '평소 소리' 비교로 덜덜 진동 오경보 줄이기
- 전제(사용자 결정 2026-12-10): 베어링 제외(bearing_wear 대표 → normal), 거름 H2.
- LARCO 기종 하나 = 실물 기기 하나(KUBO-1 / KUNFT KWM5316 / becken BWM5381IX). 기기마다 정상 회차 N=5개를 '첫 세탁'으로 등록.
  등록 회차는 기기별 무작위(시드 0, 안정성 확인용 시드 1~4 추가). 나머지 회차로 평가.
- 등록 은행: 등록 회차의 모든 10초 창 특징(대표 출력부 은닉96 + 로그확률7, 프로토콜 18 rep18/cyc 재사용), 등록 회차 평균·표준편차로 표준화.
- 새로움 점수: 가장 가까운 5개 창까지의 평균 유클리드 거리.
- 문턱: 등록 회차 하나씩 빼고(나머지 4개로 은행) 잰 점수 중, 대표가 이상 6종인 창 점수의 99% 분위수(그런 창이 20개 미만이면 모든 창).
- 적용: 대표가 rattle_buzz인 창만, 점수 <= 문턱이면 normal로 바꿈(= 이 기기에서 이미 들어본 소리). 다른 종류는 그대로.
- 재현율: 프로토콜 18·19의 합성 덜덜 진동 삽입(시드 6000·9000 계열, 특징 저장됨) 중 평가 회차에 넣은 것.
- 판단(새 기종 = KUBO-1·KUNFT, 시드 0, 평가 회차 부트스트랩):
  F3(경보 난 정상 회차) 차이 CI 상한 < 0 그리고 덜덜 진동 재현율 차이 CI 하한 > -0.05 이면 '기기별 비교 채택 제안'.
  N=3·10, 분위수 95%는 민감도로만 보고.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gate2 as G2  # noqa: E402
import rep_eval as R  # noqa: E402
import rep_veto as V  # noqa: E402

G2.H_ALLOWED = V.H2
RT = "rattle_buzz"


def knn_score(bank, q, k=5):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k).fit(bank)
    return nn.kneighbors(q)[0].mean(1)


def run(normal, C, ctx, pos, n_enroll, q, seed):
    rng = np.random.RandomState(seed)
    per, r1 = {}, {}
    for dev in ("KUBO-1", "KUNFT", "becken"):
        cs = sorted(c for c in normal if V.machine(c) == dev)
        en = list(rng.choice(cs, n_enroll, replace=False))
        te = [c for c in cs if c not in en]
        Z = {c: C[c]["z"].astype(np.float64) for c in en}
        allz = np.concatenate(list(Z.values()))
        mu, sd = allz.mean(0), allz.std(0) + 1e-6
        bank = (allz - mu) / sd
        loo, loo_abn = [], []
        for c in en:
            b = np.concatenate([(Z[o] - mu) / sd for o in en if o != c])
            s = knn_score(b, (Z[c] - mu) / sd)
            loo.append(s)
            loo_abn.append(s[np.isin(C[c]["labels"], list(R.ABN))])
        la = np.concatenate(loo_abn)
        thr = float(np.quantile(la if len(la) >= 20 else np.concatenate(loo), q))
        for c in te:
            lab = ["normal" if l == "bearing_wear" else l for l in C[c]["labels"]]
            new = list(lab)
            ix = [k for k, l in enumerate(lab) if l == RT]
            if ix:
                s = knn_score(bank, (C[c]["z"][ix].astype(np.float64) - mu) / sd)
                for j, k in enumerate(ix):
                    if s[j] <= thr:
                        new[k] = "normal"
            per[("base", c)] = R.fa_metrics(R.votes_rep(lab, "H", ctx[c]))
            per[("self", c)] = R.fa_metrics(R.votes_rep(new, "H", ctx[c]))
        tes = set(te)
        qs = [x for x in pos if x["cid"] in tes and x["type"] == RT]
        if qs:
            s = knn_score(bank, (np.array([x["z"] for x in qs], np.float64) - mu) / sd)
            for x, sc in zip(qs, s):
                b = x["label"] == RT and G2.keep(RT, x["start"], x["start"] + 10, "H", *ctx[x["cid"]])
                r1.setdefault(x["cid"], []).append((b, b and sc > thr))
    return per, r1


def summarize(per, r1, devs):
    cs = sorted({c for (_, c) in per if V.machine(c) in devs})
    out = {}
    for vn in ("base", "self"):
        a = np.array([per[(vn, c)] for c in cs], float)
        out[vn] = dict(최종오경보=round(a[:, 1].mean(), 4), 경보난_정상회차=round(a[:, 2].mean(), 4))
    out["F3차"] = V.boot([per[("self", c)][2] for c in cs], [per[("base", c)][2] for c in cs])
    rc = [c for c in cs if c in r1]
    d = np.array([[sum(x[1] for x in r1[c]) - sum(x[0] for x in r1[c]), len(r1[c])] for c in rc], float)
    bs = []
    for i in range(2000):
        ix = np.random.RandomState(i).randint(0, len(d), len(d))
        bs.append(d[ix, 0].sum() / d[ix, 1].sum())
    out["덜덜재현율"] = dict(base=round(float(np.mean([x[0] for c in rc for x in r1[c]])), 3),
                        self=round(float(np.mean([x[1] for c in rc for x in r1[c]])), 3), n=int(d[:, 1].sum()))
    out["덜덜재현율차"] = [round(float(d[:, 0].sum() / d[:, 1].sum()), 4), [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]
    out["평가회차"] = len(cs)
    return out


if __name__ == "__main__":
    normal = sorted(f[:-4] for f in os.listdir(os.path.join(V.OUTD, "cyc")) if f.endswith(".npz"))
    assert not set(normal) & R.TRAIN_CYCLES and len(normal) == 156
    C = {c: np.load(os.path.join(V.OUTD, "cyc", c + ".npz")) for c in normal}
    ctx = {}
    for c in normal:
        z = np.load(os.path.join(HERE, "pred13", f"A_{c}.npz"))
        ce = z["CE-lag10"].astype(int)
        ctx[c] = (z["gt"].astype(int), ce, G2.period(ce))
    pos = json.load(open(os.path.join(V.OUTD, "r1.json"))) + json.load(open(os.path.join(V.OUTD, "r1_seed9000.json")))
    NEW, BK = ("KUBO-1", "KUNFT"), ("becken",)
    res = {}
    per, r1 = run(normal, C, ctx, pos, 5, 0.99, 0)
    res["주판정(N5,q99,시드0)|새기종"] = summarize(per, r1, NEW)
    res["주판정(N5,q99,시드0)|becken"] = summarize(per, r1, BK)
    res["판단_기기별비교_채택제안"] = bool(res["주판정(N5,q99,시드0)|새기종"]["F3차"][1][1] < 0
                                  and res["주판정(N5,q99,시드0)|새기종"]["덜덜재현율차"][1][0] > -0.05)
    for n, qq in ((5, 0.99), (3, 0.99), (10, 0.99), (5, 0.95)):
        rows = []
        for sd in range(5):
            per, r1 = run(normal, C, ctx, pos, n, qq, sd)
            s = summarize(per, r1, NEW)
            rows.append([s["base"]["경보난_정상회차"], s["self"]["경보난_정상회차"], s["덜덜재현율"]["base"], s["덜덜재현율"]["self"]])
        a = np.array(rows)
        res[f"민감도 N{n} q{int(qq*100)} 시드0-4|새기종"] = dict(
            경보회차_base=round(a[:, 0].mean(), 3), 경보회차_self=[round(a[:, 1].mean(), 3), round(a[:, 1].min(), 3), round(a[:, 1].max(), 3)],
            덜덜재현율_base=round(a[:, 2].mean(), 3), 덜덜재현율_self=[round(a[:, 3].mean(), 3), round(a[:, 3].min(), 3), round(a[:, 3].max(), 3)])
    json.dump(res, open(os.path.join(HERE, "rep20_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("ALLDONE")
