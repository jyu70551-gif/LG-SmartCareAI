"""
[프로토콜 19 — 결과 보기 전 고정] 베어링 전용 보정층 (프로토콜 18 결과를 보고 만든 사후안 → 새 시드 삽입으로만 판정)
- 프로토콜 18과 같되 보정 대상은 대표가 bearing_wear인 창만. rattle_buzz 등 다른 종류는 손대지 않음.
- 보정층: 양성 = 용민 님 학습 분할 bearing 60개, 음성 = 학습 기종 LARCO 정상 창 중 대표가 bearing_wear인 창.
  같은 특징(은닉96+로그확률7), 같은 로지스틱 회귀, 문턱 = 검증 분할 bearing 22개의 95%를 살리는 값.
- 기종 하나 빼기(KUBO-1 / KUNFT / becken). 정상 창 특징은 프로토콜 18(rep18/cyc) 재사용.
- R1: 프로토콜 15 합성기, 시드 = 1000 + 회차번호 + 9000 (14·15·17·18에 쓰지 않은 새 시드). rattle·bearing 삽입만 사용.
- 판단(새 기종 = KUBO-1·KUNFT 빼기 합침, 거름 H2, 회차 부트스트랩):
  F3(경보 난 정상 회차) 차이 CI 상한 < 0 그리고 R1 rattle+bearing 재현율 차이 CI 하한 > -0.05
  그리고 용민 평가 분할 bearing 30개 재현율(3개 보정층 평균) >= 0.90 이면 '베어링 보정층 채택 제안'.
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

SEED_OFF = 9000

if __name__ == "__main__":
    from collections import Counter
    from seg_larco_tcn import macro_labels
    fe = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(HERE, "feats", "*.npz"))}
    normal_all = sorted(c for c in fe if "flt" not in c)
    normal = [c for c in normal_all if c not in R.TRAIN_CYCLES]
    paths = {os.path.basename(a)[:-5]: a for a in glob.glob(os.path.join(G2.B, "audio", "washing_machine", "*", "*", "*.flac"))}
    pos_file = os.path.join(V.OUTD, "r1_seed9000.json")
    if not os.path.exists(pos_file):
        jobs = []
        for i, c in enumerate(normal_all):
            if c in R.TRAIN_CYCLES:
                continue
            ph = np.load(fe[c])["ph"].astype(int)
            jobs.append((c, paths[c], macro_labels(ph), ph, 1000 + i + SEED_OFF))
        pos = []
        with Pool(7) as p:
            for k, r in enumerate(p.imap_unordered(V.pos_job, jobs), 1):
                pos.extend(r)
                if k % 20 == 0:
                    print("삽입", k, flush=True)
        json.dump(pos, open(pos_file, "w"))
    pos = json.load(open(pos_file))
    Y = V.yong_pos()
    # 용민 분할 양성은 rattle(c=2) 다음 bearing(c=5) 순서로 쌓여 있음 → 원래 정답 종류를 다시 구함
    def kinds(s):
        f = "test" if s == "test" else "train_validation"
        t = np.load(os.path.join(V.ZX, f"larco_eval_model_finetune_dataset_{f}.npz"), allow_pickle=False)[s + "_y"].astype(bool)
        out = []
        for c, nm in ((2, "rattle_buzz"), (5, "bearing_wear")):
            out += [nm] * int((t[:, :, c].any(1) & ~t[:, :, 3].any(1) & ~t[:, :, 4].any(1)).sum())
        return np.array(out)
    K = {s: kinds(s) for s in ("train", "validation", "test")}
    for s in K:
        assert len(K[s]) == len(Y[s + "_z"])
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    C = {c: np.load(os.path.join(V.OUTD, "cyc", c + ".npz")) for c in normal}
    ctx = {}
    for c in normal:
        z = np.load(os.path.join(HERE, "pred13", f"A_{c}.npz"))
        ce = z["CE-lag10"].astype(int)
        ctx[c] = (z["gt"].astype(int), ce, G2.period(ce))
    G2.H_ALLOWED = V.H2
    res = {"새시드_삽입수": dict(Counter(q["type"] for q in pos))}
    per, r1, yrec, why = {}, {}, [], {}
    B = "bearing_wear"
    for held in ("KUBO-1", "KUNFT", "becken"):
        trc = [c for c in normal if V.machine(c) != held]
        neg = np.concatenate([C[c]["z"][C[c]["labels"] == B] for c in trc])
        Xp = Y["train_z"][K["train"] == B]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)).fit(
            np.concatenate([Xp, neg]), np.r_[np.ones(len(Xp)), np.zeros(len(neg))])
        thr = float(np.quantile(clf.predict_proba(Y["validation_z"][K["validation"] == B])[:, 1], 0.05))
        yrec.append(float((clf.predict_proba(Y["test_z"][K["test"] == B])[:, 1] >= thr).mean()))
        res[f"{held}_빼기"] = dict(음성수=int(len(neg)), 문턱=round(thr, 4), 용민평가_bearing_재현율=round(yrec[-1], 3))
        for c in normal:
            if V.machine(c) != held:
                continue
            lab = list(C[c]["labels"])
            new = list(lab)
            mk = np.flatnonzero(C[c]["labels"] == B)
            if len(mk):
                pr = clf.predict_proba(C[c]["z"][mk])[:, 1]
                for j, k in enumerate(mk):
                    if pr[j] < thr:
                        new[k] = "normal"
            for gv, g2 in (("none", "none"), ("H2", "H")):
                per[("base", gv, c)] = R.fa_metrics(R.votes_rep(lab, g2, ctx[c]))
                per[("veto", gv, c)] = R.fa_metrics(R.votes_rep(new, g2, ctx[c]))
                v = R.votes_rep(new, g2, ctx[c])
                ps = set().union(*[R.passes(v, d) for d in range(4, len(v))]) if len(v) > 4 else set()
                for t in ps:
                    why.setdefault((V.machine(c) in ("KUBO-1", "KUNFT"), gv), Counter())[t] += 1
        for q in pos:
            if V.machine(q["cid"]) != held:
                continue
            b = q["label"] == q["type"]
            v = b and (q["type"] != B or clf.predict_proba(np.array([q["z"]]))[0, 1] >= thr)
            for gv, g2 in (("none", "none"), ("H2", "H")):
                kp = G2.keep(q["type"], q["start"], q["start"] + 10, g2, *ctx[q["cid"]])
                r1.setdefault((gv, q["cid"]), []).append((b and kp, v and kp, q["type"]))
    res["용민평가_bearing_재현율_평균"] = round(float(np.mean(yrec)), 3)
    groups = {"새기종": lambda c: V.machine(c) in ("KUBO-1", "KUNFT"), "becken": lambda c: V.machine(c) == "becken"}
    for gn, f in groups.items():
        cs = [c for c in normal if f(c)]
        for gv in ("none", "H2"):
            for vn in ("base", "veto"):
                a = np.array([per[(vn, gv, c)] for c in cs], float)
                res[f"{gn}|{vn}|{gv}"] = dict(창오경보_원시=round(a[:, 0].mean(), 4), 최종오경보=round(a[:, 1].mean(), 4),
                                             경보난_정상회차=round(a[:, 2].mean(), 4))
            for j, nm in enumerate(["창오경보_원시", "최종오경보", "경보난_정상회차"]):
                res[f"{gn}|veto-base {nm}|{gv}"] = V.boot([per[("veto", gv, c)][j] for c in cs], [per[("base", gv, c)][j] for c in cs])
            res[f"{gn}|veto 후 경보 종류별 회차비율|{gv}"] = {t: round(n / len(cs), 3) for t, n in why.get((gn == "새기종", gv), Counter()).most_common()}
            rc = [c for c in cs if (gv, c) in r1]
            for t in V.RB:
                bb = [x[0] for c in rc for x in r1[(gv, c)] if x[2] == t]
                vv = [x[1] for c in rc for x in r1[(gv, c)] if x[2] == t]
                res[f"{gn}|R1 {t}|{gv}"] = dict(base=round(float(np.mean(bb)), 3), veto=round(float(np.mean(vv)), 3), n=len(bb))
            d = np.array([[sum(x[1] for x in r1[(gv, c)]) - sum(x[0] for x in r1[(gv, c)]), len(r1[(gv, c)])] for c in rc], float)
            bs = []
            for i in range(2000):
                ix = np.random.RandomState(i).randint(0, len(d), len(d))
                bs.append(d[ix, 0].sum() / d[ix, 1].sum())
            res[f"{gn}|R1 rb 재현율차|{gv}"] = [round(float(d[:, 0].sum() / d[:, 1].sum()), 4), [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]
    res["판단_베어링보정층_채택제안"] = bool(res["새기종|veto-base 경보난_정상회차|H2"][1][1] < 0
                                    and res["새기종|R1 rb 재현율차|H2"][1][0] > -0.05
                                    and res["용민평가_bearing_재현율_평균"] >= 0.90)
    json.dump(res, open(os.path.join(HERE, "rep19_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("ALLDONE")
