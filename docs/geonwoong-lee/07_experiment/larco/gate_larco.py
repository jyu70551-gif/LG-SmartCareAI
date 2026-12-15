"""
[프로토콜 7 — 결과 보기 전 고정] LARCO에서 단계 기반 이상음 거르기 재검증
- 검출기: smartcare_server best.pt, 10초 단위. 이상음 = normal 아닌 이벤트 6종.
- 거름(GATE-01): 급수음→급수 / 쏠림·덜덜·동전·베어링→탈수 / 마찰음→세탁·헹굼·탈수, 이벤트 ±10초.
- 단계 출처: none / oracle(센서 큰 단계) / tcn(TCN+v3, 회차 5겹 예측)
- 오경보: 정상기(becken 정상·KUBO-1·KUNFT) 회차별 '인정된 이상음' 10초 구간 비율. 회차 단위 짝지은 부트스트랩.
- 실제 고장: becken 정상 vs 고장, 회차별 이상음 구간 비율로 AUC. 주평가 회차(becken_cycles.csv '주평가'=True)가 기본, 전체도 보고.
  AUC 차이는 회차 재표본 부트스트랩(그룹별).
- 합격: tcn 오경보 감소 CI 상한 < 0, 그리고 주평가 AUC 차이(tcn-none) CI가 0을 포함하거나 0보다 큼.
"""
import collections
import csv
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(os.environ["USERPROFILE"], "Desktop", "3rd Project", "LARCO")
PH7 = ["급수", "가열", "세탁", "헹굼", "배수", "탈수", "정지"]
ALLOWED = {"inlet_hiss": {0}, "unbalance_knock": {5}, "rattle_buzz": {5}, "coin_hits": {5},
           "bearing_wear": {5}, "snag_squeal": {2, 3, 5}}
MARGIN = 10
CTX = ["none", "oracle", "tcn"]


def passes(label, ctx, on, off):
    if label not in ALLOWED:
        return False
    if ctx is None:
        return True
    a, b = max(0, int(on) - MARGIN), min(len(ctx), int(np.ceil(off)) + MARGIN + 1)
    return bool(np.isin(ctx[a:b], list(ALLOWED[label])).any())


def auc(pos, neg):
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort() + 1.0
    # 동점 평균 순위
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg = (csum - (cnt - 1) / 2.0)
    r = avg[inv]
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_diff(d):
    d = np.asarray(d, float)
    bs = [d[np.random.RandomState(i).randint(0, len(d), len(d))].mean() for i in range(2000)]
    return round(float(d.mean()), 4), [round(float(v), 4) for v in np.percentile(bs, [2.5, 97.5])]


if __name__ == "__main__":
    main_eval = {}
    for r in csv.DictReader(open(os.path.join(B, "becken_cycles.csv"), encoding="utf-8-sig")):
        main_eval[r["cycle_id"]] = r["주평가"] == "True"
    rate = {}
    by_stage = {k: collections.Counter() for k in CTX}
    by_cls = collections.Counter()
    for f in sorted(glob.glob(os.path.join(HERE, "events", "*.json"))):
        cid = os.path.basename(f)[:-5]
        pz = os.path.join(HERE, "pred", cid + ".npz")
        if not os.path.exists(pz):
            continue
        z = np.load(pz)
        ctx = {"none": None, "oracle": z["gt"], "tcn": z["pred"]}
        d = json.load(open(f))
        flagged = {k: set() for k in CTX}
        for s, lab, on, off, normal in d["events"]:
            if normal:
                continue
            for k in CTX:
                if passes(lab, ctx[k], s + on, s + off):
                    flagged[k].add(s)
            if "flt" not in cid:
                by_cls[lab] += 1
                gs = z["gt"][min(len(z["gt"]) - 1, int(s + on))]
                by_stage["oracle"][PH7[gs]] += 1
        rate[cid] = {k: len(v) / max(1, d["windows"]) for k, v in flagged.items()}
    normal = [c for c in rate if "flt" not in c]
    res = {"회차수": {"정상": len(normal), "becken고장": len([c for c in rate if "flt" in c])}}
    res["정상_오경보율"] = {k: round(float(np.mean([rate[c][k] for c in normal])), 4) for k in CTX}
    for m in sorted({c.split("_")[1] for c in normal}):
        cs = [c for c in normal if c.split("_")[1] == m]
        res[f"정상_오경보율_{m}"] = {k: round(float(np.mean([rate[c][k] for c in cs])), 4) for k in CTX}
    res["오경보차이_tcn-none"] = boot_diff([rate[c]["tcn"] - rate[c]["none"] for c in normal])
    res["오경보차이_oracle-none"] = boot_diff([rate[c]["oracle"] - rate[c]["none"] for c in normal])
    res["오경보차이_tcn-oracle"] = boot_diff([rate[c]["tcn"] - rate[c]["oracle"] for c in normal])
    res["정상기_이상음_종류"] = dict(by_cls.most_common())
    res["정상기_이상음_센서단계"] = dict(by_stage["oracle"].most_common())
    for subset, cond in [("주평가", lambda c: main_eval.get(c, False)), ("becken전체", lambda c: True)]:
        pos = [c for c in rate if "becken-flt" in c and cond(c)]
        neg = [c for c in rate if c.startswith("wm_becken_") and cond(c)]
        out = {"n": [len(neg), len(pos)]}
        for k in CTX:
            out[k] = round(auc(np.array([rate[c][k] for c in pos]), np.array([rate[c][k] for c in neg])), 3)
            out[f"고장_평균비율_{k}"] = round(float(np.mean([rate[c][k] for c in pos])), 4)
            out[f"정상_평균비율_{k}"] = round(float(np.mean([rate[c][k] for c in neg])), 4)
        diffs = []
        for i in range(2000):
            r = np.random.RandomState(i)
            pp = [pos[j] for j in r.randint(0, len(pos), len(pos))]
            nn = [neg[j] for j in r.randint(0, len(neg), len(neg))]
            a = lambda k: auc(np.array([rate[c][k] for c in pp]), np.array([rate[c][k] for c in nn]))
            diffs.append(a("tcn") - a("none"))
        out["AUC차이_tcn-none"] = [round(out["tcn"] - out["none"], 3), [round(float(v), 3) for v in np.percentile(diffs, [2.5, 97.5])]]
        res[f"고장구분_{subset}"] = out
    json.dump(dict(res=res, rate=rate), open(os.path.join(HERE, "gate_larco_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
