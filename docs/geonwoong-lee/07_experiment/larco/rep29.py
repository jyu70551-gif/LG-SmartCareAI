"""
[프로토콜 29 — 결과 보기 전 고정, 2026-12-17] CE를 '거름'이 아니라 '보정층'으로 쓰면 놓침 없이 오경보를 줄이는가
- 배경: 프로토콜 28(GATE-16)의 거름(탈수 아닌 창은 0으로 셈)은 놓침 18~25%로 불합격. 놓친 경우는 CE가 탈수 시작을
  배수·정지로 본 경우였다. 보정층은 탈수 아닌 창을 '덜 세어' 경보를 막지 않고 늦춘다.
- 방법(탈수 전용 종류 unbalance_knock·rattle_buzz·coin_hits·bearing_wear의 창 가중치. 다른 종류는 항상 1):
  base  1 (지금 서버)
  gate  CE 확정 단계가 탈수면 1, 아니면 0 (프로토콜 28)
  M1    max(0.5, p_spin)  (p_spin: CE 동작 확률 중 탈수, 10초 평균, 확정 시점 값)
  M2    CE 확정 단계가 탈수면 1, 아니면 0.5 (탈수가 아니면 반복 기준이 사실상 2배)
  가중치 합이 종류별 repeats 이상이면 알림(서버 alert_policy 규칙과 같은 창 판정).
- 회차(판단용): KUBO-1 정상 회차 중 프로토콜 25·26·28에 안 쓴 회차 12개(시드 29000). KUNFT는 남은 새 회차가 없다.
  (참고용) 프로토콜 28의 18회차도 같은 코드로 돌려 확률을 기록하고 경계·확신도 분석에 쓴다. 판단에는 쓰지 않는다.
- 측정(삽입한 창의 판정만으로 셈 — 나머지 세탁의 창은 섞지 않음)
  A 오경보: 정상 세탁 전체의 탈수 전용 알림 수(방법별).
  B 탈수 놓침: 센서상 100초 내내 탈수인 구간(회차마다 탈수 덩어리 최대 3곳, 시드 29000+번호*10+k)에 시연음
    coin·impact·rattle을 splice·overlay0로 넣음. base가 알림을 내는 경우 중 방법이 알림을 못 내는 비율.
  C 비탈수 지속: 센서상 150초 내내 세탁인 구간(1곳)에 같은 방식으로 넣음. base가 알림을 내는 경우 중 방법이 150초 안에
    알림을 내는 비율과, 알림 시점(삽입 시작부터 초)의 중앙값.
- 판단(판단용 회차, 방법별)
  G1: 오경보 알림을 30% 이상 줄임 (base 오경보가 3건 미만이면 판단 불가).
  G2: B 놓침 ≤ 5%이고 95% 상한 ≤ 10% (splice·overlay0 합산).
  G3: C 알림 비율 ≥ 95% (splice·overlay0 합산).
  셋 다 만족하는 방법이 있으면 '보정층 채택 권고(그중 오경보가 가장 적은 방법)'. 없으면 '불합격'.
- 분석(판단에 안 씀): 센서 정답에서 배수↔탈수 전환 ±30초를 '경계' 라벨로 바꾼 혼동행렬, 탈수 확률 문턱별 정밀도·재현율.
"""
import copy
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gate2 as G2  # noqa: E402
import rep25 as P  # noqa: E402
import rep28 as Q  # noqa: E402
import rep_eval as R  # noqa: E402
import rep_veto as V  # noqa: E402

OUT = os.path.join(HERE, "rep29")
SR, WIN = P.SR, 10 * P.SR
SPIN = P.CODE["spin"]
SPIN_ONLY = Q.SPIN_ONLY
SOUNDS = Q.SOUNDS
MIXES = Q.MIXES
METHODS = ("base", "gate", "M1", "M2")


def ce_push(sess, wave, store):
    for w in sess.push(wave):
        if w["final"]:
            store[w["start_s"]] = (P.CODE[w["stage"]], float(w["action_probabilities"]["spin"]))


def blocks(gt, code, nwin, seed, k_max):
    """센서 정답 10초 다수결이 nwin창 연속 code인 구간 끝(초). 서로 다른 덩어리에서 최대 k_max개."""
    n = len(gt) // 10
    maj = np.array([np.bincount(gt[k * 10:(k + 1) * 10], minlength=7).argmax() for k in range(n)])
    ends = [e for e in range(nwin + 6, n + 1) if np.all(maj[e - nwin:e] == code)]
    segs, cur = [], []
    for e in ends:
        if cur and e != cur[-1] + 1:
            segs.append(cur); cur = []
        cur.append(e)
    if cur:
        segs.append(cur)
    rs = np.random.RandomState(seed)
    pick = sorted(rs.choice(len(segs), min(k_max, len(segs)), replace=False).tolist()) if segs else []
    return [int(rs.choice(segs[i])) * 10 for i in pick]


def job(args):
    idx, cid, path = args
    o = os.path.join(OUT, cid + ".json")
    if os.path.exists(o):
        return cid
    import torch
    import torchaudio
    gt = np.load(os.path.join(HERE, "pred13", f"A_{cid}.npz"))["gt"].astype(int)
    y, sr = sf.read(path, dtype="float32")
    y = y if y.ndim == 1 else y.mean(1)
    y = R.q16(torchaudio.functional.resample(torch.from_numpy(y), sr, SR).numpy())
    m = P.model("A_" + V.machine(cid))
    n = len(y) // WIN
    spins = blocks(gt, SPIN, 10, 29000 + idx * 10, 3)
    washes = blocks(gt, P.CODE["wash"], 15, 29000 + idx * 10 + 7, 1)
    plan = [("spin", t, 10) for t in spins] + [("wash", t, 15) for t in washes]
    starts = {t - 10 * L: (kind, t, L) for kind, t, L in plan}
    sess, store, snaps, hits = m.session(), {}, {}, []
    for a in range(n):
        if a * 10 in starts:
            snaps[a * 10] = (copy.deepcopy(sess, memo={id(m): m}), dict(store))
        w = y[a * WIN:(a + 1) * WIN]
        ce_push(sess, w, store)
        hits.append(Q.hits_of(w))
    rec = {"cycle": cid, "n": n, "hits": hits, "stage": [store.get(a * 10) for a in range(n)],
           "gt_sec": gt[: n * 10].tolist(), "ins": {}}
    C = P.clips()
    for s0, (kind, t, L) in starts.items():
        if s0 not in snaps or t * SR > len(y):
            continue
        block = y[s0 * SR:t * SR]
        for how in MIXES:
            for snd in SOUNDS:
                clip = np.tile(C[snd], int(np.ceil(L / 5)))[: L * WIN]   # 50초 시연음을 이어 붙여 길이를 맞춤
                mixed = R.q16(P.mix(block, clip, how))
                ss = copy.deepcopy(snaps[s0][0], memo={id(m): m})
                st = dict(snaps[s0][1])
                for b in range(L):
                    ce_push(ss, mixed[b * WIN:(b + 1) * WIN], st)
                nxt = y[t * SR:(t + 10) * SR]
                if len(nxt) == WIN:
                    ce_push(ss, nxt, st)
                rec["ins"][f"{kind}|{t}|{how}|{snd}"] = {
                    "hits": [Q.hits_of(mixed[b * WIN:(b + 1) * WIN]) for b in range(L)],
                    "stage": [st.get(s0 + 10 * b) for b in range(L)]}
    json.dump(rec, open(o, "w"))
    return cid


def weight(method, lab, st):
    if lab not in SPIN_ONLY or method == "base":
        return 1.0
    stage, p = st if st is not None else (None, 0.0)
    if method == "gate":
        return 1.0 if stage == SPIN else 0.0
    if method == "M1":
        return max(0.5, p)
    return 1.0 if stage == SPIN else 0.5


def first_alert(hits, stages, rules, method, only=None):
    """종류별 첫 알림 창 번호."""
    acc, out = {}, {}
    for i, (h, st) in enumerate(zip(hits, stages)):
        for lab in h:
            if only and lab != only:
                continue
            acc[lab] = acc.get(lab, 0.0) + weight(method, lab, st)
            if lab not in out and acc[lab] >= int(rules[lab]["repeats"]) - 1e-9:
                out[lab] = i
    return out


def cp_upper(k, n, a=0.05):
    from scipy.stats import beta
    return 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))


def evaluate(recs, rules):
    res = {"회차수": len(recs), "녹음시간h": round(sum(r["n"] for r in recs) * 10 / 3600, 2)}
    fa = {}
    for mth in METHODS:
        k = 0
        for r in recs:
            k += len(set(first_alert(r["hits"], r["stage"], rules, mth)) & SPIN_ONLY)
        fa[mth] = k
    res["A_오경보_탈수전용_알림"] = fa
    for kind, name in (("spin", "B_탈수100초_놓침"), ("wash", "C_세탁150초_알림")):
        out = {}
        for mth in METHODS:
            base_n = got = 0
            delays = []
            for r in recs:
                for key, v in r["ins"].items():
                    kd, _, how, snd = key.split("|")
                    if kd != kind:
                        continue
                    lab = SOUNDS[snd]
                    b = first_alert(v["hits"], v["stage"], rules, "base", lab)
                    if lab not in b:
                        continue
                    base_n += 1
                    a = first_alert(v["hits"], v["stage"], rules, mth, lab)
                    if lab in a:
                        got += 1
                        delays.append((a[lab] + 1) * 10)
            lost = base_n - got
            out[mth] = {"base_알림": base_n, "방법_알림": got, "놓침": lost,
                        "놓침률": round(lost / base_n, 4) if base_n else None,
                        "놓침_95%상한": round(cp_upper(lost, base_n), 4) if base_n else None,
                        "알림시점_중앙값_초": float(np.median(delays)) if delays else None}
        res[name] = out
    dec = {}
    for mth in ("gate", "M1", "M2"):
        g0 = fa["base"] >= 3
        g1 = g0 and fa[mth] <= 0.7 * fa["base"]
        b = res["B_탈수100초_놓침"][mth]
        c = res["C_세탁150초_알림"][mth]
        g2 = b["놓침률"] is not None and b["놓침률"] <= 0.05 and b["놓침_95%상한"] <= 0.10
        g3 = c["base_알림"] > 0 and c["방법_알림"] / c["base_알림"] >= 0.95
        dec[mth] = {"G1": g1, "G2": g2, "G3": g3, "합격": g1 and g2 and g3}
    res["판단"] = dec
    ok = [m for m in dec if dec[m]["합격"]]
    res["결론"] = (f"보정층 채택 권고: {min(ok, key=lambda m: fa[m])}" if ok else "불합격")
    return res


def analysis(recs):
    """경계 라벨 혼동행렬, 탈수 확률 문턱별 정밀도·재현율 (판단에 안 씀)."""
    N = ["급수", "가열", "세탁", "헹굼", "배수", "탈수", "정지"]
    rows = N[:4] + ["배수", "배수(경계)", "탈수(경계)", "탈수", "정지"]
    cm7 = np.zeros((7, 7), int)
    cmb = np.zeros((len(rows), 7), int)
    probs = []
    for r in recs:
        g = np.array(r["gt_sec"])
        trans = np.flatnonzero(((g[1:] == 4) & (g[:-1] == 5)) | ((g[1:] == 5) & (g[:-1] == 4))) + 1
        near = np.zeros(len(g), bool)
        for t in trans:
            near[max(0, t - 30):t + 30] = True
        for a, st in enumerate(r["stage"]):
            seg = g[a * 10:(a + 1) * 10]
            if st is None or len(seg) < 10:
                continue
            gm = int(np.bincount(seg, minlength=7).argmax())
            cm7[gm, st[0]] += 1
            if gm == 4:
                row = 5 if near[a * 10:(a + 1) * 10].any() else 4
            elif gm == 5:
                row = 6 if near[a * 10:(a + 1) * 10].any() else 7
            else:
                row = {0: 0, 1: 1, 2: 2, 3: 3, 6: 8}[gm]
            cmb[row, st[0]] += 1
            probs.append((st[1], gm == 5, gm == 5 and not near[a * 10:(a + 1) * 10].any()))
    def rec(cm, i, j):
        return round(cm[i, j] / cm[i].sum(), 4) if cm[i].sum() else None
    out = {"열": N, "7단계_혼동행렬": {N[i]: cm7[i].tolist() for i in range(7)},
           "경계분리_혼동행렬": {rows[i]: cmb[i].tolist() for i in range(len(rows))},
           "탈수_재현율": {"전체": rec(cm7, 5, 5), "본구간": rec(cmb, 7, 5), "경계": rec(cmb, 6, 5)},
           "배수_재현율": {"전체": rec(cm7, 4, 4), "본구간": rec(cmb, 4, 4), "경계": rec(cmb, 5, 4)},
           "탈수_정밀도": round(cm7[5, 5] / cm7[:, 5].sum(), 4)}
    p = np.array([x[0] for x in probs]); isspin = np.array([x[1] for x in probs]); core = np.array([x[2] for x in probs])
    th = {}
    for t in (0.5, 0.7, 0.9, 0.95):
        sel = p >= t
        th[str(t)] = {"정밀도": round(float(isspin[sel].mean()), 4) if sel.any() else None,
                      "탈수_재현율": round(float(sel[isspin].mean()), 4), "탈수본구간_재현율": round(float(sel[core].mean()), 4),
                      "창수": int(sel.sum())}
    out["탈수확률_문턱별"] = th
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    used = set()
    for d in ("rep25", "rep26", "rep28"):
        used |= {json.load(open(f))["cycle"] for f in glob.glob(os.path.join(HERE, d, "wm_*.json"))}
    feats = {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(HERE, "feats", "*.npz"))}
    paths = {os.path.basename(a)[:-5]: a for a in glob.glob(os.path.join(G2.B, "audio", "washing_machine", "*", "*", "*.flac"))}
    fresh = sorted(c for c in feats if "KUBO" in c and "flt" not in c and c not in used and c in paths
                   and os.path.exists(os.path.join(HERE, "pred13", f"A_{c}.npz")))
    rs = np.random.RandomState(29000)
    judge = sorted(rs.choice(fresh, min(12, len(fresh)), replace=False).tolist())
    ref = sorted(json.load(open(f))["cycle"] for f in glob.glob(os.path.join(HERE, "rep28", "wm_*.json")))
    print("판단용", len(judge), "(새 KUBO-1 후보", len(fresh), ") 참고용", len(ref), flush=True)
    allc = judge + ref
    with Pool(int(os.environ.get("REP29_PROCS", "6"))) as p:
        for k, _ in enumerate(p.imap_unordered(job, [(i, c, paths[c]) for i, c in enumerate(allc)]), 1):
            print("done", k, len(allc), flush=True)
    sys.path.insert(0, R.SRV)
    from alert_policy import load_policy
    rules = load_policy()["rules"]
    load = lambda cs: [json.load(open(os.path.join(OUT, c + ".json"))) for c in cs]
    J, F = load(judge), load(ref)
    res = {"판단용": evaluate(J, rules), "참고_프로토콜28회차": evaluate(F, rules),
           "분석_전체30회": analysis(J + F), "판단용_회차": judge}
    json.dump(res, open(os.path.join(HERE, "rep29_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALLDONE")
