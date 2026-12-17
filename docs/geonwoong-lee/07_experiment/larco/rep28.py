"""
[프로토콜 28 — 결과 보기 전 고정, 2026-12-17] 실시간 서버 경로에서 CE '탈수 중' 거름으로 NOTE-09를 고쳐도 되는가
- 배경: 프로토콜 26(GATE-15)은 50초 대표 모델 경보로 거름을 검증했다. 실시간 서버는 이벤트 CRNN과
  wash-repeat 알림 규칙(smartcare_server/alert_policy.py, assets/alert_policy.json)을 쓴다. 이 경로 그대로 다시 잰다.
- 거름 규칙(GATE-16): 탈수 전용 종류(unbalance_knock, rattle_buzz, coin_hits, bearing_wear; GATE-01)는 CE가 그 10초 창을
  '탈수'로 확정(final, 10초 뒤)한 창만 반복 횟수에 센다. 다른 종류(inlet_hiss, snag_squeal)는 그대로. k-NN은 손대지 않는다.
- 모델: 서버 CRNN(best.pt)과 알림 규칙(43개 정상 세탁으로 맞춤, LARCO 미사용). CE는 그 기종을 뺀 가중치(A_<기종>).
- 회차: KUBO-1·KUNFT 정상 회차 중 프로토콜 25에 쓴 회차를 뺌. 프로토콜 26에 안 쓴 회차 우선, 기종별 최대 12회차
  (시드 28000). 기종의 새 회차가 5개 미만이면 프로토콜 26 회차로 채우고 기록한다.
- 측정
  A 오경보: 정상 세탁 전체에서 탈수 전용 종류 알림 수와 알림이 난 세탁 수(거름 전/후).
  B 놓침: 센서 정답상 50초 내내 탈수인 구간(프로토콜 25와 같은 고르는 법, 시드 28000+번호*10+5)에 시연음 coin·impact·rattle을
    splice(통째 교체)·overlay0(같은 크기 겹침)로 넣는다. 거름 전 목표 종류 알림이 났는데 거름 후 사라지면 놓침.
    삽입 없이도 목표 종류가 거름 후 알림이 나는 회차는 효과를 가릴 수 없어 분모에서 빼고 따로 센다.
  C 단계: 10초 창(센서 다수결) 기준 CE 확정 결과의 탈수 재현율·정밀도.
  D (판단에 안 씀, 위험 보고) 같은 시연음을 센서상 세탁 구간 50초에 넣었을 때 거름이 막는 비율.
- 판단
  G0: 거름 전 탈수 전용 오경보 알림 3건 미만이면 '거를 오경보가 거의 없음'(G1 판단 불가).
  G1: 탈수 전용 오경보 알림을 50% 이상 줄임.
  G2: 놓침률 ≤ 5%이고 95% 상한(Clopper-Pearson) ≤ 10% (splice·overlay0 각각).
  G3: CE 탈수 재현율 ≥ 0.90.
  G1·G2·G3 모두 만족 → '실시간 서버에서 탈수 전용 종류에 한해 NOTE-09 수정 권고'.
- 한계: LARCO는 유럽 드럼세탁기(LG 아님). 시연음은 합성음. 실제 고장 소리의 발생 단계 가정(GATE-01)은 LG 안내 기반.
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
import rep_eval as R  # noqa: E402
import rep_veto as V  # noqa: E402

OUT = os.path.join(HERE, "rep28")
SR = P.SR
WIN = 10 * SR
SPIN_ONLY = {"unbalance_knock", "rattle_buzz", "coin_hits", "bearing_wear"}
SOUNDS = {"coin": "coin_hits", "impact": "unbalance_knock", "rattle": "rattle_buzz"}
MIXES = ("splice", "overlay0")
SPIN = P.CODE["spin"]
_det = {}


def detector():
    if "d" not in _det:
        import torch
        torch.set_num_threads(1)
        sys.path.insert(0, R.SRV)
        from detector import Detector, CLASSES
        from alert_policy import load_policy
        d = Detector()
        pol = load_policy()
        post = json.load(open(os.path.join(R.SRV, "assets", "postproc.json")))
        _det["d"] = (d, CLASSES, pol["rules"], post)
    return _det["d"]


def hits_of(wave):
    """서버와 같은 창 판정: analyze → window_hits."""
    from alert_policy import window_hits
    d, classes, rules, post = detector()
    pcm = (np.clip(wave, -1, 1 - 1 / 32768) * 32768).astype("<i2").tobytes()
    _, probs = d.analyze(pcm)
    return sorted(window_hits(probs, classes, post, rules))


def ce_push(sess, wave, store):
    for w in sess.push(wave):
        if w["final"]:
            store[w["start_s"]] = P.CODE[w["stage"]]


def run_block(m, snap_sess, snap_store, y, t_end, block):
    """스냅샷(블록 직전)에서 블록 5창 + 다음 원래 창 1개를 넣어 블록 5창의 확정 단계를 얻는다."""
    ss = copy.deepcopy(snap_sess, memo={id(m): m})
    st = dict(snap_store)
    for b in range(5):
        ce_push(ss, block[b * WIN:(b + 1) * WIN], st)
    nxt = y[t_end * SR:(t_end + 10) * SR]
    if len(nxt) == WIN:
        ce_push(ss, nxt, st)
    return [st.get(t_end - 50 + 10 * b) for b in range(5)]


def pick_wash(gt, seed):
    n = len(gt) // 10
    maj = np.array([np.bincount(gt[k * 10:(k + 1) * 10], minlength=7).argmax() for k in range(n)])
    ends = [e * 10 for e in range(12, n + 1) if np.all(maj[e - 5:e] == P.CODE["wash"])]
    return int(np.random.RandomState(seed).choice(ends)) if ends else None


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
    t_spin = P.pick(gt, SPIN, 28000 + idx * 10 + 5)
    t_wash = pick_wash(gt, 28000 + idx * 10 + 7)
    sess, store, snaps, hits = m.session(), {}, {}, []
    for a in range(n):
        for t in (t_spin, t_wash):
            if t is not None and a * 10 == t - 50:
                snaps[t] = (copy.deepcopy(sess, memo={id(m): m}), dict(store))
        w = y[a * WIN:(a + 1) * WIN]
        ce_push(sess, w, store)
        hits.append(hits_of(w))
    stage = [store.get(a * 10) for a in range(n)]
    maj = [int(np.bincount(gt[a * 10:(a + 1) * 10], minlength=7).argmax()) if len(gt[a * 10:(a + 1) * 10]) else None
           for a in range(n)]
    rec = {"cycle": cid, "n": n, "hits": hits, "stage": stage, "gt": maj, "ins": {}}
    C = P.clips()
    for kind, t in (("spin", t_spin), ("wash", t_wash)):
        if t is None or t not in snaps or t * SR > len(y):
            continue
        block = y[(t - 50) * SR:t * SR]
        for how in MIXES:
            for snd in SOUNDS:
                mixed = R.q16(P.mix(block, C[snd], how))
                rec["ins"][f"{kind}|{how}|{snd}"] = {
                    "t_end": t,
                    "hits": [hits_of(mixed[b * WIN:(b + 1) * WIN]) for b in range(5)],
                    "stage": run_block(m, snaps[t][0], snaps[t][1], y, t, mixed)}
    json.dump(rec, open(o, "w"))
    return cid


def notified(hits, stage, rules, gated):
    counts = {}
    out = set()
    for h, s in zip(hits, stage):
        for lab in h:
            if gated and lab in SPIN_ONLY and s != SPIN:
                continue
            counts[lab] = counts.get(lab, 0) + 1
            if counts[lab] >= int(rules[lab]["repeats"]):
                out.add(lab)
    return out


def cp_upper(k, n, a=0.05):
    from scipy.stats import beta
    return 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))


def summarize(recs, rules):
    res = {"회차수": len(recs), "기종별": {}, "녹음시간h": round(sum(r["n"] for r in recs) * 10 / 3600, 2)}
    for r in recs:
        res["기종별"][V.machine(r["cycle"])] = res["기종별"].get(V.machine(r["cycle"]), 0) + 1
    # A 오경보
    fa = {"거름전": {"알림": 0, "세탁": 0, "종류별": {}}, "거름후": {"알림": 0, "세탁": 0, "종류별": {}}}
    other = {"거름전": 0, "거름후": 0}
    for r in recs:
        for key, g in (("거름전", False), ("거름후", True)):
            got = notified(r["hits"], r["stage"], rules, g)
            so = got & SPIN_ONLY
            fa[key]["알림"] += len(so)
            fa[key]["세탁"] += bool(so)
            for lab in so:
                fa[key]["종류별"][lab] = fa[key]["종류별"].get(lab, 0) + 1
            other[key] += len(got - SPIN_ONLY)
    res["A_오경보_탈수전용"] = fa
    res["A_다른종류_알림(변화없어야)"] = other
    # B 놓침, D 세탁 중 차단
    for kind, name in (("spin", "B_놓침_탈수구간삽입"), ("wash", "D_차단_세탁구간삽입(위험보고)")):
        out = {}
        for how in MIXES:
            det = lost = confound = 0
            for r in recs:
                for snd, lab in SOUNDS.items():
                    k = f"{kind}|{how}|{snd}"
                    if k not in r["ins"]:
                        continue
                    if lab in notified(r["hits"], r["stage"], rules, True):
                        confound += 1
                        continue
                    t0 = (r["ins"][k]["t_end"] - 50) // 10
                    h = list(r["hits"]); s = list(r["stage"])
                    h[t0:t0 + 5] = r["ins"][k]["hits"]; s[t0:t0 + 5] = r["ins"][k]["stage"]
                    if lab in notified(h, s, rules, False):
                        det += 1
                        lost += lab not in notified(h, s, rules, True)
            out[how] = {"거름전_알림": det, "거름으로_사라짐": lost,
                        "비율": round(lost / det, 4) if det else None,
                        "95%상한": round(cp_upper(lost, det), 4) if det else None, "기존알림으로_제외": confound}
        res[name] = out
    # C 단계
    tp = fn = fp = tot = ok4 = 0
    m4 = {0: 0, 1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 3}
    for r in recs:
        for s, g in zip(r["stage"], r["gt"]):
            if s is None or g is None:
                continue
            tot += 1
            ok4 += m4[s] == m4[g]
            tp += s == SPIN and g == SPIN
            fn += s != SPIN and g == SPIN
            fp += s == SPIN and g != SPIN
    ins_spin = [x == SPIN for r in recs for k, v in r["ins"].items() if k.startswith("spin|") for x in v["stage"]]
    res["C_단계"] = {"창수": tot, "탈수_재현율": round(tp / (tp + fn), 4), "탈수_정밀도": round(tp / (tp + fp), 4),
                    "4종_정확도(참고, 정지 기준 다름)": round(ok4 / tot, 4),
                    "이상음_넣은_탈수창_탈수판정률": round(float(np.mean(ins_spin)), 4) if ins_spin else None}
    b, a = fa["거름전"]["알림"], fa["거름후"]["알림"]
    g0 = b >= 3
    g1 = g0 and a <= 0.5 * b
    g2 = all(v["비율"] is not None and v["비율"] <= 0.05 and v["95%상한"] <= 0.10 for v in res["B_놓침_탈수구간삽입"].values())
    g3 = res["C_단계"]["탈수_재현율"] >= 0.90
    res["판단"] = {"G0_오경보충분": g0, "G1": g1, "G2": g2, "G3": g3}
    res["결론"] = ("실시간 서버에서 탈수 전용 종류에 한해 NOTE-09 수정 권고" if (g1 and g2 and g3)
                 else "불합격: NOTE-09 유지")
    return res


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    used25 = {json.load(open(f))["cycle"] for f in glob.glob(os.path.join(HERE, "rep25", "wm_*.json"))}
    used26 = {json.load(open(f))["cycle"] for f in glob.glob(os.path.join(HERE, "rep26", "wm_*.json"))}
    feats = {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(HERE, "feats", "*.npz"))}
    normal = sorted(c for c in feats if "flt" not in c and c not in used25
                    and os.path.exists(os.path.join(HERE, "pred13", f"A_{c}.npz")))
    paths = {os.path.basename(a)[:-5]: a for a in glob.glob(os.path.join(G2.B, "audio", "washing_machine", "*", "*", "*.flac"))}
    chosen, reused = [], []
    for dev in ("KUBO-1", "KUNFT"):
        fresh = [c for c in normal if V.machine(c) == dev and c not in used26 and c in paths]
        old = [c for c in normal if V.machine(c) == dev and c in used26 and c in paths]
        rs = np.random.RandomState(28000)
        pick = sorted(rs.choice(fresh, min(12, len(fresh)), replace=False).tolist()) if fresh else []
        if len(pick) < 5:
            add = sorted(rs.choice(old, min(12 - len(pick), len(old)), replace=False).tolist()) if old else []
            reused += add
            pick += add
        chosen += pick
    print("회차", len(chosen), "26 재사용", len(reused), flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == "list":
        print(chosen); sys.exit()
    with Pool(int(os.environ.get("REP28_PROCS", "6"))) as p:
        for k, _ in enumerate(p.imap_unordered(job, [(i, c, paths[c]) for i, c in enumerate(chosen)]), 1):
            print("done", k, len(chosen), flush=True)
    sys.path.insert(0, R.SRV)
    from alert_policy import load_policy
    recs = [json.load(open(os.path.join(OUT, c + ".json"))) for c in chosen]
    res = summarize(recs, load_policy()["rules"])
    res["회차목록"] = chosen
    res["26_재사용"] = reused
    json.dump(res, open(os.path.join(HERE, "rep28_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "회차목록"}, ensure_ascii=False, indent=1))
    print("ALLDONE")
