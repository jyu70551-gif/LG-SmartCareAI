"""
[프로토콜 26 — 결과 보기 전 고정] CE '탈수 중' 여부로 탈수 전용 이상음 경보를 거르면 이득인가
- 배경: 프로토콜 25에서 탈수 판정만 이상음이 겹쳐도 0.92~0.95로 유지됨(사후 관찰). 그래서 여기서는 rep25에 안 쓴 회차로 새로 검증.
- 거름 규칙(GATE): representative_joint_v1이 탈수 전용 종류(unbalance_knock, rattle_buzz, coin_hits, bearing_wear;
  gate2.ACT_ALLOWED 기준 탈수만 허용)를 통과시켰는데, 같은 50초에 대한 CE 판정(초 단위 단계 다수결; 마지막 두 창은
  그 시점의 임시 결과 = 실시간에서 알 수 있는 정보만)이 spin이 아니면 그 경보를 '거름'. 다른 종류(inlet_hiss, snag_squeal)는 손대지 않음.
- 회차: KUBO-1, KUNFT 정상 회차 중 rep25에서 고른 20회차와 학습 회차를 뺀 나머지, 기종별 최대 10회차(시드 26000).
  CE는 그 기종을 뺀 가중치(A_<기종>).
- 측정 A(오경보): 정상 녹음 전체를 0초부터 겹치지 않는 50초 구간으로 나눠 8034에 보냄. 탈수 전용 종류가 통과한 구간 = 오경보.
  거름 전/후 오경보 구간 수와 시간당 건수.
- 측정 B(놓침): 각 회차에서 탈수 구간(프로토콜 25와 같은 고르는 법, 시드 26000+번호*10+5)에 시연 합성음 coin, impact, rattle을
  splice(통째 교체)와 overlay0(같은 크기 겹침)로 넣음. 8034가 목표 종류를 통과시킨 경우 중 거름 규칙이 지워 버린 비율 = 놓침률.
- 판단
  G0: 거름 전 오경보 구간이 3개 미만이면 '거를 오경보가 거의 없음 → 효과 없음'으로 끝냄(G1 평가 안 함).
  G1: 오경보를 50% 이상 줄임.
  G2: 놓침률 ≤ 5% (splice와 overlay0 각각).
  G1과 G2 모두 만족 → 'CE 탈수 거름 채택 권고'. 아니면 → '45초 시연은 representative 결과만 사용'.
- 한계: LARCO 정상 녹음은 LG 세탁기가 아님. 오경보는 이 녹음 조건에서만의 값. bearing_wear는 시연 합성음이 없어 놓침 측정에서 빠짐.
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

OUT = os.path.join(HERE, "rep26")
SR = P.SR
SPIN_ONLY = {"unbalance_knock", "rattle_buzz", "coin_hits", "bearing_wear"}
MISS_SOUNDS = {"coin": "coin_hits", "impact": "unbalance_knock", "rattle": "rattle_buzz"}
MISS_MIXES = ("splice", "overlay0")


def spin_of(got, t):
    secs = [P.CODE[x] for k in range(t - 50, t, 10) for x in got[k]["seconds"]]
    return int(np.bincount(secs, minlength=7).argmax()) == P.CODE["spin"]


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
    n50 = len(y) // (50 * SR)
    # 정상 녹음 전체를 10초씩 실시간처럼 넣고, 50초 구간 끝마다 그 시점의 CE 판정 기록
    sess, got, spin_block = m.session(), {}, []
    t_ins = P.pick(gt, 5, 26000 + idx * 10 + 5)
    snap = None
    for a in range(n50 * 5):
        if t_ins is not None and a * 10 == t_ins - 50:
            snap = (copy.deepcopy(sess, memo={id(m): m}), dict(got))
        for w in sess.push(y[a * 10 * SR:(a + 1) * 10 * SR]):
            got[w["start_s"]] = w
        if (a + 1) % 5 == 0:
            spin_block.append(spin_of(got, (a + 1) * 10))
    for b in range(n50):
        np.save(os.path.join(OUT, "wav", f"{cid}__n{b}.npy"), y[b * 50 * SR:(b + 1) * 50 * SR])
    rec = {"cycle": cid, "n_blocks": n50, "spin_block": spin_block, "t_ins": t_ins, "ins_spin": {}}
    if snap is not None and t_ins * SR <= len(y):
        C = P.clips()
        block = y[(t_ins - 50) * SR:t_ins * SR]
        for how in MISS_MIXES:
            for snd in MISS_SOUNDS:
                last = R.q16(P.mix(block, C[snd], how))
                ss = copy.deepcopy(snap[0], memo={id(m): m})
                g = dict(snap[1])
                for b in range(5):
                    for w in ss.push(last[b * 10 * SR:(b + 1) * 10 * SR]):
                        g[w["start_s"]] = w
                rec["ins_spin"][f"{how}|{snd}"] = spin_of(g, t_ins)
                np.save(os.path.join(OUT, "wav", f"{cid}__{how}__{snd}.npy"), last)
    json.dump(rec, open(o, "w"))
    return cid


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "wav"), exist_ok=True)
    used25 = {json.load(open(f))["cycle"] for f in glob.glob(os.path.join(HERE, "rep25", "wm_*.json"))}
    feats = {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(HERE, "feats", "*.npz"))}
    normal = sorted(c for c in feats if "flt" not in c and c not in R.TRAIN_CYCLES and c not in used25)
    paths = {os.path.basename(a)[:-5]: a for a in glob.glob(os.path.join(G2.B, "audio", "washing_machine", "*", "*", "*.flac"))}
    chosen = []
    for dev in ("KUBO-1", "KUNFT"):
        cs = [c for c in normal if V.machine(c) == dev and os.path.exists(os.path.join(HERE, "pred13", f"A_{c}.npz"))]
        rs = np.random.RandomState(26000)
        chosen += sorted(rs.choice(cs, min(10, len(cs)), replace=False).tolist()) if cs else []
    print("회차", len(chosen), "rep25와 겹침", len(set(chosen) & used25), flush=True)
    with Pool(6) as p:
        for k, _ in enumerate(p.imap_unordered(job, [(i, c, paths[c]) for i, c in enumerate(chosen)]), 1):
            print("CE", k, len(chosen), flush=True)
    det_path = os.path.join(OUT, "det.json")
    det = json.load(open(det_path)) if os.path.exists(det_path) else {}
    recs = [json.load(open(os.path.join(OUT, c + ".json"))) for c in chosen]
    for r in recs:
        keys = [f"{r['cycle']}__n{b}" for b in range(r["n_blocks"])] + [f"{r['cycle']}__{k.replace('|', '__')}" for k in r["ins_spin"]]
        for key in keys:
            if key not in det:
                det[key] = P.analyze(np.load(os.path.join(OUT, "wav", key + ".npy")))
        json.dump(det, open(det_path, "w"))
        print("판정", r["cycle"], flush=True)
    hours = sum(r["n_blocks"] for r in recs) * 50 / 3600
    fa_before = fa_after = 0
    fa_kinds = {}
    for r in recs:
        for b in range(r["n_blocks"]):
            hit = SPIN_ONLY & set(det[f"{r['cycle']}__n{b}"])
            if hit:
                fa_before += 1
                fa_kinds.update({k: fa_kinds.get(k, 0) + 1 for k in hit})
                if r["spin_block"][b]:
                    fa_after += 1
    res = {"회차수": len(recs), "녹음시간h": round(hours, 2), "50초구간수": sum(r["n_blocks"] for r in recs),
           "오경보": dict(거름전=fa_before, 거름후=fa_after, 거름전_시간당=round(fa_before / hours, 3),
                       거름후_시간당=round(fa_after / hours, 3), 종류별=fa_kinds)}
    miss = {}
    for how in MISS_MIXES:
        det_n = gated = 0
        for r in recs:
            for snd, lab in MISS_SOUNDS.items():
                k = f"{how}|{snd}"
                if k in r["ins_spin"] and lab in det[f"{r['cycle']}__{how}__{snd}"]:
                    det_n += 1
                    gated += not r["ins_spin"][k]
        miss[how] = dict(감지수=det_n, 거름으로놓침=gated, 놓침률=round(gated / det_n, 4) if det_n else None)
    res["놓침"] = miss
    g0 = fa_before >= 3
    g1 = g0 and fa_after <= fa_before * 0.5
    g2 = all(v["놓침률"] is not None and v["놓침률"] <= 0.05 for v in miss.values())
    res["판단"] = dict(G0_오경보충분=g0, G1=g1, G2=g2)
    res["결론"] = "CE 탈수 거름 채택 권고" if (g1 and g2) else "45초 시연은 representative 결과만 사용"
    json.dump(res, open(os.path.join(HERE, "rep26_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALLDONE")
