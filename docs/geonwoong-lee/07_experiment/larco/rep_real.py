"""
[프로토콜 21 — 결과 보기 전 고정] 실제 LG 덜덜 진동 녹음으로 프로토콜 20(기기별 평소 소리 비교) 재검증
- 참고음: WM_noise9_spinnoiseduldul.mp3 (용민 님 학습 기록 해시 1cfb725f… 일치, 4.65초). 학습에 쓰인 원본이므로
  '처음 보는 세탁기 배경 위에서 실제 덜덜 소리가 평소 탈수와 구분되는가'를 보는 개발 확인이다.
- 설정은 프로토콜 20 주판정과 동일: 베어링 제외, 거름 H2, 기기별 등록 5회(시드 0), k=5 평균 거리, 등록 LOO 99% 문턱, 덜덜 대표 창에만 적용.
- 넣는 곳: 평가 회차의 센서 정답 탈수(7단계 5) 구간. 시드 = 11000 + 회차번호.
  W(한 창): 탈수 비율 80% 이상인 10초 창 2개 고름, 참고음 1회(4.65초)를 창 안 임의 위치에, 창 RMS 대비 -6/0/+6dB.
     성공 = 그 창 대표가 rattle_buzz이고 H2 통과(+ 기기별 비교에서는 새로움 점수 > 문턱).
  P(지속 50초): 탈수 비율 80% 이상인 연속 5창 1개, 참고음을 50초로 반복(용민 님 repeat_to_length), 구간 RMS 대비 -6/0/+6dB.
     성공 = 삽입 구간에 걸치는 판정 시점 중 rattle_buzz가 3/5 통과.
- 판단(새 기종 = KUBO-1·KUNFT, 0dB, 회차 부트스트랩): 기기별 비교의 P 재현율 차이(self − base) CI 하한 > -0.05 이면
  '실제 덜덜 소리에서는 기기별 비교가 재현율을 지킴'. 오경보는 프로토콜 20 값(재계산 동일)을 그대로 씀.
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gate2 as G2  # noqa: E402
import rep_eval as R  # noqa: E402
import rep_veto as V  # noqa: E402
import rep_self as S  # noqa: E402

G2.H_ALLOWED = V.H2
REF = os.path.join(os.environ["USERPROFILE"], "Downloads", "WM_noise9_spinnoiseduldul.mp3")
REF_SHA = "1cfb725ff60d8c1fd7f85bdc9c376a9192b1cf3edf213154a3428b8894601088"
LEVELS = [-6, 0, 6]
OUT = os.path.join(HERE, "rep21")


def read_win(f, sr, k):
    import torch
    import torchaudio
    f.seek(k * 10 * sr)
    y = f.read(10 * sr, dtype="float32")
    if y.ndim == 2:
        y = y.mean(1)
    return R.q16(torchaudio.functional.resample(torch.from_numpy(y), sr, 16000).numpy()[:160000]).astype(np.float64)


def job(args):
    cid, path, gt, seed = args
    o = os.path.join(OUT, cid + ".json")
    if os.path.exists(o):
        return cid
    sys.path.insert(0, R.SRV)
    from audio_model_utils import reference_wave, repeat_to_length, sha
    assert sha(REF) == REF_SHA
    ref = reference_wave(REF)
    rep50 = repeat_to_length(ref, 50 * 16000)[0]
    rng = np.random.default_rng(seed)
    n = len(gt) // 10
    spin = np.array([(gt[k * 10:(k + 1) * 10] == 5).mean() >= 0.8 for k in range(n)])
    res = dict(W=[], P=[])
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        n = min(n, f.frames // (10 * sr))
        spin = spin[:n]
        cand = np.flatnonzero(spin)
        if len(cand):
            for k in rng.choice(cand, size=min(2, len(cand)), replace=False):
                bg = read_win(f, sr, int(k))
                off = int(rng.integers(0, 160000 - len(ref) + 1))
                for lv in LEVELS:
                    seg = bg[off:off + len(ref)]
                    sc = np.sqrt(np.mean(seg ** 2) + 1e-12) / np.sqrt(np.mean(ref ** 2) + 1e-12) * 10 ** (lv / 20)
                    m = bg.copy()
                    m[off:off + len(ref)] += ref * sc
                    m *= min(1.0, 0.95 / max(np.abs(m).max(), 1e-6))
                    l, z = V.feats([R.q16(m)])
                    res["W"].append(dict(k=int(k), level=lv, label=l[0], z=z[0].tolist()))
        runs = [k for k in range(n - 4) if spin[k:k + 5].all()]
        if runs:
            k0 = int(rng.choice(runs))
            bg = np.concatenate([read_win(f, sr, k) for k in range(k0, k0 + 5)])
            for lv in LEVELS:
                sc = np.sqrt(np.mean(bg ** 2) + 1e-12) / np.sqrt(np.mean(rep50 ** 2) + 1e-12) * 10 ** (lv / 20)
                m = bg + rep50 * sc
                m *= min(1.0, 0.95 / max(np.abs(m).max(), 1e-6))
                l, z = V.feats([R.q16(m[i * 160000:(i + 1) * 160000]) for i in range(5)])
                res["P"].append(dict(k0=k0, level=lv, labels=l, z=z.tolist()))
    json.dump(res, open(o, "w"))
    return cid


def enroll(normal, C, n_enroll=5, q=0.99, seed=0):
    """rep_self.run과 같은 난수 순서·계산으로 기기별 은행·문턱."""
    rng = np.random.RandomState(seed)
    out = {}
    for dev in ("KUBO-1", "KUNFT", "becken"):
        cs = sorted(c for c in normal if V.machine(c) == dev)
        en = list(rng.choice(cs, n_enroll, replace=False))
        Z = {c: C[c]["z"].astype(np.float64) for c in en}
        allz = np.concatenate(list(Z.values()))
        mu, sd = allz.mean(0), allz.std(0) + 1e-6
        loo, loo_abn = [], []
        for c in en:
            b = np.concatenate([(Z[o] - mu) / sd for o in en if o != c])
            s = S.knn_score(b, (Z[c] - mu) / sd)
            loo.append(s)
            loo_abn.append(s[np.isin(C[c]["labels"], list(R.ABN))])
        la = np.concatenate(loo_abn)
        thr = float(np.quantile(la if len(la) >= 20 else np.concatenate(loo), q))
        out[dev] = dict(en=set(en), mu=mu, sd=sd, bank=(allz - mu) / sd, thr=thr)
    return out


if __name__ == "__main__":
    import glob
    os.makedirs(OUT, exist_ok=True)
    normal = sorted(f[:-4] for f in os.listdir(os.path.join(V.OUTD, "cyc")) if f.endswith(".npz"))
    C = {c: np.load(os.path.join(V.OUTD, "cyc", c + ".npz")) for c in normal}
    E = enroll(normal, C)
    paths = {os.path.basename(a)[:-5]: a for a in glob.glob(os.path.join(G2.B, "audio", "washing_machine", "*", "*", "*.flac"))}
    ctx = {}
    for c in normal:
        z = np.load(os.path.join(HERE, "pred13", f"A_{c}.npz"))
        ce = z["CE-lag10"].astype(int)
        ctx[c] = (z["gt"].astype(int), ce, G2.period(ce))
    test = [c for c in normal if c not in E[V.machine(c)]["en"]]
    jobs = [(c, paths[c], ctx[c][0], 11000 + normal.index(c)) for c in test]
    with Pool(7) as p:
        for k, _ in enumerate(p.imap_unordered(job, jobs), 1):
            if k % 20 == 0:
                print("회차", k, len(jobs), flush=True)
    res = {"참고음": os.path.basename(REF), "문턱": {d: round(E[d]["thr"], 3) for d in E}}
    W, P = {}, {}
    for c in test:
        d = json.load(open(os.path.join(OUT, c + ".json")))
        e = E[V.machine(c)]
        for x in d["W"]:
            sc = S.knn_score(e["bank"], (np.array([x["z"]]) - e["mu"]) / e["sd"])[0]
            b = x["label"] == "rattle_buzz" and G2.keep("rattle_buzz", x["k"] * 10, x["k"] * 10 + 10, "H", *ctx[c])
            W.setdefault((x["level"], c), []).append((b, b and sc > e["thr"], x["label"], float(sc)))
        lab0 = ["normal" if l == "bearing_wear" else l for l in C[c]["labels"]]
        for x in d["P"]:
            k0 = x["k0"]
            sc = S.knn_score(e["bank"], (np.array(x["z"]) - e["mu"]) / e["sd"])
            ins = ["normal" if l == "bearing_wear" else l for l in x["labels"]]
            ins_self = [("normal" if (l == "rattle_buzz" and s <= e["thr"]) else l) for l, s in zip(ins, sc)]
            out = []
            for labs in (ins, ins_self):
                lab = list(lab0)
                lab[k0:k0 + 5] = labs
                v = R.votes_rep(lab, "H", ctx[c])
                dps = range(max(4, k0), min(len(lab), k0 + 9))
                out.append(any("rattle_buzz" in R.passes(v, dd) for dd in dps))
            P.setdefault((x["level"], c), []).append((out[0], out[1], x["labels"]))
    for gn, devs in (("새기종", ("KUBO-1", "KUNFT")), ("becken", ("becken",))):
        for lv in LEVELS:
            for nm, M in (("W 한창", W), ("P 지속50초", P)):
                rows = [(c, r) for (l, c), rs in M.items() if l == lv and V.machine(c) in devs for r in rs]
                if not rows:
                    continue
                res[f"{gn}|{nm}|{lv:+d}dB"] = dict(n=len(rows), base=round(float(np.mean([r[0] for _, r in rows])), 3),
                                                  self=round(float(np.mean([r[1] for _, r in rows])), 3))
                if nm == "W 한창":
                    from collections import Counter
                    res[f"{gn}|{nm}|{lv:+d}dB"]["대표분포"] = dict(Counter(r[2] for _, r in rows))
                    res[f"{gn}|{nm}|{lv:+d}dB"]["점수_중앙값"] = round(float(np.median([r[3] for _, r in rows])), 3)
    cs = sorted({c for (l, c) in P if l == 0 and V.machine(c) in ("KUBO-1", "KUNFT")})
    d = np.array([[sum(r[1] for r in P[(0, c)]) - sum(r[0] for r in P[(0, c)]), len(P[(0, c)])] for c in cs], float)
    bs = []
    for i in range(2000):
        ix = np.random.RandomState(i).randint(0, len(d), len(d))
        bs.append(d[ix, 0].sum() / d[ix, 1].sum())
    res["새기종|P 0dB 재현율차(self-base)"] = [round(float(d[:, 0].sum() / d[:, 1].sum()), 4), [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]
    res["판단_실제덜덜에서_재현율유지"] = bool(res["새기종|P 0dB 재현율차(self-base)"][1][0] > -0.05)
    json.dump(res, open(os.path.join(HERE, "rep21_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("ALLDONE")
