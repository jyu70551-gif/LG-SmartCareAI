"""
[프로토콜 23 — 결과 보기 전 고정] 용민 님 acoustic_lr(서버 stage.joblib) vs 내 CE(실시간 10초 지연, 평가 A 예측) 비교
- acoustic_lr 학습 자료: 중국 세탁기 데이터셋(용민 님 고신뢰도 10개). LARCO는 학습에 안 쓰임 → 3기종 모두 처음 보는 세탁기.
  CE는 평가 A(기종 빼기) 예측이라 역시 그 기종을 본 적 없음. 회차 = 프로토콜 17과 같은 정상 156회(학습 3회 제외).
- acoustic_lr 실행: 서버와 같은 acoustic_vectors(ev.det, 10초 파형) → predict_sequence.
  연속 모드 = 회차 전체를 한 번에(과거 5창 이력 사용, LR 설계대로) / 서버 모드 = 50초 요청마다 이력 없이 새로 시작(현재 runtime 그대로).
- 정답: pred13의 gt(센서 단계, 30초 이하 정지는 앞 단계에 붙임). 10초 창 정답 = 창 안 최다 단계.
  4종 대응: 급수(0)→inlet / 가열·세탁·헹굼(1,2,3)→wash / 정지(6)→soak / 탈수(5)→spin / 배수(4)→대응 없음(4종 정확도에서 제외, 따로 보고).
  CE 창 예측 = 창 안 CE-lag10 최다값을 같은 표로 대응(CE의 배수 예측은 오답).
- A. 단계 정확도(주 지표 = 새 기종 탈수 F1, 회차 부트스트랩 CE−LR 차이). 보고: 4종 정확도·macro-F1, 급수 F1, 혼동표. 판정 없음(측정).
- B. 거름 대체: 기준 = 베어링 제외 대표모델(선택지 B). 덜덜 진동(rattle_buzz) 표를
  H2 = CE 큰 기간이 헹굼·최종탈수(±10초)일 때만 인정  vs  LRspin = acoustic_lr이 그 창 또는 앞뒤 창에서 spin일 때만 인정.
  (LRspin은 연속 모드·서버 모드 둘 다.) 다른 종류는 둘 다 H2 규칙 그대로(급수음 규칙 없음, 쏠림·동전·마찰 안 거름).
  오경보 F3 = 최종 경보 난 정상 회차 비율. 재현율 = 실제 LG 덜덜 참고음(WM_noise9) 50초 반복을 센서 탈수 비율 80% 이상
  연속 5창에 0/±6dB 삽입(시드 14000+회차번호), 삽입 구간 판정 시점 중 rattle_buzz 3/5 통과. LR은 섞은 소리로 다시 단계를 냄.
  (H2의 CE는 원 녹음 기준 — 기존 프로토콜과 같은 한계.)
- B 판단(새 기종, 0dB): LRspin(서버 모드) − H2 의 재현율 차이 CI 하한 > −0.05 이고 F3 차이 CI 상한 < +0.05 이면
  'acoustic_lr로 H2를 대체 가능'.
"""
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
import rep_eval as R  # noqa: E402
import rep_veto as V  # noqa: E402

G2.H_ALLOWED = V.H2
OUT = os.path.join(HERE, "rep23")
REF = os.path.join(os.environ["USERPROFILE"], "Downloads", "WM_noise9_spinnoiseduldul.mp3")
REF_SHA = "1cfb725ff60d8c1fd7f85bdc9c376a9192b1cf3edf213154a3428b8894601088"
LEVELS = [-6, 0, 6]
MAP = {0: 0, 1: 1, 2: 1, 3: 1, 6: 2, 5: 3, 4: -1}  # → inlet wash soak spin / -1 배수
N4 = ["inlet", "wash", "soak", "spin"]


def lr_probs(waves, mode):
    """waves: (n,160000) float32. mode cont = 전체 연속, srv = 5창 블록마다 새로 시작."""
    import torch
    from acoustic_lr_stage import acoustic_vectors, predict_sequence
    ev = R.model()["ev"]
    vs = []
    with torch.inference_mode():
        for a in range(0, len(waves), 24):
            vs.append(acoustic_vectors(ev.det, torch.tensor(np.asarray(waves[a:a + 24], np.float32))))
    v = np.concatenate(vs)
    if mode == "cont":
        return predict_sequence(ev.stage, v)[0]
    return np.concatenate([predict_sequence(ev.stage, v[a:a + 5])[0] for a in range(0, len(v), 5)])


def job(args):
    cid, path, gt, seed = args
    o = os.path.join(OUT, cid + ".json")
    if os.path.exists(o):
        return cid
    import torch
    import torchaudio
    sys.path.insert(0, R.SRV)
    from audio_model_utils import reference_wave, repeat_to_length, sha
    assert sha(REF) == REF_SHA
    rep50 = repeat_to_length(reference_wave(REF), 50 * 16000)[0]
    rng = np.random.default_rng(seed)
    waves = []
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        n = f.frames // (10 * sr)
        for k in range(n):
            y = f.read(10 * sr, dtype="float32")
            if y.ndim == 2:
                y = y.mean(1)
            waves.append(R.q16(torchaudio.functional.resample(torch.from_numpy(y), sr, 16000).numpy()[:160000]))
    waves = np.stack(waves)
    res = dict(windows=n, cont=lr_probs(waves, "cont").tolist(), srv=lr_probs(waves, "srv").tolist(), P=[])
    m = min(n, len(gt) // 10)
    spin = np.array([(gt[k * 10:(k + 1) * 10] == 5).mean() >= 0.8 for k in range(m)])
    runs = [k for k in range(m - 4) if spin[k:k + 5].all()]
    if runs:
        k0 = int(rng.choice(runs))
        bg = waves[k0:k0 + 5].reshape(-1).astype(np.float64)
        for lv in LEVELS:
            sc = np.sqrt(np.mean(bg ** 2) + 1e-12) / np.sqrt(np.mean(rep50 ** 2) + 1e-12) * 10 ** (lv / 20)
            mix = bg + rep50 * sc
            mix *= min(1.0, 0.95 / max(np.abs(mix).max(), 1e-6))
            w5 = np.stack([R.q16(mix[i * 160000:(i + 1) * 160000]) for i in range(5)])
            labels, _ = V.feats(list(w5))
            mixed = waves.copy()
            mixed[k0:k0 + 5] = w5
            res["P"].append(dict(k0=k0, level=lv, labels=labels,
                                 cont=lr_probs(mixed, "cont")[max(0, k0 - 1):k0 + 6].tolist(),
                                 srv=lr_probs(mixed, "srv")[max(0, k0 - 1):k0 + 6].tolist()))
    json.dump(res, open(o, "w"))
    return cid


def win_major(y, n):
    out = []
    for k in range(n):
        s = y[k * 10:(k + 1) * 10]
        out.append(int(np.bincount(s, minlength=7).argmax()) if len(s) else -9)
    return np.array(out)


def f1(t, p, c):
    tp = np.sum((t == c) & (p == c))
    d = np.sum(t == c) + np.sum(p == c)
    return 2 * tp / d if d else np.nan


def keep_lr(lab, k, spin_win):
    if lab != "rattle_buzz":
        return True
    return bool(spin_win[max(0, k - 1):k + 2].any())


def votes(labels, ctx, rule, spin_win=None):
    v = []
    for k, l in enumerate(labels):
        l = "normal" if l == "bearing_wear" else l
        if l not in R.ABN:
            v.append(set())
            continue
        if rule == "H2" or l != "rattle_buzz":
            ok = G2.keep(l, k * 10, k * 10 + 10, "H", *ctx)
        else:
            ok = keep_lr(l, k, spin_win)
        v.append({l} if ok else set())
    return v


def boot(a):
    a = np.asarray(a, float)
    bs = [a[np.random.RandomState(i).randint(0, len(a), len(a))].mean() for i in range(2000)]
    return [round(float(a.mean()), 4), [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    feats = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(HERE, "feats", "*.npz"))}
    normal_all = sorted(c for c in feats if "flt" not in c)
    normal = [c for c in normal_all if c not in R.TRAIN_CYCLES]
    paths = {os.path.basename(a)[:-5]: a for a in glob.glob(os.path.join(G2.B, "audio", "washing_machine", "*", "*", "*.flac"))}
    ctx = {}
    for c in normal:
        z = np.load(os.path.join(HERE, "pred13", f"A_{c}.npz"))
        ce = z["CE-lag10"].astype(int)
        ctx[c] = (z["gt"].astype(int), ce, G2.period(ce))
    jobs = [(c, paths[c], ctx[c][0], 14000 + normal_all.index(c)) for c in normal]
    with Pool(7) as p:
        for k, _ in enumerate(p.imap_unordered(job, jobs), 1):
            if k % 20 == 0:
                print("회차", k, len(jobs), flush=True)
    R.model()["ev"].verify_unchanged()
    D = {c: json.load(open(os.path.join(OUT, c + ".json"))) for c in normal}
    C = {c: np.load(os.path.join(V.OUTD, "cyc", c + ".npz")) for c in normal}
    res = {}
    # ---- A. 단계 정확도 ----
    for gn, devs in (("새기종", ("KUBO-1", "KUNFT")), ("becken", ("becken",))):
        cs = [c for c in normal if V.machine(c) in devs]
        per = {nm: [] for nm in ("CE", "LR연속", "LR서버")}
        T, P = [], {nm: [] for nm in per}
        for c in cs:
            gt, ce, _ = ctx[c]
            n = min(D[c]["windows"], len(gt) // 10, len(ce) // 10)
            t = np.array([MAP[x] for x in win_major(gt, n)])
            preds = {"CE": np.array([MAP[x] for x in win_major(ce, n)]),
                     "LR연속": np.array(D[c]["cont"])[:n].argmax(1), "LR서버": np.array(D[c]["srv"])[:n].argmax(1)}
            m = t >= 0
            T.append(t[m])
            for nm, pr in preds.items():
                P[nm].append(pr[m])
                per[nm].append((f1(t[m], pr[m], 3), np.mean(t[m] == pr[m])))
        T = np.concatenate(T)
        for nm in per:
            pr = np.concatenate(P[nm])
            cm = np.zeros((4, 4), int)
            for a, b in zip(T, pr):
                if b >= 0:
                    cm[a, b] += 1
            res[f"A|{gn}|{nm}"] = dict(창수=int(len(T)), 정확도4=round(float(np.mean(T == pr)), 4),
                                       macroF1=round(float(np.nanmean([f1(T, pr, k) for k in range(4)])), 4),
                                       **{f"F1_{N4[k]}": round(float(f1(T, pr, k)), 4) for k in range(4)},
                                       혼동표_행정답_열예측=cm.tolist())
        for nm in ("LR연속", "LR서버"):
            a = np.array([x[0] for x in per["CE"]]) - np.array([x[0] for x in per[nm]])
            res[f"A|{gn}|탈수F1 CE−{nm}"] = boot(a[np.isfinite(a)])
    # ---- B. 거름 대체 ----
    rules = ("H2", "LR연속", "LR서버")
    for gn, devs in (("새기종", ("KUBO-1", "KUNFT")), ("becken", ("becken",))):
        cs = [c for c in normal if V.machine(c) in devs]
        F3 = {r: [] for r in rules}
        REC = {(r, lv): [] for r in rules for lv in LEVELS}
        for c in cs:
            lab = list(C[c]["labels"])
            sw = {"LR연속": np.array(D[c]["cont"]).argmax(1) == 3, "LR서버": np.array(D[c]["srv"]).argmax(1) == 3}
            for r in rules:
                F3[r].append(R.fa_metrics(votes(lab, ctx[c], r, sw.get(r)))[2])
            for x in D[c]["P"]:
                k0 = x["k0"]
                lab2 = list(lab)
                lab2[k0:k0 + 5] = x["labels"]
                for r in rules:
                    s2 = None
                    if r != "H2":
                        s2 = sw[r].copy()
                        key = "cont" if r == "LR연속" else "srv"
                        s2[max(0, k0 - 1):k0 + 6] = np.array(x[key]).argmax(1) == 3
                    v = votes(lab2, ctx[c], r, s2)
                    dps = range(max(4, k0), min(len(lab2), k0 + 9))
                    REC[(r, x["level"])].append((c, any("rattle_buzz" in R.passes(v, d) for d in dps)))
        for r in rules:
            res[f"B|{gn}|{r}"] = dict(경보난정상회차=round(float(np.mean(F3[r])), 4),
                                      **{f"덜덜재현율{lv:+d}dB": round(float(np.mean([h for _, h in REC[(r, lv)]])), 4) for lv in LEVELS},
                                      삽입회차=len(REC[(r, 0)]))
        for r in ("LR연속", "LR서버"):
            res[f"B|{gn}|F3 {r}−H2"] = boot(np.array(F3[r], float) - np.array(F3["H2"], float))
            a = np.array([h for _, h in REC[(r, 0)]], float) - np.array([h for _, h in REC[("H2", 0)]], float)
            res[f"B|{gn}|재현율0dB {r}−H2"] = boot(a)
    f3 = res["B|새기종|F3 LR서버−H2"][1][1]
    rc = res["B|새기종|재현율0dB LR서버−H2"][1][0]
    res["판단_LR서버로_H2대체가능"] = bool(rc > -0.05 and f3 < 0.05)
    json.dump(res, open(os.path.join(HERE, "rep23_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("ALLDONE")
