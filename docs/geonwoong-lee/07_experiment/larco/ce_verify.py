"""
[프로토콜 24 — 결과 보기 전 고정] 서버 모듈 smartcare_server/ce_stage.py 검증 (acoustic_lr 교체 판단)
- 모델: ce_export.py의 기종 빼기 가중치(A_<기종>)를 서버 모듈 형식으로 불러, 그 기종 회차에만 적용(처음 보는 세탁기).
  학습 코드·설정은 프로토콜 13과 같고 스레드 수만 다름(가중치가 소수점 단위로 다를 수 있음).
- 입력: 프로토콜 23과 같은 정상 156회, 원본(11,025Hz) → 16kHz PCM16(서버 입력) → 서버 모듈이 다시 11,025Hz로 변환해 특징 계산.
- V1 구현 일치: 같은 회차를 10초씩 넣은 결과와 한 번에 넣은 결과의 확정 창 단계가 100% 같아야 함(새 기종 20회).
- V2 전체 세탁 입력(10초씩 스트리밍, 확정 창 = 10초 지연): 초 단위 단계로 동작 정확도·큰 기간 정확도(기존 지표 함수와 같은 정의)와
  프로토콜 23 방식 10초 창 4종 정확도·탈수 F1. pred13 CE-lag10(실험 코드 결과)과 같은 회차로 비교.
  조건: 새 기종 큰 기간 정확도 (서버 − pred13) 회차 부트스트랩 CI 하한 > −0.02.
- V3 한 파일(50초) 모드(mid_cycle=True, 서버 시연 경로): 회차를 0초부터 50초 블록으로 나눠 블록마다 새 세션.
  블록 5창 모두 평가(마지막 창은 임시 결과 그대로). 프로토콜 23의 acoustic_lr 서버 방식(같은 블록 경계)과 비교.
  조건: 새 기종 탈수 F1 (CE − LR) CI 하한 > 0.
- 채택(서버의 acoustic_lr 표시를 CE로 교체): V1 100% · V2 조건 · V3 조건 모두 만족.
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
import seg_larco as L  # noqa: E402
import seg_larco_adapt as A  # noqa: E402
import seg_larco_aug2 as GA  # noqa: E402
import stage_cmp as SC  # noqa: E402

OUT = os.path.join(HERE, "rep24")
ASSET = os.path.join(HERE, "ce_assets")
CODE = {s: i for i, s in enumerate(["inlet", "heat", "wash", "rinse", "drain", "spin", "pause"])}
_m = {}


def model(fold):
    if fold not in _m:
        import torch
        torch.set_num_threads(1)
        sys.path.insert(0, R.SRV)
        from ce_stage import CEStage
        _m[fold] = CEStage(os.path.join(ASSET, fold))
    return _m[fold]


def seconds(ws):
    return np.array([CODE[s] for w in ws for s in w["seconds"]])


def job(args):
    cid, path, check = args
    o = os.path.join(OUT, cid + ".npz")
    if os.path.exists(o):
        return cid
    import torch
    import torchaudio
    m = model("A_" + V.machine(cid))
    waves = []
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        n = f.frames // (10 * sr)
        for k in range(n):
            y = f.read(10 * sr, dtype="float32")
            if y.ndim == 2:
                y = y.mean(1)
            waves.append(R.q16(torchaudio.functional.resample(torch.from_numpy(y), sr, 16000).numpy()[:160000]))
    s = m.session()
    fin = {}
    for w in waves:
        for r in s.push(w):
            if r["final"]:
                fin[r["start_s"]] = r
    last = {x: s._window(x) for x in s.pending}
    ws = [fin.get(k * 10) or last[k * 10] for k in range(n)]
    stream = seconds(ws)
    same = -1.0
    if check:
        s2 = m.session()
        allr = {r["start_s"]: r for r in s2.push(np.concatenate(waves))}
        b = seconds([allr[k * 10] for k in range(n)])
        fk = [k for k in range(n) if (k * 10) in fin]
        same = float(np.mean([stream[k * 10:(k + 1) * 10].tolist() == b[k * 10:(k + 1) * 10].tolist() for k in fk]))
    clip = []
    for a in range(0, n, 5):
        rs = m.session(mid_cycle=True).push(np.concatenate(waves[a:a + 5]))
        clip.append(seconds(rs))
    np.savez_compressed(o, stream=stream.astype(np.int8), clip=np.concatenate(clip).astype(np.int8), same=same)
    return cid


def boot(a):
    a = np.asarray(a, float)
    bs = [a[np.random.RandomState(i).randint(0, len(a), len(a))].mean() for i in range(2000)]
    return [round(float(a.mean()), 4), [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]


def win4(y, n):
    return np.array([SC.MAP[x] for x in SC.win_major(y, n)])


if __name__ == "__main__":
    import torch
    os.makedirs(OUT, exist_ok=True)
    # 서버 모듈 형식 자산 만들기
    for f in glob.glob(os.path.join(HERE, "ce_models", "A_*.pt")):
        d = os.path.join(ASSET, os.path.basename(f)[:-3])
        os.makedirs(d, exist_ok=True)
        b = torch.load(f, weights_only=True)
        keep = {k: b[k] for k in ("CT1", "CU1", "mu", "sd", "typ", "pha", "pi", "pl", "start")}
        torch.save(keep, os.path.join(d, "model.pt"))
        sys.path.insert(0, R.SRV)
        from ce_stage import _sha
        json.dump(dict(weights_sha256=_sha(os.path.join(d, "model.pt"))), open(os.path.join(d, "config.json"), "w"))
    feats = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(HERE, "feats", "*.npz"))}
    normal_all = sorted(c for c in feats if "flt" not in c)
    normal = [c for c in normal_all if c not in R.TRAIN_CYCLES]
    paths = {os.path.basename(a)[:-5]: a for a in glob.glob(os.path.join(G2.B, "audio", "washing_machine", "*", "*", "*.flac"))}
    newm = [c for c in normal if V.machine(c) != "becken"]
    chk = set(newm[::5][:20])
    with Pool(7) as p:
        for k, _ in enumerate(p.imap_unordered(job, [(c, paths[c], c in chk) for c in normal]), 1):
            if k % 20 == 0:
                print("회차", k, len(normal), flush=True)
    res = {}
    Z = {c: np.load(os.path.join(OUT, c + ".npz")) for c in normal}
    res["V1_스트리밍=일괄 비율"] = round(float(np.mean([float(Z[c]["same"]) for c in chk])), 4)
    for gn, devs in (("새기종", ("KUBO-1", "KUNFT")), ("becken", ("becken",))):
        cs = [c for c in normal if V.machine(c) in devs]
        met = {"서버": [], "pred13": []}
        w4 = {"서버": [], "pred13": [], "한파일": [], "LR서버": []}
        T = []
        for c in cs:
            z = np.load(os.path.join(HERE, "pred13", f"A_{c}.npz"))
            gt, ce = z["gt"].astype(int), z["CE-lag10"].astype(int)
            st = Z[c]["stream"].astype(int)
            cl = Z[c]["clip"].astype(int)
            n = min(len(gt), len(st), len(ce)) // 10 * 10
            met["서버"].append(GA.act_metrics(st[:n], gt[:n]))
            met["pred13"].append(GA.act_metrics(ce[:n], gt[:n]))
            nw = n // 10
            t = win4(gt, nw)
            m = t >= 0
            T.append(t[m])
            lr = np.array(json.load(open(os.path.join(HERE, "rep23", c + ".json")))["srv"])[:nw].argmax(1)
            for nm, pr in (("서버", win4(st, nw)), ("pred13", win4(ce, nw)), ("한파일", win4(cl, nw)), ("LR서버", lr)):
                w4[nm].append((pr[m], SC.f1(t[m], pr[m], 3)))
        for nm in met:
            res[f"V2|{gn}|{nm}"] = dict(동작정확도=round(float(np.mean([x["act_acc"] for x in met[nm]])), 4),
                                        큰기간정확도=round(float(np.mean([x["period_acc"] for x in met[nm]])), 4))
        res[f"V2|{gn}|큰기간 서버−pred13"] = boot([a["period_acc"] - b["period_acc"] for a, b in zip(met["서버"], met["pred13"])])
        TT = np.concatenate(T)
        for nm in w4:
            pr = np.concatenate([x[0] for x in w4[nm]])
            res[f"창4종|{gn}|{nm}"] = dict(정확도4=round(float(np.mean(TT == pr)), 4), 탈수F1=round(float(SC.f1(TT, pr, 3)), 4),
                                         급수F1=round(float(SC.f1(TT, pr, 0)), 4))
        a = np.array([x[1] for x in w4["한파일"]]) - np.array([x[1] for x in w4["LR서버"]])
        res[f"V3|{gn}|탈수F1 한파일CE−LR서버"] = boot(a[np.isfinite(a)])
    res["판단_V1"] = res["V1_스트리밍=일괄 비율"] == 1.0
    res["판단_V2"] = bool(res["V2|새기종|큰기간 서버−pred13"][1][0] > -0.02)
    res["판단_V3"] = bool(res["V3|새기종|탈수F1 한파일CE−LR서버"][1][0] > 0)
    res["채택"] = bool(res["판단_V1"] and res["판단_V2"] and res["판단_V3"])
    json.dump(res, open(os.path.join(HERE, "rep24_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALLDONE")
