"""
[프로토콜 25 — 결과 보기 전 고정] 시연 음원을 '실제 세탁 녹음 + 이상음'으로 바꿀 수 있는지 (로컬 실험)
- 질문: 아두이노 버튼은 그대로 두고, 분석 입력을 '실제 세탁 녹음의 처음~그 단계 지점 + 마지막 50초에 이상음'으로 바꾸면
  (1) CE가 그 단계를 맞히는가 (2) 조용민 님 representative_joint_v1이 5종 이상음을 여전히 잡는가.
- 녹음: LARCO 정상 회차 중 새 기종(KUBO-1, KUNFT)만 — CE는 그 기종을 뺀 가중치(A_<기종>)로 돌려 '처음 보는 세탁기'.
  representative 학습에 쓰인 becken 3회차는 애초에 새 기종이 아님. 기종별 최대 10회차(시드 25000, 이름순 정렬 후 무작위).
- 삽입 지점: 단계 s ∈ {wash, rinse, spin}(7단계 코드 2, 3, 5)마다, 정답 초 단위 단계로 10초 창 5개의 다수 단계가 모두 s인
  50초 구간 [t−50, t) (t는 10의 배수, t ≥ 120) 중 하나를 무작위(시드 25000+회차번호*10+s)로 고름. 없으면 그 단계는 건너뜀.
- 이상음: washer-simulator/public/audio의 50초 시연 합성음 5종(coin, impact, rattle, squeak, water). 16kHz.
- 섞는 방식(마지막 50초)
  none     : 실제 녹음 그대로 (CE 기준선, 이상음 없음)
  splice   : 마지막 50초를 시연 합성음으로 통째로 교체 (지금 시연이 재생하는 소리 그대로)
  overlay0 : 실제 녹음 + 합성음(합성음 RMS를 그 구간 녹음 RMS와 같게)
  overlay6 : 실제 녹음 + 합성음(+6dB)
  섞은 뒤 마지막 50초 최대값이 0.99를 넘으면 그 50초만 줄임.
- CE: 서버 모듈 smartcare_server/ce_stage.py. 처음~t−50초를 10초씩 넣은 세션을 복제해 마지막 50초를 넣음.
  마지막 50초의 초 단위 단계(확정 전 창은 임시 결과 그대로)의 다수 단계를 예측으로 봄.
  지표 CE7 = 예측 단계 == s (wash/rinse/spin 구분), CE4 = 4종(급수·세탁·불림·탈수; 세탁=가열·세탁·헹굼) 기준 일치.
- 이상음 판정: 실행 중인 8034 /api/analyze(같은 모델 묶음)에 마지막 50초만 보냄. representative는 10초 창마다 독립 판정이라
  앞부분 녹음은 결과에 영향이 없음. 성공 = 그 소리를 단독으로 넣었을 때 통과한 종류(목표)가 passed.
  다른 종류가 함께 통과한 경우는 따로 셈.
- 판단(각 섞는 방식별)
  C1: CE7 정확도(회차 부트스트랩 2000회) 평균 ≥ 0.80 이고 95% CI 하한 ≥ 0.70
  C2: 5종 모두 목표 감지율 ≥ 0.90
  C1과 C2를 모두 만족하는 방식이 하나라도 있으면 '실제 녹음 시연으로 전환 가능', 없으면 '8034 단계 표시 제외 권고'.
- 한계: LARCO는 LG 세탁기가 아니고 녹음 마이크·위치가 시연 환경과 다름. 합성음에는 이미 배경이 섞여 있음(overlay는 배경 이중).
  참고음 재사용 시연음이라 이상음 일반화 평가가 아님.
"""
import copy
import glob
import io
import json
import os
import sys
import urllib.request
import wave
from multiprocessing import Pool

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gate2 as G2  # noqa: E402
import rep_eval as R  # noqa: E402
import rep_veto as V  # noqa: E402
import stage_cmp as SC  # noqa: E402

OUT = os.path.join(HERE, "rep25")
ASSET = os.path.join(HERE, "ce_assets")
AUDIO = os.path.join(os.environ["USERPROFILE"], "Desktop", "LG-SmartCareAI-chat", "washer-simulator", "public", "audio")
SOUNDS = {"coin": "metal_samsung_plus24_50s.wav", "impact": "unbalance_bosch_plus24_50s.wav",
          "rattle": "rattle_lg_plus24_50s.wav", "squeak": "squeak_plus24_50s.wav", "water": "water_plus24_50s.wav"}
STAGES = {"wash": 2, "rinse": 3, "spin": 5}
CODE = {s: i for i, s in enumerate(["inlet", "heat", "wash", "rinse", "drain", "spin", "pause"])}
MIXES = ("none", "splice", "overlay0", "overlay6")
SR = 16000
_m = {}


def model(fold):
    if fold not in _m:
        import torch
        torch.set_num_threads(1)
        sys.path.insert(0, R.SRV)
        from ce_stage import CEStage
        _m[fold] = CEStage(os.path.join(ASSET, fold))
    return _m[fold]


def clips():
    out = {}
    for k, f in SOUNDS.items():
        y, sr = sf.read(os.path.join(AUDIO, f), dtype="float32")
        assert sr == SR and len(y) == 50 * SR, (f, sr, len(y))
        out[k] = y if y.ndim == 1 else y.mean(1)
    return out


def rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-9)


def mix(block, clip, how):
    if how == "none":
        out = block.copy()
    elif how == "splice":
        out = clip.copy()
    else:
        db = 0 if how == "overlay0" else 6
        out = block + clip * (rms(block) / rms(clip)) * 10 ** (db / 20)
    peak = float(np.abs(out).max())
    return out * (0.99 / peak) if peak > 0.99 else out


def pick(gt, s, seed):
    n = len(gt) // 10
    maj = np.array([np.bincount(gt[k * 10:(k + 1) * 10], minlength=7).argmax() for k in range(n)])
    ends = [e * 10 for e in range(12, n + 1) if np.all(maj[e - 5:e] == s)]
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
    y = torchaudio.functional.resample(torch.from_numpy(y), sr, SR).numpy()
    m = model("A_" + V.machine(cid))
    C = clips()
    rec = {"cycle": cid, "machine": V.machine(cid), "points": []}
    for name, s in STAGES.items():
        t = pick(gt, s, 25000 + idx * 10 + s)
        if t is None or t * SR > len(y):
            continue
        sess = m.session()
        pre = y[:(t - 50) * SR]
        for a in range(0, len(pre), 600 * SR):
            sess.push(R.q16(pre[a:a + 600 * SR]))
        block = y[(t - 50) * SR:t * SR]
        point = {"stage": name, "t": t, "ce": {}, "blocks": {}}
        for how in MIXES:
            for snd in (["-"] if how == "none" else list(SOUNDS)):
                last = R.q16(mix(block, C[snd] if snd != "-" else None, how)) if how != "none" else R.q16(block)
                ss = copy.deepcopy(sess, memo={id(m): m})
                got = {}
                for b in range(5):
                    for w in ss.push(last[b * 10 * SR:(b + 1) * 10 * SR]):
                        got[w["start_s"]] = w
                for k in ss.pending:
                    got.setdefault(k, ss._window(k))
                secs = [CODE[x] for k in range(t - 50, t, 10) for x in got[k]["seconds"]]
                pred = int(np.bincount(secs, minlength=7).argmax())
                point["ce"][f"{how}|{snd}"] = pred
                if how != "none":
                    np.save(os.path.join(OUT, "wav", f"{cid}__{name}__{how}__{snd}.npy"), last)
        rec["points"].append(point)
    json.dump(rec, open(o, "w"))
    return cid


def wav_bytes(pcm16):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.rint(np.asarray(pcm16, np.float64) * 32768).astype(np.int16).tobytes())
    return b.getvalue()


def analyze(pcm16):
    import time
    import urllib.error
    for k in range(20):
        req = urllib.request.Request("http://127.0.0.1:8034/api/analyze", data=wav_bytes(pcm16),
                                     headers={"Content-Type": "audio/wav"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.load(r)
            return [x["label"] for x in d["decisions"] if x["passed"]]
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(1 + k)
    raise RuntimeError("8034 busy")


def boot(a):
    a = np.asarray(a, float)
    bs = [a[np.random.RandomState(i).randint(0, len(a), len(a))].mean() for i in range(2000)]
    return [round(float(a.mean()), 4), [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]]


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "wav"), exist_ok=True)
    feats = {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(HERE, "feats", "*.npz"))}
    normal = sorted(c for c in feats if "flt" not in c and c not in R.TRAIN_CYCLES)
    paths = {os.path.basename(a)[:-5]: a for a in glob.glob(os.path.join(G2.B, "audio", "washing_machine", "*", "*", "*.flac"))}
    chosen = []
    for dev in ("KUBO-1", "KUNFT"):
        cs = [c for c in normal if V.machine(c) == dev and os.path.exists(os.path.join(HERE, "pred13", f"A_{c}.npz"))]
        rs = np.random.RandomState(25000)
        chosen += sorted(rs.choice(cs, min(10, len(cs)), replace=False).tolist())
    print("회차", len(chosen), flush=True)
    with Pool(6) as p:
        for k, _ in enumerate(p.imap_unordered(job, [(i, c, paths[c]) for i, c in enumerate(chosen)]), 1):
            print("CE", k, len(chosen), flush=True)
    C = clips()
    target = {}
    for k, y in C.items():
        passed = analyze(R.q16(y))
        target[k] = passed[0] if len(passed) == 1 else None
    print("단독 목표", target, flush=True)
    det_path = os.path.join(OUT, "det.json")
    det = json.load(open(det_path)) if os.path.exists(det_path) else {}
    recs = [json.load(open(os.path.join(OUT, c + ".json"))) for c in chosen]
    for r in recs:
        for p in r["points"]:
            for how in MIXES[1:]:
                for snd in SOUNDS:
                    key = f"{r['cycle']}__{p['stage']}__{how}__{snd}"
                    if key not in det:
                        det[key] = analyze(np.load(os.path.join(OUT, "wav", key + ".npy")))
        json.dump(det, open(det_path, "w"))
        print("판정", r["cycle"], flush=True)
    res = {"회차수": len(recs), "삽입지점수": sum(len(r["points"]) for r in recs), "단독목표": target}
    m4 = lambda c: SC.MAP.get(c, -1)  # noqa: E731
    ok = {}
    for how in MIXES:
        snds = ["-"] if how == "none" else list(SOUNDS)
        per_cycle7, per_cycle4, by_stage = [], [], {s: [] for s in STAGES}
        for r in recs:
            a7, a4 = [], []
            for p in r["points"]:
                for snd in snds:
                    pred = p["ce"][f"{how}|{snd}"]
                    a7.append(pred == STAGES[p["stage"]])
                    a4.append(m4(pred) == m4(STAGES[p["stage"]]))
                    by_stage[p["stage"]].append(pred == STAGES[p["stage"]])
            if a7:
                per_cycle7.append(np.mean(a7))
                per_cycle4.append(np.mean(a4))
        res[f"CE|{how}"] = dict(CE7=boot(per_cycle7), CE4=boot(per_cycle4),
                                단계별CE7={s: round(float(np.mean(v)), 4) for s, v in by_stage.items() if v})
        if how == "none":
            continue
        rate, extra = {}, {}
        for snd in SOUNDS:
            hits = [det[f"{r['cycle']}__{p['stage']}__{how}__{snd}"] for r in recs for p in r["points"]]
            rate[snd] = round(float(np.mean([target[snd] in h for h in hits])), 4) if target[snd] else None
            extra[snd] = round(float(np.mean([any(x != target[snd] for x in h) for h in hits])), 4)
        res[f"감지|{how}"] = dict(목표감지율=rate, 다른종류동시통과=extra)
        c1 = res[f"CE|{how}"]["CE7"][0] >= 0.80 and res[f"CE|{how}"]["CE7"][1][0] >= 0.70
        c2 = all(v is not None and v >= 0.90 for v in rate.values())
        ok[how] = dict(C1=bool(c1), C2=bool(c2))
    res["판단"] = ok
    res["결론"] = ("실제 녹음 시연으로 전환 가능: " + ", ".join(h for h, v in ok.items() if v["C1"] and v["C2"])
                 if any(v["C1"] and v["C2"] for v in ok.values()) else "8034 단계 표시 제외 권고")
    json.dump(res, open(os.path.join(HERE, "rep25_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALLDONE")
