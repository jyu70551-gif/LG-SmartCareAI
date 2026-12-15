"""현재 모델(best.pt)의 급수/탈수/탈수+급수동작 판정 측정. 모델·서버 코드는 수정하지 않는다."""
import collections
import csv
import glob
import json
import os
import random
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

sys.path.insert(0, os.environ.get("SMARTCARE_SERVER", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "smartcare_server")))
from detector import CLASSES, Detector  # noqa: E402

ROOT = os.path.join(os.environ["USERPROFILE"], "Desktop", "3rd Project", "LG_audio_data", "10초_라벨링_결과")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
OUT = sys.argv[2]
rng = random.Random(0)
det = Detector()


def load10(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != 16000:
        y = torchaudio.functional.resample(torch.from_numpy(y), sr, 16000).numpy()
    y = y[:160000]
    if len(y) < 160000:
        y = np.pad(y, (0, 160000 - len(y)))
    return y


def pcm(y):
    return (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()


def run(y):
    return det.detect(pcm(y))


def pick(stage):
    fs = sorted(glob.glob(os.path.join(ROOT, "10초_클립", "신뢰도_높음", stage, "*.mp3")))
    # 녹음 파일(접두사)별로 고르게
    by = collections.defaultdict(list)
    for f in fs:
        by[os.path.basename(f).rsplit("_", 1)[0]].append(f)
    out = []
    keys = sorted(by)
    i = 0
    while len(out) < N and any(by.values()):
        k = keys[i % len(keys)]
        if by[k]:
            out.append(by[k].pop(rng.randrange(len(by[k]))))
        i += 1
    return out


def summarize(name, results):
    n = len(results)
    cls = collections.Counter()
    anyab = 0
    for ev in results:
        labs = {e["label"] for e in ev if not e["normal"]}
        anyab += bool(labs)
        for l in labs:
            cls[l] += 1
    row = {"set": name, "n": n, "any_abnormal": round(anyab / n, 3)}
    for c in CLASSES:
        row[c] = round(cls[c] / n, 3)
    return row


rows = []
# A, B: 정상 클립
data = {}
for stage in ["급수", "탈수"]:
    fs = pick(stage)
    data[stage] = [load10(f) for f in fs]
    rows.append(summarize(f"정상_{stage}", [run(y) for y in data[stage]]))
    print("done", stage, len(fs), flush=True)

# C: 탈수 클립 + 급수 소리 4초(3~7초 구간) 혼합. 급수 소리는 급수 단계 클립에서, 탈수 소리와 비슷한 크기로.
Cres = []
for k, spin in enumerate(data["탈수"]):
    wat = data["급수"][(k * 7) % len(data["급수"])]
    seg = wat[: 4 * 16000].copy()
    # 급수 구간 양끝 0.2초 페이드
    f = np.ones_like(seg)
    r = int(0.2 * 16000)
    f[:r] = np.linspace(0, 1, r)
    f[-r:] = np.linspace(1, 0, r)
    # 급수 소리의 RMS를 탈수 클립 RMS의 0.5배로 (임의 가정, 보고서에 명시)
    g = 0.5 * np.sqrt((spin**2).mean() + 1e-12) / np.sqrt((seg**2).mean() + 1e-12)
    mix = spin.copy()
    mix[3 * 16000 : 7 * 16000] += g * seg * f
    Cres.append(run(np.clip(mix, -1, 1)))
rows.append(summarize("탈수+급수동작(혼합, 임시)", Cres))
print("done C", flush=True)

# 합성 이상음 테스트 클립(v3): stage별 클래스별 검출률 (같은 모델 sanity)
with open(os.path.join(ROOT, "SED_합성데이터셋_v3", "meta", "clips_test.csv"), encoding="utf-8-sig") as fh:
    clips = list(csv.DictReader(fh))
bystage = collections.defaultdict(list)
for c in clips:
    bystage[c["stage"]].append(c)
fault_rows = []
for stage, cs in bystage.items():
    cs = cs[:N]
    per = collections.defaultdict(lambda: [0, 0])
    for c in cs:
        y = load10(os.path.join(ROOT, "SED_합성데이터셋_v3", "audio", "test", c["filename"]))
        labs = {e["label"] for e in run(y)}
        for t in c["types"].split(","):
            t = t.strip()
            if not t:
                continue
            per[t][1] += 1
            per[t][0] += t in labs
    fault_rows.append({"stage": stage, "n": len(cs), "recall": {t: f"{a}/{b}" for t, (a, b) in per.items()}})
    print("done fault", stage, flush=True)

json.dump({"N": N, "rows": rows, "fault_by_stage": fault_rows}, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(rows, ensure_ascii=False, indent=1))
print(json.dumps(fault_rows, ensure_ascii=False, indent=1))
