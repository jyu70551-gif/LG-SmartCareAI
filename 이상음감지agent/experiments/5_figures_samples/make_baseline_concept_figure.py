"""파형은 매번 다르지만 스펙트럼(주파수별 에너지)은 단계마다 일정하다 — 정상 기준을 세우는 원리 그림.
입력: data/samples_10s/normal (정상기 5개 조건 × 급수/세탁/배수), data/lg_audio 이상음 1개(섞기 예시)
출력: outputs/figures/evidence/E5_baseline_concept.png
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import csv, glob, os
from pathlib import Path
import numpy as np, soundfile as sf, librosa
from scipy.signal import welch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]; SMP = ROOT / "data" / "samples_10s"; SR = 11025
OUT = ROOT / "outputs" / "figures" / "evidence"
rows = [r for r in csv.DictReader(open(SMP / "manifest.csv", encoding="utf-8-sig")) if r["file"].startswith("normal/")]
STAGES = ["급수", "세탁", "배수"]
anom_f = [p for p in glob.glob(str(ROOT / "data" / "lg_audio" / "*.mp3")) if os.path.basename(p).startswith("07_탈수_시_타다닥")][0]
anom, _ = librosa.load(anom_f, sr=SR)

def psd(x):
    f, p = welch(x, SR, nperseg=1024)
    p = 10 * np.log10(p + 1e-14)
    return f, p - np.median(p)  # 녹음 크기(이득) 차이를 빼고 모양만 비교

fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
for j, st in enumerate(STAGES):
    clips = [r for r in rows if r["stage"] == st]
    P = []
    for k, r in enumerate(clips):
        x, _ = sf.read(SMP / r["file"], dtype="float32")
        seg = x[:3 * SR]
        ax[0, j].plot(np.arange(len(seg)) / SR, seg / (np.abs(seg).max() + 1e-9) + 2.2 * k, lw=0.3, color="#2a6fdb")
        f, p = psd(seg); P.append(p)
        ax[1, j].plot(f, p, color="#2a6fdb", lw=0.8, alpha=0.6)
    P = np.array(P); lo, hi = P.min(0), P.max(0)
    ax[1, j].fill_between(f, lo, hi, color="#2a6fdb", alpha=0.12, label="정상 범위 (5개 세탁)")
    # 예시: 첫 클립에 이상음(쇠갈림/타다닥)을 SNR 0 dB로 섞음
    x, _ = sf.read(SMP / clips[0]["file"], dtype="float32"); seg = x[:3 * SR]
    a = np.resize(anom[np.argmax(np.abs(anom)) - SR:][:3 * SR], 3 * SR)
    mix = seg + a * np.sqrt(np.mean(seg ** 2) / (np.mean(a ** 2) + 1e-12))
    f, p = psd(mix)
    ax[1, j].plot(f, p, color="#d1495b", lw=1.6, label="정상 + LG 이상음(탈수 타다닥) 0 dB")
    ax[0, j].set_title(f"{st}: 정상기 5개 세탁의 3초 파형 — 매번 다름", fontsize=10.5, loc="left")
    ax[0, j].set_yticks([]); ax[0, j].set_xlabel("시간 (초)")
    ax[1, j].set_title(f"{st}: 같은 소리의 스펙트럼 모양 — 좁은 범위에 모임", fontsize=10.5, loc="left")
    ax[1, j].set_xscale("log"); ax[1, j].set_xlim(40, SR / 2); ax[1, j].set_xlabel("주파수 (Hz)")
    ax[1, j].grid(alpha=0.25); ax[1, j].legend(fontsize=8, loc="lower left")
ax[1, 0].set_ylabel("상대 에너지 (dB, 중앙값 기준)")
fig.suptitle("E5. 정상 기준은 파형이 아니라 '주파수별 에너지 모양'의 범위로 세운다", fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT / "E5_baseline_concept.png", dpi=130)
print("ok")
