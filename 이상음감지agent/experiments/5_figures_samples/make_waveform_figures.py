"""정상기 / 고장기 10초 샘플 파형 그림 (data/samples_10s -> outputs/figures/waveforms).

- 조건마다 1장: 행 = 급수·세탁·배수·탈수 정속(두 기기 모두 있는 최고 rpm), 열 = 정상기 / 고장기.
  같은 행은 y축을 같게 해서 크기 차이가 그대로 보인다(녹음 조건 차이, 고장 근거 아님).
- 탈수 음높이 그림: 같은 rpm 정속 구간의 스펙트럼을 회전 기본주파수 근처로 확대.
  고장과 일관된 차이는 이것(약 1% 낮음) 하나뿐이다.
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "samples_10s"
OUT = ROOT / "outputs" / "figures" / "waveforms"
OUT.mkdir(parents=True, exist_ok=True)

C_NORM, C_FLT = "#2a6fdb", "#d1495b"
STAGES = ["급수", "세탁", "배수"]
NOTE = ("주의: 고장기 녹음 ≠ 고장음. 크기·모양 차이는 급수에도 있어 녹음 조건 차이로 봄. "
        "고장 근거는 탈수 회전음 높이(약 1% 낮음)뿐.")

rows = list(csv.DictReader(open(SRC / "manifest.csv", encoding="utf-8-sig")))
for r in rows:
    r["unit"] = "fault" if r["file"].startswith("fault/") else "normal"
    r["rpm"] = float(r["rpm"]) if r["rpm"] else None


def load(f):
    x, sr = sf.read(SRC / f, dtype="float32")
    return (x.mean(1) if x.ndim > 1 else x), sr


def pick_spin(cond):
    """두 기기 모두 있는 rpm 중 최고 rpm의 정속 클립 한 쌍."""
    sp = {u: [r for r in rows if r["condition"] == cond and r["unit"] == u and r["rpm"]]
          for u in ("normal", "fault")}
    best = None
    for a in sp["normal"]:
        for b in sp["fault"]:
            if abs(a["rpm"] / b["rpm"] - 1) < 0.03:  # 같은 단계(1% 느림 허용)
                if best is None or a["rpm"] > best[0]["rpm"]:
                    best = (a, b)
    return best


def stage_pairs(cond):
    pairs = []
    for st in STAGES:
        a = next((r for r in rows if r["condition"] == cond and r["unit"] == "normal" and r["stage"] == st), None)
        b = next((r for r in rows if r["condition"] == cond and r["unit"] == "fault" and r["stage"] == st), None)
        if a and b:
            pairs.append((st, a, b))
    sp = pick_spin(cond)
    if sp:
        pairs.append((f"탈수 정속 ~{sp[0]['rpm']:.0f} rpm", *sp))
    return pairs


def cond_title(cond):
    prog, temp, kg = cond.split("|")
    return f"{prog} {temp}°C {kg}kg"


def plot_condition(cond, idx):
    pairs = stage_pairs(cond)
    fig, axes = plt.subplots(len(pairs), 2, figsize=(14, 2.3 * len(pairs)), sharex=True)
    for i, (st, a, b) in enumerate(pairs):
        xa, sr = load(a["file"]); xb, _ = load(b["file"])
        lim = 1.05 * max(np.abs(xa).max(), np.abs(xb).max(), 1e-6)
        for j, (x, r, c, lab) in enumerate([(xa, a, C_NORM, "정상기"), (xb, b, C_FLT, "고장기")]):
            ax = axes[i, j]
            t = np.arange(len(x)) / sr
            ax.plot(t, x, color=c, lw=0.4)
            ax.set_ylim(-lim, lim)
            rms = 20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
            extra = f"  {r['rpm']:.1f} rpm" if r["rpm"] else ""
            ax.set_title(f"{lab} · {st}{extra}  (RMS {rms:.1f} dBFS)", fontsize=10, loc="left")
            ax.grid(alpha=0.25)
            if j == 0:
                ax.set_ylabel("진폭")
    for ax in axes[-1]:
        ax.set_xlabel("시간 (초)")
    fig.suptitle(f"[{idx}] {cond_title(cond)} — 정상기(becken) vs 고장기(becken-flt) 10초 파형 (행마다 y축 동일)",
                 fontsize=12, fontweight="bold")
    fig.text(0.5, 0.005, NOTE, ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    name = f"{idx:02d}_waveform_{cond.replace('|', '_')}.png"
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)
    return name, pairs


def spin_pitch_figure(conds):
    """같은 rpm 정속 구간: 회전 기본주파수 근처 스펙트럼 확대."""
    fig, axes = plt.subplots(len(conds), 1, figsize=(11, 2.6 * len(conds)))
    for ax, cond in zip(np.atleast_1d(axes), conds):
        a, b = pick_spin(cond)
        f0 = a["rpm"] / 60
        for r, c, lab in [(a, C_NORM, "정상기"), (b, C_FLT, "고장기")]:
            x, sr = load(r["file"])
            n = 1 << 18  # zero-pad -> 촘촘한 주파수 격자
            X = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
            f = np.fft.rfftfreq(n, 1 / sr)
            m = (f > 0.9 * f0) & (f < 1.1 * f0)
            y = 20 * np.log10(X[m] / X[m].max() + 1e-9)
            ax.plot(f[m], y, color=c, lw=1.2, label=f"{lab}  {r['rpm']:.1f} rpm (= {r['rpm']/60:.2f} Hz)")
            ax.axvline(r["rpm"] / 60, color=c, ls="--", lw=0.8)
        gap = (b["rpm"] / a["rpm"] - 1) * 100
        ax.set_title(f"{cond_title(cond)} · 탈수 정속 회전 기본주파수 (고장기 {gap:+.2f}%)", fontsize=10, loc="left")
        ax.set_ylabel("상대 크기 (dB)")
        ax.set_ylim(-40, 3)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")
    np.atleast_1d(axes)[-1].set_xlabel("주파수 (Hz)")
    fig.suptitle("고장과 일관된 유일한 차이: 탈수 회전음 높이 (파형으로는 안 보임)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "06_spin_pitch_compare.png", dpi=130)
    plt.close(fig)


conds = list(dict.fromkeys(r["condition"] for r in rows))
for i, c in enumerate(conds, 1):
    name, pairs = plot_condition(c, i)
    print(name, "|", ", ".join(p[0] for p in pairs))
spin_pitch_figure(conds)
print("06_spin_pitch_compare.png")
print("->", OUT)


def slowness_summary():
    """manifest의 탈수 정속 클립 전체: 느림 지수(측정 rpm / 단계 목표 rpm) 분포."""
    sp = [r for r in rows if r["slowness"]]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    rng = np.random.default_rng(0)
    for k, (u, c, lab) in enumerate([("normal", C_NORM, "정상기"), ("fault", C_FLT, "고장기")]):
        v = np.array([float(r["slowness"]) for r in sp if r["unit"] == u])
        ax.scatter(v, k + rng.uniform(-0.18, 0.18, len(v)), s=22, color=c, alpha=0.75,
                   label=f"{lab} (n={len(v)}, 중앙값 {np.median(v):.4f})")
    ax.set_yticks([0, 1], ["정상기", "고장기"])
    ax.set_ylim(-0.6, 1.6)
    ax.axvline(1.0, color="#888", lw=0.8, ls=":")
    ax.set_xlabel("느림 지수 = 측정 회전수 / 정상 회전수  (1.00 = 정상 속도)")
    ax.set_title("탈수 정속 샘플 전체: 고장기는 대체로 약 1% 느리다 (같은 조건 짝 비교 시 100% 고장기가 느림)", fontsize=12, fontweight="bold", loc="left")
    ax.grid(alpha=0.25, axis="x")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "07_spin_slowness_all.png", dpi=130)
    plt.close(fig)


slowness_summary()
print("07_spin_slowness_all.png")
