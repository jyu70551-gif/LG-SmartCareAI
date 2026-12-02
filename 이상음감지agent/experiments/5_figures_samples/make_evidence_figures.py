"""소리 차이로 보이는 고장 증거 그림 (outputs/figures/evidence).

E1 회전음 배음: 1% 차이가 배음 차수만큼 커져 고차 배음에서 눈에 보인다.
E2 회전 단계별: 400~1320 rpm 모든 단계에서 고장기가 약 1% 느림 (step15 정속 구간 전체).
E3 같은 조건 짝: 조건마다 정상기 vs 고장기 느림 지수 (step13 context 사이클 판정).
E4 대조(증거 아님): 크기 차이는 급수에도 있고 단계마다 방향이 다름.
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
SMP = ROOT / "data" / "samples_10s"
OUT = ROOT / "outputs" / "figures" / "evidence"
OUT.mkdir(parents=True, exist_ok=True)
C_N, C_F = "#2a6fdb", "#d1495b"
NOMINAL = [402, 600, 800, 961, 1121, 1207, 1321]


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


man = rd(SMP / "manifest.csv")
for r in man:
    r["unit"] = "fault" if r["file"].startswith("fault/") else "normal"


def load(f):
    x, sr = sf.read(SMP / f, dtype="float32")
    return (x.mean(1) if x.ndim > 1 else x).astype(np.float64), sr


# ---------- E1: 배음 ----------
def e1():
    a = next(r for r in man if r["unit"] == "normal" and r["condition"] == "cotton|40|6" and r["rpm"] and float(r["rpm"]) > 1200)
    b = next(r for r in man if r["unit"] == "fault" and r["condition"] == "cotton|40|6" and r["rpm"] and float(r["rpm"]) > 1190)
    f0 = float(a["rpm"]) / 60
    spec = {}
    for r in (a, b):
        x, sr = load(r["file"])
        n = 1 << 19
        X = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
        spec[r["unit"]] = (np.fft.rfftfreq(n, 1 / sr), X)
    ks = [1, 2, 3, 4]
    fig, axes = plt.subplots(1, len(ks), figsize=(14, 3.9))
    for ax, k in zip(axes, ks):
        for u, r, c, lab in [("normal", a, C_N, "정상기"), ("fault", b, C_F, "고장기")]:
            f, X = spec[u]
            m = (f > k * f0 * 0.965) & (f < k * f0 * 1.02)
            y = 20 * np.log10(X[m] / X[m].max() + 1e-9)
            ax.plot(f[m], y, color=c, lw=1.2, label=lab)
            ax.axvline(k * float(r["rpm"]) / 60, color=c, ls="--", lw=0.8)
        gap = k * (float(a["rpm"]) - float(b["rpm"])) / 60
        ax.set_title(f"{k}차 배음  (차이 {gap:.2f} Hz)", fontsize=10)
        ax.set_ylim(-35, 3)
        ax.set_xlabel("Hz")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("상대 크기 (dB)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"E1. 탈수 회전음 배음 — 정상기 {float(a['rpm']):.1f} rpm vs 고장기 {float(b['rpm']):.1f} rpm "
                 f"(cotton 40°C 6kg)\n고장기 봉우리가 모든 배음에서 왼쪽(낮은 쪽), 간격은 배음 차수만큼 커진다",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "E1_spin_harmonics.png", dpi=130)
    plt.close(fig)


# ---------- E2: 회전 단계별 ----------
def e2():
    pl = rd(ROOT / "outputs" / "step15_plateaus.csv")
    data = defaultdict(lambda: {"normal": [], "fault": []})
    for r in pl:
        rpm = float(r["rpm"])
        nom = min(NOMINAL, key=lambda v: abs(v - rpm))
        if abs(rpm / nom - 1) > 0.03:
            continue
        u = "fault" if "-flt" in r["cycle"] else "normal"
        if "becken" not in r["cycle"]:
            continue  # BWM5381IX 정상기/고장기만 비교
        data[nom][u].append(rpm / nom)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    pos = np.arange(len(NOMINAL))
    for off, u, c, lab in [(-0.18, "normal", C_N, "정상기"), (0.18, "fault", C_F, "고장기")]:
        vals = [data[n][u] for n in NOMINAL]
        bp = ax.boxplot(vals, positions=pos + off, widths=0.3, patch_artist=True, showfliers=False)
        for p in bp["boxes"]:
            p.set_facecolor(c); p.set_alpha(0.55)
        for med in bp["medians"]:
            med.set_color("k")
        ax.plot([], [], color=c, lw=8, alpha=0.55, label=lab)
    for i, n in enumerate(NOMINAL):
        mn, mf = np.median(data[n]["normal"]), np.median(data[n]["fault"])
        ax.text(i, 1.0085, f"{(mf / mn - 1) * 100:+.2f}%\n(n={len(data[n]['normal'])}/{len(data[n]['fault'])})",
                ha="center", fontsize=8.5, color="#333")
    ax.axhline(1.0, color="#888", ls=":", lw=0.8)
    ax.set_xticks(pos, [f"{n} rpm" for n in NOMINAL])
    ax.set_ylim(0.978, 1.013)
    ax.set_ylabel("측정 rpm / 단계 목표 rpm")
    ax.set_title("E2. 회전 단계별 속도 — 400~1320 rpm 모든 단계에서 고장기가 약 1% 느리다 (소리로만 측정한 정속 구간)",
                 fontsize=12, fontweight="bold", loc="left")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "E2_rpm_by_step.png", dpi=130)
    plt.close(fig)


# ---------- E3: 같은 조건 짝 ----------
def e3():
    d = rd(ROOT / "outputs" / "step13_context_cycle_decisions.csv")
    by = defaultdict(lambda: {"normal": [], "fault": []})
    for r in d:
        if not r["score"] or "becken" not in r["cycle"]:
            continue
        u = "fault" if "-flt" in r["cycle"] else "normal"
        by[r["key"]][u].append(float(r["score"]))
    keys = [k for k in by if by[k]["normal"] and by[k]["fault"]]
    rows = sorted(((k, np.median(by[k]["normal"]), np.median(by[k]["fault"])) for k in keys), key=lambda t: t[2] - t[1])
    lower = sum(f < n for _, n, f in rows)
    fig, ax = plt.subplots(figsize=(10, max(5, 0.22 * len(rows) + 1.5)))
    for i, (k, n, f) in enumerate(rows):
        ax.plot([n, f], [i, i], color="#bbb", lw=1.5, zorder=1)
    y = np.arange(len(rows))
    ax.scatter([r[1] for r in rows], y, color=C_N, s=28, zorder=2, label="정상기")
    ax.scatter([r[2] for r in rows], y, color=C_F, s=28, zorder=2, label="고장기")
    ax.set_yticks(y, [r[0].replace("|", " / ") for r in rows], fontsize=7.5)
    ax.axvline(1.0, color="#888", ls=":", lw=0.8)
    ax.set_xlabel("세탁 1회의 느림 지수 (1.00 = 정상 속도)")
    ax.set_title(f"E3. 같은 조건(코스/온도/용량) 짝 {len(rows)}개 — 고장기가 더 느린 짝 {lower}/{len(rows)}",
                 fontsize=12, fontweight="bold", loc="left")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(OUT / "E3_matched_pairs.png", dpi=130)
    plt.close(fig)
    return lower, len(rows)


# ---------- E4: 대조 (증거 아님) ----------
def e4():
    stages = [("급수", "급수"), ("세탁", "세탁"), ("배수", "배수"), ("탈수 정속", "탈수 정속")]
    diffs = {}
    for st, lab in stages:
        out = []
        for cond in dict.fromkeys(r["condition"] for r in man):
            def rms(u):
                v = [r for r in man if r["condition"] == cond and r["unit"] == u and r["stage"] == st]
                if not v:
                    return None
                return np.median([10 * np.log10(np.mean(load(r["file"])[0] ** 2) + 1e-20) for r in v])
            a, b = rms("normal"), rms("fault")
            if a is not None and b is not None:
                out.append(b - a)
        diffs[lab] = out
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, (lab, v) in enumerate(diffs.items()):
        ax.scatter(np.full(len(v), i), v, s=45, color="#777", zorder=2)
        ax.scatter([i], [np.median(v)], s=200, marker="_", color="k", zorder=3)
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xticks(range(len(diffs)), list(diffs))
    ax.set_ylabel("고장기 - 정상기 크기 (dB)")
    ax.set_title("E4. 대조: 소리 크기 차이는 고장 증거가 아니다\n드럼과 무관한 급수에서도 고장기가 작게 녹음됐고, 차이 폭이 단계·조건마다 들쭉날쭉 → 녹음 조건 차이",
                 fontsize=11.5, fontweight="bold", loc="left")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "E4_loudness_control.png", dpi=130)
    plt.close(fig)
    return {k: float(np.median(v)) for k, v in diffs.items()}


e1(); print("E1 done")
e2(); print("E2 done")
print("E3 pairs fault slower:", e3())
print("E4 median dB:", e4())
