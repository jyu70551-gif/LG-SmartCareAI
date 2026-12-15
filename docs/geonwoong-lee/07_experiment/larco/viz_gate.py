"""문서 07 시각화: (1) 거르기 방식별 오경보 vs 재현율 (2) 실시간 vs 오프라인 단계 추정."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10})
INK, INK2, GRID, BASE, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BASE)
    ax.tick_params(colors=INK2, length=0)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---------- 그림 1: 거르기 균형 ----------
r = json.load(open(os.path.join(HERE, "gate2_seed5000_result.json"), encoding="utf-8"))["A"]
pts = [("none", "안 거름"), ("oracle", "센서 정답으로 거름\n(현실 불가, 상한)"), ("act10", "동작 단위 ±10초\n(GATE-01 그대로)"),
       ("act30", "동작 단위 ±30초"), ("period", "큰 기간 단위"), ("H", "H: 큰 기간 단위,\n쏠림음은 안 거름 (채택)")]
off = {"none": (-8, 10, "right"), "oracle": (10, 6, "left"), "act10": (10, -4, "left"), "act30": (10, 4, "left"),
       "period": (-10, -22, "right"), "H": (12, -30, "left")}
fig, ax = plt.subplots(figsize=(9.5, 6))
for k, lab in pts:
    x, y = r[k]["오경보율"] * 100, r[k]["재현율"] * 100
    sel = k == "H"
    ax.scatter(x, y, s=110 if sel else 70, color=BLUE if sel else BASE, edgecolor="#ffffff", linewidth=2, zorder=3)
    dx, dy, ha = off[k]
    ax.annotate(f"{lab}\n오경보 {x:.1f}% · 재현율 {y:.1f}%", (x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va="center", fontsize=9, color=INK)
ax.annotate("", xy=(r["H"]["오경보율"] * 100, r["H"]["재현율"] * 100), xytext=(r["none"]["오경보율"] * 100, r["none"]["재현율"] * 100),
            arrowprops=dict(arrowstyle="->", color=INK2, lw=1, shrinkA=8, shrinkB=9, connectionstyle="arc3,rad=0.25"))
ax.set_xlim(0, 33)
ax.set_ylim(65, 92)
ax.set_xlabel("정상 세탁기 오경보율 (이상음이 잡힌 10초 구간 비율, 낮을수록 좋음)", color=INK2)
ax.set_ylabel("넣은 이상음을 잡은 비율 (높을수록 좋음)", color=INK2)
ax.set_title("단계로 이상음 거르기 — 처음 보는 기종, 실시간 단계(10초 지연)", loc="left", color=INK, fontsize=11)
fig.text(0.01, 0.01, "LARCO 정상기 159회. 놓침: 합성 이상음 6종 약 1,870개를 센서상 가능한 단계에 넣음(프로토콜 15 새 시드). 왼쪽 위가 좋은 쪽.",
         color=INK2, fontsize=8.5)
style(ax)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(OUT, "larco_gate_tradeoff.png"), dpi=150)

# ---------- 그림 2: 실시간 vs 오프라인 ----------
c = json.load(open(os.path.join(HERE, "causal_result.json"), encoding="utf-8"))
rows = [("E_offline", "오프라인 E\n(녹음 전체를 봄)"), ("CE_lag0", "실시간, 즉시"), ("CE_lag10", "실시간, 10초 지연\n(채택)"), ("CE_lag60", "실시간, 60초 지연")]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (key, title) in zip(axes, (("act_acc", "동작 정확도"), ("period_acc", "큰 기간 정확도"))):
    import numpy as np
    y = np.arange(len(rows))[::-1]
    for j, (ev, lab_ev, dy) in enumerate((("A", "처음 보는 기종", 0.18), ("B", "학습에 있던 기종", -0.18))):
        vals = [c[ev][k][key] * 100 for k, _ in rows]
        col = BLUE if ev == "A" else BASE
        ax.barh(y + dy, vals, height=0.34, color=col, label=lab_ev)
        for yy, v in zip(y + dy, vals):
            ax.text(v + 0.8, yy, f"{v + 1e-6:.1f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [l for _, l in rows], color=INK)
    ax.set_xlim(0, 108)
    ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    style(ax)
    ax.yaxis.grid(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=9)
fig.suptitle("실시간 단계 추정 — 처음 보는 기종: 동작 +3.7%p, 큰 기간 -2.5%p / 학습에 있던 기종: 동작 -5.3%p", x=0.01, ha="left", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(OUT, "larco_realtime.png"), dpi=150)
print("ok")
