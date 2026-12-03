"""k-NN 판정기 그림 (기준값 상의용).

outputs/figures/detector/
  D1_distance_by_phase_<set>.png  단계별 10초 창 거리(기준 99백분위 대비 배수) 분포, 정상 vs 고장
  D2_tradeoff_<set>.png           기준값 x 지속 규칙별: 정상 시간당 오경보 vs 고장 10초 창 검출률
  D3_timeline_example.png         같은 조건 정상/고장 회차의 시간별 거리와 경보 (동일설정 raw)
"""
import numpy as np
import pandas as pd

from common import RESULT_DIR
from dataset import MODEL_PHASES
from make_figures import C, FIG, plt
from detector import apply_rule

plt.rcParams["axes.unicode_minus"] = False
DD = FIG / "detector"
GREY = "#8c8c8c"
SETS = {"동일설정_raw": "증명 1 데이터: 녹음 설정 동일 (정상 30 vs 고장 10)",
        "주평가_drain": "증명 2 데이터: 고장 전체, 배수 기준 보정 (정상 30 vs 고장 35)"}


def d1(key, title):
    s = pd.read_csv(RESULT_DIR / f"detector_{key}" / "window_scores.csv")
    s = s[s.repeat == 0]
    phases = [p for p in MODEL_PHASES if (s.phase == p).any()]
    fig, axes = plt.subplots(1, len(phases), figsize=(3.2 * len(phases), 4.2), sharey=False)
    bins = np.linspace(-1.0, 0.9, 58)
    for ax, p in zip(axes, phases):
        for lab, name in [(0, "정상"), (1, "고장")]:
            v = np.log10(s[(s.phase == p) & (s.label == lab)].ratio_99.clip(0.1, 7.9))
            ax.hist(v, bins=bins, color=C[lab], alpha=0.55, density=True, label=f"{name} 10초 창")
        ax.axvline(0, color="#191919", lw=1, ls="--")
        ax.set_title(p, loc="left", fontsize=12, color="#191919")
        ax.set_xticks(np.log10([0.25, 0.5, 1, 2, 4]))
        ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
        ax.set_xlabel("정상과의 거리\n(1 = 정상 99% 기준선, 클수록 정상과 다름)")
        ax.set_yticks([])
        ax.grid(True, axis="x", color="#eeeeee")
    axes[0].set_ylabel("10초 창 비율 (막대 높이 = 상대 빈도)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle(f"D1. 단계별 10초 창의 정상 대비 거리: 점선(기준선) 오른쪽이 '기준 초과'. {title}",
                 x=0.01, ha="left", fontsize=12, color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(DD / f"D1_distance_by_phase_{key}.png", dpi=130)
    plt.close(fig)


def d2(key, title):
    t = pd.read_csv(RESULT_DIR / f"detector_{key}" / "rule_table.csv")
    fig, ax = plt.subplots(figsize=(11, 5.6))
    shade = {95: 0.35, 99: 0.6, 99.5: 0.8, 99.9: 1.0}
    marks = {"1/1": "o", "2/2": "s", "2/3": "^", "3/5": "D"}
    for _, r in t.iterrows():
        x = max(r["정상: 시간당 오경보 횟수"], 0.005)
        ax.scatter(x, r["고장: 10초 창 검출률 %"], s=80, color=C[0], alpha=shade[r["기준(정상 거리 백분위)"]],
                   marker=marks[r["지속 규칙(M/N창)"]], edgecolor="white", lw=1, zorder=3)
        lab = f"{r['기준(정상 거리 백분위)']:g}% · {r['지속 규칙(M/N창)']}"
        dy = -12 if lab in ("99.5% · 2/3", "99% · 2/2") else 3
        ax.annotate(lab, (x, r["고장: 10초 창 검출률 %"]),
                    xytext=(6, dy), textcoords="offset points", fontsize=8, color="#444444")
    ax.set_xscale("log")
    ticks = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_xlabel("정상 세탁기의 시간당 오경보 횟수 (로그 눈금)\n← 오경보 적음 (좋음)            오경보 많음 →")
    ax.set_ylabel("고장 세탁기 10초 창 중 경보 비율 (%)\n위로 갈수록 고장을 자주 잡음", linespacing=1.8)
    ax.grid(True, color="#eeeeee")
    for m, name in [("o", "1/1: 1창 초과 즉시"), ("s", "2/2: 2창 연속"), ("^", "2/3: 3창 중 2"), ("D", "3/5: 5창 중 3")]:
        ax.scatter([], [], marker=m, color=C[0], label=name)
    ax.legend(frameon=False, title="지속 규칙 (진할수록 기준값 높음)", fontsize=9, title_fontsize=9, loc="lower right")
    ax.set_title(f"D2. 기준값·지속 규칙 후보: 모든 후보에서 고장 회차는 100% 경보. {title}",
                 loc="left", fontsize=12, color="#191919")
    fig.tight_layout()
    fig.savefig(DD / f"D2_tradeoff_{key}.png", dpi=130)
    plt.close(fig)


def d3():
    s = pd.read_csv(RESULT_DIR / "detector_동일설정_raw" / "window_scores.csv")
    s = s[s.repeat == 0]
    pair = [(0, "wm_becken_BWM5381IX_cold_cotton_0_6", "정상"), (1, "wm_becken-flt_BWM5381IX_cold_cotton_0_6", "고장 A")]
    pcol = {"급수": "#cce3fd", "가열": "#fde2cc", "세탁": "#eeeeee", "헹굼": "#e0f2ec", "배수": "#f6e7f0", "탈수": "#fff2c2"}
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for ax, (lab, cid, name) in zip(axes, pair):
        g = s[s.cycle_id == cid].sort_values("start")
        t = g.start.values / 60
        for p in pcol:
            m = (g.phase == p).values
            ax.scatter(t[m], g.ratio_99.values[m].clip(0.13, 7.9), s=6, color=C[lab], alpha=0.7)
        ph = g.phase.values
        a = 0
        for i in range(1, len(t) + 1):   # 같은 단계가 1분 이내로 이어지면 한 띠로
            if i == len(t) or ph[i] != ph[a] or t[i] - t[i - 1] > 1:
                ax.axvspan(t[a], t[i - 1] + 10 / 60, color=pcol[ph[a]], lw=0, zorder=0)
                a = i
        alarm = apply_rule((g["ratio_99.5"] > 1).values, 2, 2)
        ax.scatter(t[alarm], np.full(alarm.sum(), 0.115), marker="|", s=120, color="#191919", label="경보 (99.5% 기준, 2창 연속)")
        ax.axhline(1, color="#191919", lw=1, ls="--")
        ax.set_yscale("log")
        ax.set_ylim(0.1, 8)
        ax.set_ylabel("정상과의 거리\n(1 = 정상 99% 기준선)", linespacing=1.8)
        ax.set_yticks([0.25, 0.5, 1, 2, 4])
        ax.set_yticklabels(["0.25", "0.5", "1", "2", "4"])
        ax.minorticks_off()
        ax.set_title(f"{name} · cotton 냉수 6kg · 경보 {int((np.diff(np.r_[0, alarm.astype(int)]) == 1).sum())}번",
                     loc="left", fontsize=11, color="#191919")
        ax.grid(True, axis="y", color="#eeeeee")
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in pcol.values()]
    fig.legend(handles, list(pcol), loc="lower right", ncol=6, frameon=False, fontsize=9, title="배경색 = 세탁 단계")
    axes[-1].set_xlabel("세탁 시작 후 시간 (분), 점 하나 = 10초 판정")
    fig.suptitle("D3. 10초 판정의 시간 흐름: 고장기는 탈수 구간에서 기준선을 크게 넘음",
                 x=0.01, ha="left", fontsize=13, color="#191919")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(DD / "D3_timeline_example.png", dpi=120)
    plt.close(fig)


def main():
    DD.mkdir(parents=True, exist_ok=True)
    for k, t in SETS.items():
        d1(k, t)
        d2(k, t)
    d3()
    print("saved", sorted(p.name for p in DD.iterdir()))


if __name__ == "__main__":
    main()
