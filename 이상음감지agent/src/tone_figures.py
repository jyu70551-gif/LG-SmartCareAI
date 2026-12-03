"""860Hz 봉우리 분석 그림 + 회차별 표. 실내 16℃ becken 65회.

봉우리 세기(hump) = 845~875Hz 평균 파워 - 양옆(780~830, 890~940Hz) 평균 파워 (dB, 1초마다).
양옆과의 차이라서 녹음 게인이 바뀌어도 값이 변하지 않는다.

outputs/results/tone_cycles.csv
outputs/figures/tone/
  T1_hump_per_cycle.png      회차별 봉우리 세기(중앙값)와 울림 초 수
  T2_spectrum_zoom.png       750~1000Hz 1Hz 해상도 평균 스펙트럼 (단계별)
  T3_spectrogram_example.png 같은 조건 정상/고장 회차의 20분 스펙트로그램 + 소비전력
"""
import numpy as np
import pandas as pd

from common import PHASE_ID, RESULT_DIR
from dataset import load_index
from make_figures import C, FIG, plt
from tone_extract import BAND, F, TONE_DIR

BF = F[BAND]
CEN = (BF >= 845) & (BF <= 875)
FLANK = ((BF >= 780) & (BF <= 830)) | ((BF >= 890) & (BF <= 940))
BURST_DB = 6
TD = FIG / "tone"
GC = {"정상": C[0], "고장A": C[1], "고장B": C[1]}
GM = {"정상": "o", "고장A": "o", "고장B": "D"}


def hump_of(P):
    return 10 * np.log10(P[:, CEN].mean(1)) - 10 * np.log10(P[:, FLANK].mean(1))


def load(cid):
    z = np.load(TONE_DIR / f"{cid}.npz")
    P = 10 ** (z["spec"].astype(np.float32) / 10)
    return P, z["phase"], z["power"]


def main():
    TD.mkdir(parents=True, exist_ok=True)
    idx = load_index("주평가")
    idx["grp"] = np.where(idx.label == 0, "정상", np.where(idx["녹음설정"] == "A", "고장A", "고장B"))
    rows, avg = [], {}
    for _, r in idx.iterrows():
        P, ph, pw = load(r.cycle_id)
        h = hump_of(P)
        b = (h >= BURST_DB).astype(int)
        d = np.diff(np.r_[0, b, 0])
        rows.append({"cycle_id": r.cycle_id, "grp": r.grp, "조건": r["조건"], "세탁무게": r["세탁무게"],
                     "날짜": r.timestamp[:10], "봉우리_중앙dB": round(float(np.median(h)), 2),
                     "울림초": int(b.sum()), "울림횟수": int((d == 1).sum()),
                     "울림초_전력2W미만": int((b & (pw < 2)).sum())})
        for p in ["급수", "세탁", "탈수", "정지"]:
            m = ph == PHASE_ID[p]
            if m.sum() > 20:
                sp = 10 * np.log10(P[m].mean(0))
                avg.setdefault((r.grp, p), []).append(sp - np.median(sp[FLANK]))
    tc = pd.DataFrame(rows)
    tc.to_csv(RESULT_DIR / "tone_cycles.csv", index=False, encoding="utf-8-sig")
    print(tc.groupby("grp")[["봉우리_중앙dB", "울림초", "울림횟수"]].agg(["min", "median", "max"]))

    # T1
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    order = ["정상", "고장A", "고장B"]
    lab = {"정상": "정상 (30회)", "고장A": "고장 A, 설정 변경 전 (10회)", "고장B": "고장 B, 설정 변경 후 (25회)"}
    rng = np.random.default_rng(0)
    for ax, col, xl in [(axes[0], "봉우리_중앙dB", "861Hz 봉우리 세기, 회차 중앙값 (dB)\n= 845~875Hz 세기 - 양옆 대역 세기, 0보다 크면 봉우리 있음"),
                        (axes[1], "울림초", f"짧은 울림 총 시간 (초, 세탁 1회)\n= 봉우리가 양옆보다 {BURST_DB}dB 이상 솟은 초의 합")]:
        for i, g in enumerate(order):
            v = tc[tc.grp == g][col].values
            ax.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=40, color=GC[g], marker=GM[g],
                       edgecolor="white", lw=1.2, zorder=3)
        ax.set_yticks(range(3))
        ax.set_yticklabels([lab[g] for g in order])
        ax.invert_yaxis()
        ax.set_xlabel(xl)
        ax.grid(True, axis="x", color="#eeeeee")
    axes[0].axvline(0, color="#999999", lw=1, ls="--")
    axes[1].set_yticklabels([])
    nmax = tc[tc.grp == "정상"]["봉우리_중앙dB"].max()
    fmin = tc[tc.grp != "정상"]["봉우리_중앙dB"].min()
    fig.suptitle(f"T1. 860Hz 봉우리: 고장 35회 모두 +{fmin:.1f}dB 이상, 정상 30회 모두 {nmax:.1f}dB 이하 (녹음 설정 전후 같음)",
                 x=0.01, ha="left", fontsize=13, color="#191919")
    fig.text(0.01, 0.01, "봉우리 세기 = 845~875Hz 파워 - 780~830, 890~940Hz 파워. 양옆과의 차이라 녹음 게인 변화에 영향 없음. 실내 16℃.",
             fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(TD / "T1_hump_per_cycle.png", dpi=130)
    plt.close(fig)

    # T2
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), sharey=True)
    for ax, p in zip(axes, ["급수", "세탁", "탈수", "정지"]):
        for g, ls in [("정상", "-"), ("고장A", "-"), ("고장B", ":")]:
            a = np.median(np.array(avg[(g, p)]), 0)
            a = np.convolve(a, np.ones(3) / 3, mode="same")
            ax.plot(BF, a, color=GC[g], ls=ls, lw=1.6, label=lab[g])
        ax.axvspan(845, 875, color="#999999", alpha=0.12, lw=0)
        ax.set_title(p, loc="left", fontsize=12, color="#191919")
        ax.set_xlabel("주파수 (Hz, 1Hz 간격)\n← 낮은 소리      높은 소리 →")
        ax.grid(True, color="#eeeeee")
        ax.set_xlim(760, 990)
    axes[0].set_ylabel("양옆 대역(780~830, 890~940Hz) 대비 세기 (dB)\n위로 솟을수록 그 주파수 소리가 두드러짐")
    hs, ls_ = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls_, frameon=False, fontsize=10, loc="lower right", ncol=3, bbox_to_anchor=(0.99, 0.0))
    fig.suptitle("T2. 고장기는 모든 단계에서 861Hz 근처에 좁은 봉우리가 있음 (정상기는 없음)",
                 x=0.01, ha="left", fontsize=13, color="#191919")
    fig.text(0.01, 0.01, "1Hz 해상도 평균 스펙트럼의 회차 중앙값. 회색 띠 = 845~875Hz. 정지 = 소비전력 15W 미만(드럼 멈춤).",
             fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(TD / "T2_spectrum_zoom.png", dpi=130)
    plt.close(fig)

    # T3: 같은 조건(cotton_0 6kg) 정상 vs 고장A, 세탁 단계 20분
    pair = [("정상", "wm_becken_BWM5381IX_cold_cotton_0_6"), ("고장A", "wm_becken-flt_BWM5381IX_cold_cotton_0_6")]
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1, 3, 1]})
    for k, (g, cid) in enumerate(pair):
        P, ph, pw = load(cid)
        t0 = 1500
        seg = slice(t0, t0 + 1200)
        S = 10 * np.log10(P[seg])
        S = S - np.median(S[:, FLANK], axis=1, keepdims=True)
        ax = axes[2 * k]
        ax.imshow(S.T, aspect="auto", origin="lower", extent=[0, 20, BF[0], BF[-1]],
                  cmap="Greys", vmin=-6, vmax=18)
        ax.axhline(861, color=C[1], lw=0.8, ls="--", alpha=0.8)
        ax.set_ylabel("주파수 (Hz)\n위 = 높은 소리")
        h = hump_of(P[seg])
        ax.set_title(f"{'정상' if g == '정상' else '고장 A'} · cotton 냉수 6kg · 세탁 시작 25분 후부터 20분 "
                     f"(울림 {int((h >= BURST_DB).sum())}초)", loc="left", fontsize=11, color="#191919")
        ax2 = axes[2 * k + 1]
        ax2.plot(np.arange(1200) / 60, pw[seg], color="#8c8c8c", lw=0.8)
        ax2.set_ylabel("세탁기\n소비전력 (W)")
        ax2.grid(True, color="#eeeeee")
    axes[-1].set_xlabel("시간 (분, 세탁 시작 25분 후부터 20분 구간)")
    fig.suptitle("T3. 고장기는 861Hz에 가는 줄(봉우리)이 계속 보이고, 짧게 진해지는 울림이 반복됨",
                 x=0.01, ha="left", fontsize=13, color="#191919")
    fig.text(0.01, 0.005, "진할수록 그 시각, 그 주파수의 소리가 양옆 대역보다 큼. 주황 점선 = 861Hz.", fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(TD / "T3_spectrogram_example.png", dpi=120)
    plt.close(fig)
    print("saved figures")


if __name__ == "__main__":
    main()
