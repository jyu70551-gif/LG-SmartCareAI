"""증명용 그림.

fig_spectrum_<set>.png  : 세탁 단계별 평균 스펙트럼 (정상 vs 고장), 회차 중앙값 + 25~75% 범위
fig_auc.png             : 단계별 세탁 회차 AUC (분류 / 이상탐지)
fig_scores.png          : 회차별 이상 점수 분포
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FEAT_DIR, N_FFT, OUT, PHASE_ID, RESULT_DIR, SR
from dataset import MODEL_PHASES, load_index

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False})
# 여러 줄 축 이름이 겹치지 않도록 줄 간격 기본값을 넓힘
from matplotlib.axes import Axes
_set_x, _set_y = Axes.set_xlabel, Axes.set_ylabel
Axes.set_xlabel = lambda self, *a, **k: _set_x(self, *a, **{"linespacing": 1.6, **k})
Axes.set_ylabel = lambda self, *a, **k: _set_y(self, *a, **{"linespacing": 1.6, **k})
C = {0: "#257de0", 1: "#f47230"}
NAME = {0: "정상", 1: "고장"}
FIG = OUT / "figures"
FREQ = np.fft.rfftfreq(N_FFT, 1 / SR)


def spectra(idx, norm):
    """회차별 단계 평균 스펙트럼(dB). norm='drain'이면 같은 회차 배수 스펙트럼을 뺌."""
    S = {p: {0: [], 1: []} for p in MODEL_PHASES}
    for _, r in idx.iterrows():
        z = np.load(FEAT_DIR / f"{r.cycle_id}.npz")
        ps, pn = z["phase_spec"], z["phase_n"]
        ref = ps[PHASE_ID["배수"]] if norm == "drain" else 0
        for p in MODEL_PHASES:
            if pn[PHASE_ID[p]] >= 30 and not (norm == "drain" and p == "배수"):
                S[p][r.label].append(ps[PHASE_ID[p]] - ref)
    return S


def smooth(x, k=5):
    return np.convolve(x, np.ones(k) / k, mode="same")


def fig_spectrum(subset, norm, title, fname):
    idx = load_index(subset)
    S = spectra(idx, norm)
    phases = [p for p in MODEL_PHASES if S[p][0] and S[p][1]]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    m = (FREQ >= 20) & (FREQ <= 5000)
    for ax, p in zip(axes.flat, phases):
        for lab in (0, 1):
            a = np.array(S[p][lab])
            med = smooth(np.median(a, 0))[m]
            lo, hi = smooth(np.percentile(a, 25, 0))[m], smooth(np.percentile(a, 75, 0))[m]
            ax.fill_between(FREQ[m], lo, hi, color=C[lab], alpha=0.18, lw=0)
            ax.plot(FREQ[m], med, color=C[lab], lw=1.6, label=f"{NAME[lab]} ({len(a)}회)")
        ax.set_xscale("log")
        ax.set_title(p, fontsize=13, loc="left", color="#191919")
        ax.grid(True, which="major", color="#eeeeee", lw=0.8)
        ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000, 5000])
        ax.set_xticklabels(["20", "50", "100", "200", "500", "1k", "2k", "5k"])
        ax.legend(frameon=False, fontsize=10, loc="best")
    for ax in axes.flat[len(phases):]:
        ax.axis("off")
    for ax in axes[1]:
        ax.set_xlabel("주파수 (Hz, 로그 눈금)\n← 낮은 소리 (웅~, 진동)        높은 소리 (쉬~, 삐~) →", fontsize=9.5)
    ylab = ("배수 펌프 소리 대비 세기 (dB)\n0 = 펌프 소리와 같음, 위로 갈수록 큼" if norm == "drain"
            else "소리 세기 (dB, 마이크 미보정 상대값)\n위로 갈수록 큼, 6dB 차이 = 진폭 2배")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylab)
    fig.suptitle(title, fontsize=14, x=0.01, ha="left", color="#191919")
    fig.text(0.01, 0.005, "선: 회차 중앙값, 음영: 회차 25~75% 범위. 실내 16℃, cotton/eco.",
             fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(FIG / fname, dpi=130)
    plt.close(fig)
    print("saved", FIG / fname)


def fig_auc(fname="fig_auc.png"):
    """단계별 세탁 회차 AUC: 분류(부스팅) vs 이상탐지(정상만 학습, kNN). 값은 5x5-fold 평균."""
    sets = [("동일설정_raw", "증명 1: 녹음 설정 동일 (정상 30 vs 고장 10)"),
            ("주평가_drain", "증명 2: 고장 전체, 배수 기준 정규화 (정상 30 vs 고장 35)")]
    series = [("hgb", "분류 (정상+고장 학습)", "#257de0"),
              ("knn", "이상 탐지 (정상만 학습)", "#00b894")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    rows = ["전체"] + MODEL_PHASES
    for ax, (d, title) in zip(axes, sets):
        clf = pd.read_csv(RESULT_DIR / d / "classifier_metrics.csv").mean(numeric_only=True)
        ad = pd.read_csv(RESULT_DIR / d / "anomaly_fold_metrics.csv").mean(numeric_only=True)
        y = np.arange(len(rows))
        h = 0.36
        for k, (key, lab, col) in enumerate(series):
            src = clf if key == "hgb" else ad
            vals = [src.get(f"cycle_auc_{key}") if r == "전체" else src.get(f"phase_auc_{key}_{r}")
                    for r in rows]
            for yi, v in zip(y, vals):
                if v is None or np.isnan(v):
                    continue
                yy = yi + (k - 0.5) * (h + 0.04)
                ax.barh(yy, v - 0.5, left=0.5, height=h, color=col, label=lab if yi == 0 else None)
                ax.text(v + 0.006, yy, f"{v:.2f}", va="center", fontsize=9, color="#191919")
        ax.axvline(0.5, color="#999999", lw=1, ls="--")
        ax.text(0.505, len(rows) - 0.45, "우연 수준 0.5", fontsize=8.5, color="#666666")
        ax.set_xlim(0.45, 1.06)
        ax.set_yticks(y)
        ax.set_yticklabels(rows, fontsize=11)
        ax.set_ylabel("세탁 단계 (전체 = 모든 단계 종합)")
        ax.invert_yaxis()
        ax.set_title(title, fontsize=12, loc="left", color="#191919")
        ax.set_xlabel("세탁 회차 단위 AUC (정상/고장 구분 성능)\n1.0 = 완벽히 구분, 0.5 = 동전 던지기 수준")
        ax.grid(True, axis="x", color="#eeeeee")
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=10, loc="lower right",
               bbox_to_anchor=(0.99, 0.0), ncol=2)
    fig.text(0.01, 0.01, "학습/평가는 세탁 회차 단위로 분리 (5-fold x 5회 반복 평균). "
             "증명 2는 배수 구간을 기준으로 쓰므로 배수 단계 값이 없음.", fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / fname, dpi=130)
    plt.close(fig)
    print("saved", FIG / fname)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_auc()
    fig_spectrum("동일설정", "raw",
                 "세탁 단계별 평균 스펙트럼: 정상 vs 고장 (녹음 설정 동일)",
                 "fig_spectrum_동일설정.png")
    fig_spectrum("주평가", "drain",
                 "세탁 단계별 평균 스펙트럼: 정상 vs 고장 전체 (배수 소리 기준 정규화)",
                 "fig_spectrum_전체_drain.png")


if __name__ == "__main__":
    main()
