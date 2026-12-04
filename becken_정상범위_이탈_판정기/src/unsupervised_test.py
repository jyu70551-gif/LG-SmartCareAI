"""비지도 이상 탐지 시험: 정상 80%로 '정상 분포'를 만들고, 남은 정상 20%와 고장이 얼마나 벗어나는지 비교.

새 제품에는 고장 데이터가 없으므로, 학습에는 정상 소리만 쓰고 고장 라벨은 쓰지 않는다.
라벨은 마지막 채점(두 점수 분포가 다른가)에만 쓴다.

  데이터  : LARCO becken 증명 1 (녹음 설정 같음, 보정 없음 raw). 정상 30회, 고장 A 10회
  나누기  : 정상 '세탁 회차'를 5등분 -> 4묶음(80%, 24회)으로 학습, 1묶음(20%, 6회)으로 시험. 5번 돌려 모든 정상 회차가 한 번씩 시험됨
            고장 10회는 학습에 한 번도 안 쓰고 매번 시험 (점수는 5번의 평균)
  단계    : 단계마다 따로 정상 분포를 만든다 (기본 3단계 급수/세탁/탈수, 인자 6 이면 6단계)
  10초 창 특징: 멜 128칸 10초 중앙값 + 대역 에너지 6개 (realtime.py 와 같음)

  점수 1 거리: 표준화 공간에서 가장 가까운 학습 정상 창 5개까지 평균 거리 (k-NN)
  점수 2 확률: 표준화 -> PCA 20차원 -> 가우시안 혼합 모델(4개). 음의 로그우도(NLL) = 정상 분포에서 나오기 어려울수록 큼
  정상일 가능성(p): 학습 정상 회차끼리 서로 빼고 잰 점수(보정용) 중 이 점수 이상인 비율.
                   p = 0.01 이면 '정상 소리 100개 중 1개만 이만큼 이상하다'

출력: outputs/results/unsupervised/ (summary.txt, window_scores.csv.gz, cycle_scores.csv)
      outputs/figures/unsupervised/ (U1 거리 히스토그램, U2 확률 히스토그램, U3 회차 단위)
사용법: python unsupervised_test.py [3|6]
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from common import RESULT_DIR
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from make_figures import C, FIG, plt
from realtime import larco_windows

K, PCA_N, GMM_N = 5, 20, 4
PCT = 99.5
SCORES = {"knn": "거리 (가장 가까운 정상 5개까지)", "gmm": "확률 (정상 분포의 음의 로그우도)"}


class PhaseModel:
    """한 단계의 정상 분포. score() -> (거리, NLL)."""

    def __init__(self, X):
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        self.nn = NearestNeighbors(n_neighbors=K).fit(Z)
        self.pca = PCA(n_components=min(PCA_N, Z.shape[1]), random_state=0).fit(Z)
        self.gmm = GaussianMixture(GMM_N, covariance_type="full", reg_covar=1e-3,
                                   random_state=0).fit(self.pca.transform(Z))

    def score(self, X):
        Z = self.sc.transform(X)
        return self.nn.kneighbors(Z)[0].mean(1), -self.gmm.score_samples(self.pca.transform(Z))


def fit_phase(X, cyc):
    """학습 정상 창 -> 모델 + 보정용 점수(학습 회차를 5묶음으로 나눠 '자기 묶음이 빠진 모델'로 잰 점수)."""
    model = PhaseModel(X)
    ucyc = np.unique(cyc)
    cal = {"knn": [], "gmm": []}
    for tr, te in KFold(5, shuffle=True, random_state=0).split(ucyc):
        a, b = np.isin(cyc, ucyc[tr]), np.isin(cyc, ucyc[te])
        d, n = PhaseModel(X[a]).score(X[b])
        cal["knn"].append(d)
        cal["gmm"].append(n)
    return model, {k: np.sort(np.concatenate(v)) for k, v in cal.items()}


def p_value(cal_sorted, s):
    """보정용 정상 점수 중 s 이상인 비율 (+1 보정)."""
    ge = len(cal_sorted) - np.searchsorted(cal_sorted, s, side="left")
    return (ge + 1) / (len(cal_sorted) + 1)


def run(groups):
    idx, X, win = larco_windows(groups)
    normal = idx[idx.label == 0].cycle_id.values
    faulty = idx[idx.label == 1].cycle_id.values
    phases = sorted(win.phase.unique())
    rows, thr = [], []
    for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(normal)):
        print(f"[{fold + 1}/5] 학습 정상 {len(tr)}회, 시험 정상 {len(te)}회 + 고장 {len(faulty)}회", flush=True)
        for p in phases:
            mp = (win.phase == p).values
            mtr = mp & win.cycle_id.isin(normal[tr]).values
            model, cal = fit_phase(X[mtr], win.cycle_id.values[mtr])
            thr.append({"fold": fold, "phase": p, **{f"{k}_thr": np.percentile(v, PCT) for k, v in cal.items()}})
            mte = mp & win.cycle_id.isin(set(normal[te]) | set(faulty)).values
            d, n = model.score(X[mte])
            w = win[mte][["cycle_id", "phase", "start", "label"]].copy()
            w["fold"], w["knn"], w["gmm"] = fold, d, n
            w["knn_p"], w["gmm_p"] = p_value(cal["knn"], d), p_value(cal["gmm"], n)
            rows.append(w)
    ws = pd.concat(rows, ignore_index=True)
    # 고장 창은 5번 시험됨 -> 평균 (p 는 로그 평균)
    for k in SCORES:
        ws[f"{k}_lp"] = -np.log10(ws[f"{k}_p"])
    agg = {c: "mean" for c in ["knn", "gmm", "knn_lp", "gmm_lp"]}
    ws = ws.groupby(["cycle_id", "phase", "start", "label"], as_index=False).agg(agg)
    for k in SCORES:
        ws[f"{k}_p"] = 10 ** -ws[f"{k}_lp"]
    return idx, ws, pd.DataFrame(thr).groupby("phase").median(numeric_only=True)


def compare(a, b):
    """a: 정상 점수, b: 고장 점수. AUC, 만-위트니 U 단측 p, KS 통계량."""
    return {"정상 중앙값": np.median(a), "고장 중앙값": np.median(b),
            "AUC": roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b]),
            "U검정 p": mannwhitneyu(b, a, alternative="greater").pvalue,
            "KS D": ks_2samp(a, b).statistic}


def fmt(r):
    return (f"정상 중앙값 {r['정상 중앙값']:.3g} / 고장 중앙값 {r['고장 중앙값']:.3g}, "
            f"AUC {r['AUC']:.3f}, U검정 p={r['U검정 p']:.1e}, KS D={r['KS D']:.2f}")


def figures(ws, cyc, thr, groups, out):
    out.mkdir(parents=True, exist_ok=True)
    phases = [p for p in ["급수", "가열", "세탁", "헹굼", "배수", "탈수"] if p in ws.phase.unique()]
    for tag, k, logx in [("U1", "knn", True), ("U2", "gmm", False)]:
        n_col = len(phases)
        fig, axes = plt.subplots(1, n_col, figsize=(4.2 * n_col, 3.9), squeeze=False)
        for ax, p in zip(axes[0], phases):
            s = ws[ws.phase == p]
            a, b = s[s.label == 0][k].values, s[s.label == 1][k].values
            lo, hi = np.percentile(np.r_[a, b], [0.5, 99.5])
            bins = np.geomspace(lo, hi, 50) if logx else np.linspace(lo, hi, 50)
            for v, lab in [(a, 0), (b, 1)]:
                ax.hist(np.clip(v, lo, hi), bins=bins, density=True, alpha=0.55, color=C[lab],
                        label="정상 (학습 안 한 20%)" if lab == 0 else "고장 (학습에 안 쓴 처음 보는 소리)")
            ax.axvline(thr.loc[p, f"{k}_thr"], color="#191919", ls="--", lw=1)
            ax.text(thr.loc[p, f"{k}_thr"], ax.get_ylim()[1] * 0.97, " 정상 99.5%", fontsize=8, va="top")
            if logx:
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_title(f"{p}  (AUC {roc_auc_score(s.label, s[k]):.2f})", fontsize=11)
            ax.set_xlabel(SCORES[k] + ("\n오른쪽일수록 정상과 멀다" if k == "knn" else "\n오른쪽일수록 정상 분포에서 나오기 어렵다"),
                          fontsize=9)
        axes[0][0].set_ylabel("10초 창 비율 (밀도)")
        h, l = axes[0][0].get_legend_handles_labels()
        fig.legend(h, [x.split(" ")[0] + " " + x.split(" ", 1)[1].split(")")[0] + ")" for x in l],
                   loc="upper right", ncol=2, fontsize=9, frameon=False)
        fig.suptitle(f"{tag}. 10초 창 점수 분포: 정상 80%로 만든 분포에서 얼마나 벗어나나 ({SCORES[k].split(' ')[0]}, {groups}단계)",
                     fontsize=12, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(out / f"{tag}_window_hist_{k}_{groups}단계.png", dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, k in zip(axes, SCORES):
        col = f"{k}_lp_mean"
        a, b = cyc[cyc.label == 0][col].values, cyc[cyc.label == 1][col].values
        bins = np.linspace(0, max(a.max(), b.max()) * 1.05, 25)
        for v, lab in [(a, 0), (b, 1)]:
            ax.hist(v, bins=bins, alpha=0.6, color=C[lab], label=f"{'정상' if lab == 0 else '고장'} {len(v)}회")
        r = compare(a, b)
        ax.set_title(f"{SCORES[k].split(' ')[0]}  (AUC {r['AUC']:.2f}, U검정 p={r['U검정 p']:.0e})", fontsize=11)
        ax.set_xlabel("세탁 1회 평균 이상 정도 = 10초 창 -log10(정상일 가능성) 평균\n1이면 평균적으로 '정상 10개 중 1개 수준', 2면 '100개 중 1개 수준'", fontsize=9)
        ax.set_ylabel("세탁 회차 수")
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle(f"U3. 세탁 1회 단위: 학습 안 한 정상 30회 vs 고장 10회 ({groups}단계)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"U3_cycle_scores_{groups}단계.png", dpi=150)
    plt.close(fig)


def main():
    groups = sys.argv[1] if len(sys.argv) > 1 else "3"
    res = RESULT_DIR / "unsupervised"
    res.mkdir(parents=True, exist_ok=True)
    idx, ws, thr = run(groups)
    ws.to_csv(res / f"window_scores_{groups}단계.csv.gz", index=False, encoding="utf-8-sig")

    cyc = ws.groupby(["cycle_id", "label"]).agg(
        knn_lp_mean=("knn_lp", "mean"), gmm_lp_mean=("gmm_lp", "mean"),
        knn_out=("knn_p", lambda v: (v <= 1 - PCT / 100).mean()),
        gmm_out=("gmm_p", lambda v: (v <= 1 - PCT / 100).mean()),
        windows=("knn", "size")).reset_index()
    cyc.to_csv(res / f"cycle_scores_{groups}단계.csv", index=False, encoding="utf-8-sig")

    lines = [f"비지도 이상 탐지 시험 ({groups}단계, 증명 1 raw: 정상 30회 / 고장 A 10회)",
             "학습: 정상 회차 80%(24회)만, 5번 돌려 모든 정상 회차를 한 번씩 시험. 고장은 학습에 안 씀.",
             "AUC: 정상 하나와 고장 하나를 뽑았을 때 고장 쪽 점수가 더 클 확률 (0.5 = 구별 못함, 1 = 완벽).",
             "U검정 p: '고장 점수가 정상보다 크지 않다'가 맞을 확률. 작을수록 두 분포가 다르다.",
             "주의: 같은 세탁의 10초 창끼리는 서로 비슷해서 창 단위 p 는 실제보다 작게 나온다. 세탁 회차 단위 결과가 더 정직하다.", ""]
    for k, name in SCORES.items():
        lines.append(f"[{name}]")
        lines.append(f"  전체 10초 창: {fmt(compare(ws[ws.label == 0][k], ws[ws.label == 1][k]))}")
        for p, s in ws.groupby("phase"):
            lines.append(f"  {p}: {fmt(compare(s[s.label == 0][k], s[s.label == 1][k]))}")
        a, b = cyc[cyc.label == 0][f"{k}_lp_mean"], cyc[cyc.label == 1][f"{k}_lp_mean"]
        lines.append(f"  세탁 회차 단위 (평균 -log10 p): {fmt(compare(a, b))}")
        o = cyc.groupby("label")[f"{k}_out"].mean()
        lines.append(f"  정상 99.5% 밖으로 나간 10초 창 비율: 정상 회차 평균 {100 * o[0]:.2f}%, 고장 회차 평균 {100 * o[1]:.1f}%")
        lines.append("")
    text = "\n".join(lines)
    (res / f"summary_{groups}단계.txt").write_text(text, encoding="utf-8")
    print(text)
    figures(ws, cyc, thr, groups, FIG / "unsupervised")
    print(f"저장: {res}, {FIG / 'unsupervised'}")


if __name__ == "__main__":
    main()
