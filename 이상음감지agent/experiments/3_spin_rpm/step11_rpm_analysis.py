"""STEP 11. 소리로 추정한 탈수 rpm 분석 — 고장기가 정말 느린가?

입력: outputs/step10_plateaus.csv (소리만으로 찾은 정속 구간과 rpm)
  1) 공칭 단계: 정상기 정속 rpm을 2% 간격으로 묶은 중심값들 (예: 600, 800, 960, 1120 ...)
  2) 느림 지수 = rpm / 가장 가까운 공칭 단계 (±3% 안일 때만)
     사이클 점수 = 그 사이클 정속 구간들의 느림 지수 중앙값
  3) 비교: 정상 vs 고장 AUC, 같은 조건 짝, 시기 대조(같은 기기 앞/뒤 절반)
  ※ 1500rpm(25Hz) 부근은 전원 험 배음과 겹쳐 제외
  4) 검증(센서는 여기서만): 소리로 찾은 정속 구간이 센서 탈수 라벨 안에 있는 비율
출력: outputs/step11_report.txt, outputs/figures/rpm_by_step.png
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, matplotlib
from sklearn.metrics import roc_auc_score
from scipy.stats import binomtest
from common import OUT, AUDIO_META, cycle_files
from step02_align_audio_sensor import load_sensor

matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False

MIN_SHARP, MIN_DUR = 15, 20


def centers_from(rpm, tol=0.02, min_n=8):
    """정렬된 rpm을 앞 값 대비 tol 이내면 같은 묶음으로."""
    v = np.sort(rpm); groups, cur = [], [v[0]]
    for r in v[1:]:
        if r / cur[-1] - 1 < tol:
            cur.append(r)
        else:
            groups.append(cur); cur = [r]
    groups.append(cur)
    return np.array([np.median(g) for g in groups if len(g) >= min_n])


if __name__ == "__main__":
    p = pd.read_csv(OUT / "step10_plateaus.csv")
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    p = p.join(am.set_index("cycle")[["state", "program_name", "program_heat", "target_load", "timestamp"]], on="cycle")
    p["dur"] = p.end - p.start
    p = p[(p.sharp >= MIN_SHARP) & (p.dur >= MIN_DUR)].copy()
    p["key"] = p.program_name + "|" + p.program_heat.astype(str) + "|" + p.target_load.astype(str)

    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    # 25Hz(=1500rpm)는 배음이 전원 험(50·100Hz)과 겹쳐 회전이 아닌 험을 잡으므로 제외
    p = p[np.abs(p.rpm / 1500 - 1) > 0.01].copy()
    C = centers_from(p[p.state == "new"].rpm.values)
    log("공칭 단계(정상기 정속 rpm 묶음 중심): " + ", ".join(f"{c:.0f}" for c in C))
    near = np.abs(p.rpm.values[:, None] / C[None] - 1)
    p["step"] = C[near.argmin(1)]
    p["ratio"] = p.rpm / p.step
    p = p[near.min(1) < 0.03]
    log(f"정속 구간: 정상기 {int((p.state == 'new').sum())}, 고장기 {int((p.state == 'faulty').sum())} "
        f"(사이클 {p.cycle.nunique()})")

    log("\n[1] 단계별 rpm 중앙값 (정상기 / 고장기, 비율)")
    for s in C:
        g = p[p.step == s].groupby("state").rpm
        if {"new", "faulty"} <= set(g.groups):
            n, f = g.median()["new"], g.median()["faulty"]
            log(f"  {s:6.0f}단계  정상 {n:7.1f} (n={g.size()['new']:3d})  고장 {f:7.1f} (n={g.size()['faulty']:3d})  비율 {f / n:.4f}")

    cyc = p.groupby("cycle").agg(score=("ratio", "median"), state=("state", "first"), key=("key", "first"),
                                 t=("timestamp", "first"), n=("ratio", "size"))
    cyc["faulty"] = (cyc.state == "faulty").astype(int)
    auc = roc_auc_score(cyc.faulty, -cyc.score)
    log(f"\n[2] 사이클 느림 지수로 정상 vs 고장 구분: AUC {auc:.3f} (사이클 {len(cyc)})")
    log(f"  느림 지수 중앙값: 정상 {cyc[cyc.faulty == 0].score.median():.4f} / 고장 {cyc[cyc.faulty == 1].score.median():.4f}")
    thr = (cyc[cyc.faulty == 0].score.median() + cyc[cyc.faulty == 1].score.median()) / 2
    acc = ((cyc.score < thr) == cyc.faulty).mean()
    log(f"  기준선 {thr:.4f} (두 중앙값의 가운데) 단일 규칙 정확도 {acc:.3f}")

    kk = cyc.groupby(["key", "state"]).score.median().unstack().dropna()
    d = (kk["faulty"] - kk["new"]).values
    log(f"\n[3] 같은 조건 짝 ({len(kk)} 조건): 고장기가 더 느림 {int((d < 0).sum())}/{len(d)}, "
        f"차이 중앙값 {np.median(d) * 100:+.2f}%  부호검정 p={binomtest(int((d < 0).sum()), len(d)).pvalue:.2g}")

    log("\n[4] 시기 대조 — 같은 기기 앞 절반 vs 뒤 절반 (고장 신호라면 차이가 없어야 함)")
    for st, name in [("new", "정상기"), ("faulty", "고장기")]:
        c = cyc[cyc.state == st].sort_values("t")
        late = np.r_[np.zeros(len(c) // 2), np.ones(len(c) - len(c) // 2)]
        a = roc_auc_score(late, c.score)
        log(f"  {name}: 앞 {c.score.iloc[:len(c)//2].median():.4f} / 뒤 {c.score.iloc[len(c)//2:].median():.4f}  "
            f"AUC {max(a, 1 - a):.3f}")

    # [5] 센서 검증: 정속 구간이 탈수 라벨 안에 있는 비율 (정렬 lag 사용)
    al = pd.read_csv(OUT / "alignment.csv").set_index("cycle"); cf = cycle_files()
    inside = []
    for cid, g in p.groupby("cycle"):
        if not al.loc[cid].ok:
            continue
        S = load_sensor(cf[cid][1]); lag = int(al.loc[cid].lag); lab = S.centrifuge_label.values
        for r in g.itertuples():
            a, b = max(0, r.start - lag), min(len(lab), r.end - lag)
            if b > a:
                inside.append(lab[a:b].mean())
    log(f"\n[5] 검증: 소리로 찾은 정속 구간 중 센서 탈수 라벨과 겹치는 시간 비율 평균 {np.mean(inside):.3f} "
        f"(절반 이상 겹치는 구간 {np.mean(np.array(inside) > 0.5):.3f})")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    for i, s in enumerate(C):
        for j, (st, col) in enumerate([("new", "tab:blue"), ("faulty", "tab:red")]):
            v = p[(p.step == s) & (p.state == st)].ratio.values
            ax.scatter(i + (j - 0.5) * 0.3 + np.random.default_rng(0).uniform(-.08, .08, len(v)), (v - 1) * 100,
                       s=8, alpha=.5, color=col, label=("정상기" if st == "new" else "고장기") if i == 0 else None)
    ax.axhline(0, color="gray", lw=.8); ax.set_xticks(range(len(C))); ax.set_xticklabels([f"{c:.0f}" for c in C])
    ax.set_xlabel("탈수 단계 (정상기 기준 rpm)"); ax.set_ylabel("단계 대비 속도 차이 (%)")
    ax.set_title("소리만으로 추정한 탈수 정속 rpm — 고장기는 모든 단계에서 약 1% 느리다"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "figures" / "rpm_by_step.png", dpi=110)
    (OUT / "step11_report.txt").write_text("\n".join(lines), encoding="utf-8")
