"""STEP 9. 탈수 재시도 패턴 (BWM5381IX 정상기 vs 고장기).

탈수 라벨 구간마다 (오디오 저음 / 센서 전력 각각, 구간 자체 기준선):
  retries     고속 회전 전, 오디오 저음(<300Hz, 5초 중앙값)이 중간선을 3초 이상 넘었다 떨어진 횟수
  settle_s    배수 시작 → 고속 회전(저음 > 상단선)이 60초 이상 유지되기 시작한 시점까지
  spin_label_s 센서 탈수 라벨 길이
  중간선/상단선 = 사이클별 세탁 중 저음 중앙값(lo)과 탈수 중 95퍼센타일(hi) 사이의 50% / 75%
비교:
  [A] 같은 조건(program|heat|load) 짝: 고장기 − 정상기 차이의 부호 검정
  [B] 시기 대조: 같은 기기 안 앞 절반 vs 뒤 절반
출력: outputs/step09_spin_phases.csv, outputs/step09_report.txt, outputs/figures/spin_retry.png
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, matplotlib
from scipy.stats import binomtest, mannwhitneyu
from scipy.ndimage import median_filter
from common import cycle_files, OUT, AUDIO_META, BAND_EDGES
from step02_align_audio_sensor import load_sensor
from step03_stage_segments import runs, fill_gaps, to_audio

matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False

BC = np.sqrt(BAND_EDGES[:-1] * BAND_EDGES[1:] + 1)
METRICS = ["retries", "retries_power", "settle_s", "settle_power_s", "spin_label_s"]


def retry_metrics(x):
    """탈수 구간 안의 1초 신호 x → (재시도 횟수, 안착까지 초, 안착 여부).
    기준선 = 그 구간의 5·95 퍼센타일 사이 50% (녹음 크기·기기 차이에 무관).
    안착 = 기준선 위로 60초 이상 유지되기 시작한 시점, 재시도 = 그 전 3~59초짜리 상승."""
    lo, hi = np.nanpercentile(x, 5), np.nanpercentile(x, 95)
    above = np.nan_to_num(x, nan=-1e9) > lo + 0.5 * (hi - lo)
    rr = [(a, b) for a, b, c in runs(above.astype(int)) if c == 1]
    sustained = [a for a, b in rr if b - a >= 60]
    settle = sustained[0] if sustained else len(x)
    retries = sum(1 for a, b in rr if b - a >= 3 and a < settle and b - a < 60)
    return retries, settle, bool(sustained)


def spin_phases(cid, flac, sens, lag):
    S = load_sensor(sens)
    A = np.load(OUT / "band_energy" / f"{cid}.npy").astype(np.float32)
    lf = to_audio(median_filter(A[:, BC < 300].mean(1), 5), -lag, len(S), np.nan)  # 오디오 → 센서 시간축
    pw = median_filter(S.power.values, 5)
    spin = S.centrifuge_label.values == 1
    segs = [(s, e) for s, e, c in runs(fill_gaps(spin, 30).astype(int)) if c == 1 and e - s >= 60]
    rows = []
    for k, (s, e) in enumerate(segs):
        x = lf[s:e]
        if np.isnan(x).mean() > 0.2:
            continue
        ra, sa, oka = retry_metrics(x)
        rp, sp, okp = retry_metrics(pw[s:e])
        rows.append(dict(cycle=cid, phase=k, n_phases=len(segs), spin_label_s=e - s,
                         retries=ra, settle_s=sa, reached=oka,
                         retries_power=rp, settle_power_s=sp, reached_power=okp))
    return rows


def sign_test(d):
    d = d[d != 0]
    return binomtest(int((d > 0).sum()), len(d)).pvalue if len(d) else np.nan


if __name__ == "__main__":
    al = pd.read_csv(OUT / "alignment.csv").set_index("cycle")
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am = am.set_index("cycle")
    rows = []
    for cid, (flac, sens) in cycle_files().items():
        if "BWM5381" not in cid or not al.loc[cid].ok:
            continue
        rows += spin_phases(cid, flac, sens, int(al.loc[cid].lag))
    df = pd.DataFrame(rows).join(am[["state", "program_name", "program_heat", "target_load", "timestamp"]], on="cycle")
    df["key"] = df.program_name + "|" + df.program_heat.astype(str) + "|" + df.target_load.astype(str)
    df.to_csv(OUT / "step09_spin_phases.csv", index=False, encoding="utf-8-sig")

    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    log(f"탈수 단계 수: 정상기 {int((df.state == 'new').sum())}, 고장기 {int((df.state == 'faulty').sum())}  "
        f"(사이클 {df.cycle.nunique()})")
    log("\n[전체 분포] 중앙값 (평균)")
    for m in METRICS:
        g = df.groupby("state")[m]
        log(f"  {m:13s} 정상기 {g.median()['new']:.0f} ({g.mean()['new']:.1f})  /  고장기 {g.median()['faulty']:.0f} ({g.mean()['faulty']:.1f})")
    log(f"  재시도 ≥5회인 탈수 비율: 정상기 {(df[df.state == 'new'].retries >= 5).mean():.2f} / 고장기 {(df[df.state == 'faulty'].retries >= 5).mean():.2f}")

    # [A] 같은 조건 짝: 사이클 평균끼리, 조건 안에서 고장기 평균 − 정상기 평균
    cyc = df.groupby(["cycle", "state", "key"])[METRICS].mean().reset_index()
    kk = cyc.groupby(["key", "state"])[METRICS].mean().unstack("state").dropna()
    log(f"\n[A] 같은 조건 짝 비교 ({len(kk)} 조건): 고장기 − 정상기")
    for m in METRICS:
        d = (kk[(m, "faulty")] - kk[(m, "new")]).values
        log(f"  {m:13s} 차이 중앙값 {np.median(d):+.1f}  고장기가 더 큼 {int((d > 0).sum())}/{int((d != 0).sum())}  부호검정 p={sign_test(d):.3g}")

    log("\n[B] 시기 대조: 같은 기기 앞 절반 vs 뒤 절반 (Mann-Whitney p)")
    for st, name in [("new", "정상기"), ("faulty", "고장기")]:
        c = cyc[cyc.state == st].join(am.timestamp, on="cycle").sort_values("timestamp")
        early, late = c.iloc[: len(c) // 2], c.iloc[len(c) // 2:]
        for m in METRICS:
            p = mannwhitneyu(early[m], late[m]).pvalue
            log(f"  {name} {m:13s} 앞 {early[m].median():.1f} / 뒤 {late[m].median():.1f}  p={p:.3g}")

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, m, t in zip(axs, ["retries", "settle_s", "spin_label_s"], ["재시도 횟수 (오디오)", "안착 시간 (초, 오디오)", "탈수 라벨 길이 (초)"]):
        ax.boxplot([df[df.state == "new"][m], df[df.state == "faulty"][m]], tick_labels=["정상기", "고장기"])
        ax.set_title(t)
    fig.suptitle("BWM5381IX 탈수 단계별 재시도 지표"); fig.tight_layout()
    fig.savefig(OUT / "figures" / "spin_retry.png", dpi=100)
    (OUT / "step09_report.txt").write_text("\n".join(lines), encoding="utf-8")
