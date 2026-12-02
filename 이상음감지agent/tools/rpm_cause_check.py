"""탈수 느림 원인 점검: 정상 세탁기에서 빨래 무게·사용 기간에 따라 탈수 rpm이 느려지나 (LARCO).

세탁마다 설정 탈수 속도(메타 rpm)와 가장 가까운 정속 구간 rpm을 고르고, 비율 = 측정 / 설정.
  - 무게: actual_weight(kg)와 비율의 관계 (기기 안 상관, 1 kg당 변화 %)
  - 사용 기간: 첫 세탁부터 지난 일수와 비율의 관계 (1개월당 변화 %)
  - 설정보다 1% 넘게 느린 세탁의 비율
  - 같은 모델 고장기(becken-flt)와 비교
실행: python tools/rpm_cause_check.py   출력: outputs/results/rpm_cause_check.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from soundcare.config import RESULTS, AUDIO_META
from soundcare.reference import cached_plateaus

MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321", "becken-flt_BWM5381IX"]

if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); rows = []
    for c, g in pl.groupby("cycle"):
        if c not in am.index or not am.loc[c, "rpm"] > 0:
            continue
        s = float(am.loc[c, "rpm"]); r = g.rpm.values[np.argmin(np.abs(g.rpm.values - s))]
        if abs(r / s - 1) > 0.15:          # 다른 rpm 단계(헹굼 탈수 등)만 잡힌 세탁은 제외
            continue
        rows.append(dict(cycle=c, machine=am.loc[c, "machine"], set=s, rpm=r, ratio=(r / s - 1) * 100,
                         kg=am.loc[c, "actual_weight"], t=am.loc[c, "t"]))
    D = pd.DataFrame(rows)
    log("탈수 rpm 원인 점검 (LARCO). 값 = (측정 정속 rpm / 설정 탈수 rpm - 1) %")
    for m in MACHINES:
        g = D[D.machine == m].sort_values("t")
        if g.empty:
            continue
        days = (g.t - g.t.iloc[0]).dt.total_seconds() / 86400
        k = g.kg.notna()
        rk, pk = spearmanr(g.kg[k], g.ratio[k]) if k.sum() > 5 else (np.nan, np.nan)
        rt, pt = spearmanr(days, g.ratio)
        sk = np.polyfit(g.kg[k], g.ratio[k], 1)[0] if k.sum() > 5 else np.nan
        st = np.polyfit(days, g.ratio, 1)[0] * 30
        log(f"\n[{m}] 세탁 {len(g)}회, 기간 {days.iloc[-1]:.0f}일, 무게 {g.kg.min():.1f}~{g.kg.max():.1f} kg, 설정 rpm {sorted(g.set.unique().astype(int))}")
        log(f"  측정/설정 차이: 중앙값 {g.ratio.median():+.2f}%, 범위 {g.ratio.min():+.2f} ~ {g.ratio.max():+.2f}%, 1% 넘게 느림 {np.mean(g.ratio < -1) * 100:.0f}%")
        log(f"  무게: 1 kg당 {sk:+.3f}%  (순위 상관 {rk:+.2f}, p={pk:.2f})")
        log(f"  사용 기간: 1개월당 {st:+.3f}%  (순위 상관 {rt:+.2f}, p={pt:.2f})")
        for lo, hi in [(0, 3), (3, 6), (6, 99)]:
            q = g[(g.kg >= lo) & (g.kg < hi)]
            if len(q):
                log(f"    무게 {lo}~{hi if hi < 99 else ''} kg: {len(q)}회, 중앙값 {q.ratio.median():+.2f}%")
    D.to_csv(RESULTS / "rpm_cause_check.csv", index=False, encoding="utf-8-sig")
    (RESULTS / "rpm_cause_check.txt").write_text("\n".join(lines), encoding="utf-8")


def tier_check(log):
    """같은 rpm 단계 안에서: 정상기 자기 단계 중심 대비 차이 vs 무게·기간, 고장기는 같은 모델 정상기 중심 대비."""
    from soundcare.rpm import centers_from, clean_rpms
    from soundcare.config import RPM_SLOW
    D = pd.read_csv(RESULTS / "rpm_cause_check.csv", parse_dates=["t"]); pl = cached_plateaus()
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False); am = am.set_index("cycle")
    log("\n\n[같은 단계 안] 기기의 rpm 단계 중심(정상기는 자기 전체, 고장기는 같은 모델 정상기)에 대한 차이 %")
    for m in MACHINES:
        ref = "becken_BWM5381IX" if "flt" in m else m
        C = centers_from(clean_rpms(pl[pl.cycle.isin(am[am.machine == ref].index)].rpm.values))
        rows = []
        for c, g in pl[pl.cycle.isin(am[am.machine == m].index)].groupby("cycle"):
            r = clean_rpms(g.rpm.values)
            if not len(r):
                continue
            near = np.abs(r[:, None] / C[None] - 1); ok = near.min(1) < 0.03
            if ok.any():
                rows.append(dict(kg=am.loc[c, "actual_weight"], t=pd.to_datetime(am.loc[c, "timestamp"]).tz_localize(None),
                                 d=(np.median(r[ok] / C[near[ok].argmin(1)]) - 1) * 100))
        g = pd.DataFrame(rows).sort_values("t"); days = (g.t - g.t.iloc[0]).dt.total_seconds() / 86400; k = g.kg.notna()
        rk, pk = spearmanr(g.kg[k], g.d[k]); rt, pt = spearmanr(days, g.d)
        log(f"  {m}: 단계 중심 {np.round(C).astype(int).tolist()}")
        log(f"     차이 중앙값 {g.d.median():+.2f}%, 0.5% 넘게 느림 {np.mean(g.d < (RPM_SLOW - 1) * 100) * 100:.0f}% ({len(g)}회)")
        log(f"     무게 1 kg당 {np.polyfit(g.kg[k], g.d[k], 1)[0]:+.3f}% (상관 {rk:+.2f}, p={pk:.2f}) / 1개월당 {np.polyfit(days, g.d, 1)[0] * 30:+.3f}% (상관 {rt:+.2f}, p={pt:.2f})")


if __name__ == "__main__":
    tier_check(log)
    (RESULTS / "rpm_cause_check.txt").write_text("\n".join(lines), encoding="utf-8")
