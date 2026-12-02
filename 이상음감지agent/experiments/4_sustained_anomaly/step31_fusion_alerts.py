"""STEP 31. 종합 판정(⑤ 반복 집계) — 회전 속도(②-b)와 지속 이상음(②-c)을 묶어 기기별 '고장 의심' 알림 시점 비교.

입력
  ②-b 탈수 느림: step20_cycles.csv. 정상기 = 자기 기준선(test A), 고장기 = 같은 모델 정상기 기준(test C, 모델 기준 rpm)
  ②-c 지속 이상음: step30 정책 ③+②(코스 인식 + 기준 재수집)로 다시 계산, 사건 단계(급수/세탁/배수) 기록
규칙 (⑤: T=14일 안에 N=3회 세탁)
  A 회전만  : 탈수 느림 세탁이 반복
  B 소리만  : ②-c 사건 세탁이 반복 (단계 무관)
  C 종합    : A 이거나, '드럼 관련 단계(세탁·배수) ②-c 사건 + 그 세탁 탈수 느림'이 반복
측정: 정상기 3대의 고장 의심 알림 수(=오경보), 고장기 첫 알림이 몇 번째 세탁·며칠째인지
출력: outputs/step31_report.txt
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd
from datetime import timedelta
from common import OUT, AUDIO_META
from step23b_course_baseline_events import load, runs
from step30_baseline_policy import simulate, M
from sound_judge import STAGES

N, T = 3, 14
UNITS = {"becken_BWM5381IX": ("becken 정상", "A"), "KUNFT_KWM5316": ("KUNFT 정상", "A"),
         "KUBO-1_KBWM8321": ("KUBO 정상", "A"), "becken-flt_BWM5381IX": ("becken 고장(모델 기준선)", "C")}


def alerts(times, flags):
    """시간순 (시각, 사건여부) → 알림이 난 인덱스 목록 (한 번 알림 후 같은 규칙은 재알림 안 함 = events.py와 같음)."""
    hist, out = [], []
    for i, (t, f) in enumerate(zip(times, flags)):
        if not f: continue
        hist.append(t)
        if len([h for h in hist if t - h <= timedelta(days=T)]) >= N and not out:
            out.append(i)
    return out


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    rp = pd.read_csv(OUT / "step20_cycles.csv", encoding="utf-8-sig")
    log(f"종합 판정: ⑤ 반복 기준 N={N}회 / T={T}일, ②-c = 코스 인식+기준 재수집, 지속 {M * 3}초")
    for mch, (unit, test) in UNITS.items():
        order = sorted([c for c in am[am.machine == mch].index if (OUT / "dense" / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        res = simulate(order, am.program_name.to_dict(), "③+②")
        slow = rp[(rp.unit == unit) & (rp.test == test) & (rp.role == "judge")].set_index("cycle").slow.astype(bool).to_dict()
        rows = []
        for c in order:
            role, mdl, ev = res[c]
            stg = set()
            if role == "judge" and ev:
                F, S, st = load(c)
                sc = mdl.score(F.astype(np.float64), np.array(STAGES, dtype=object)[st])
                stg = {STAGES[r["st"]] for r in runs(sc > 1, S, st) if r["n"] >= M}
            s = slow.get(c, False)
            rows.append(dict(cycle=c, t=am.loc[c, "t"], slow=s, sound=bool(stg), drum=bool(stg & {"세탁", "배수"})))
        R = pd.DataFrame(rows)
        rules = {"A 회전만": R.slow, "B 소리만": R.sound, "C 종합": R.slow | (R.drum & R.slow)}
        rules["C 종합"] = R.slow | (R.drum & R.slow.rolling(3, min_periods=1).max().astype(bool))
        log(f"\n[{unit}] 세탁 {len(R)} | 탈수 느림 세탁 {int(R.slow.sum())}, ②-c 사건 세탁 {int(R.sound.sum())} (드럼 단계 {int(R.drum.sum())})")
        for name, f in rules.items():
            a = alerts(list(R.t), list(f))
            if a:
                i = a[0]; d = (R.t[i] - R.t[0]).days
                log(f"  {name}: 고장 의심 알림 있음 → 첫 알림 {i + 1}번째 세탁 (측정 시작 {d}일째)")
            else:
                log(f"  {name}: 고장 의심 알림 없음")
    (OUT / "step31_report.txt").write_text("\n".join(lines), encoding="utf-8")
