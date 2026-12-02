"""코스별 기준 시험: ThinQ에서 세탁 코스를 받으면(2026-12-02 확인) 코스마다 기준을 따로 두는 게 나은가.

LARCO는 세탁마다 코스(program_name: cotton, eco, wool, synthetic ...)가 기록돼 있어 그대로 ThinQ 코스 대신 쓴다.
  지금                    : 전체 기준 하나 (누적 기준 + 재수집)
  코스별 기준(3회)          : 같은 코스 기준 세탁이 3회 이상이면 그 코스 기준. 처음 쓰는 코스의 처음 3회는 '새 코스 배우는 중'
                             → 1차 결과: 코스마다 기준이 3~7회뿐이라 너무 좁아 정상 사건 29%·잘못된 알림 2회
  새 코스 1회만 배우기       : 판정은 전체 기준, 처음 쓰는 코스의 첫 세탁만 알림 없이 넘김
                             → 2차: becken 사건 6→0%였지만 배우는 세탁을 기준 갱신에서 빼 KUBO 잘못된 알림 1회
  새 코스 1회만 알림 없음(3차): 처음 쓰는 코스의 첫 세탁도 판정·기준 갱신은 평소대로, 알림·반복 집계만 제외
  자주 쓰는 코스만(7회)+새 코스 1회 : 기준 세탁 7회 이상 쌓인 코스만 코스 기준, 나머지는 전체 기준
측정: 정상기 3대 판정 비율·새 코스 배우는 세탁 수·사건 %·주의·고장 의심(잘못된 알림), 합성 고장 4종 탐지(0 / -6 dB, 정상기 판정 세탁에 섞어
      그 세탁을 판정한 모델로), 고장기 알림
실행: python tools/course_baseline_test.py [기기·시나리오당 세탁 수=10]   출력: outputs/results/course_baseline.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from soundcare.config import RESULTS, AUDIO_META, DENSE_DIR, CACHE
from soundcare.features import load_cached
from soundcare.events import sustained_events
from soundcare.monitor import WasherMonitor
from soundcare.level import load_level
from soundcare.reference import cached_plateaus, rpm_reference
sys.argv = sys.argv[:2]
import tune_event_length as tel

MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321", "becken-flt_BWM5381IX"]
VARIANTS = {"전체 기준(지금)": (False, 3, 3), "새 코스 1회만 알림 없음": (True, 10 ** 6, 1)}   # (course_aware, course_min, course_learn)

if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); seg = pd.read_csv(CACHE / "segments.csv"); model_rpm = rpm_reference("becken_BWM5381IX")
    order = {m: sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"]) for m in MACHINES}
    for m in MACHINES[:3]:
        vc = am.loc[order[m]].program_name.value_counts()
        log(f"{m}: 코스 {len(vc)}개 — " + ", ".join(f"{k} {v}" for k, v in vc.items()))
    print("합성 고장 섞는 중...", flush=True)
    DUM = {m: tel.dummies(m, order[m][7:], seg, pl) for m in MACHINES[:3]}
    rows = []
    for v, (ca, cmin, clearn) in VARIANTS.items():
        for m in MACHINES:
            mon = WasherMonitor(rpm_model_centers=model_rpm if "flt" in m else None, safety=True, course_aware=ca, course_min=cmin, course_learn=clearn)
            recs, used, role = [], {}, {}
            for c in order[m]:
                course = am.loc[c, "program_name"]
                F, S, st = load_cached(c); used[c] = mon.sound.model_for(course) if mon.sound.model is not None else None
                r = mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values, load_level(c), course)
                recs.append(r); role[c] = r["sound_role"]
            R = pd.DataFrame(recs); J = R[R.sound_role == "judge"]
            al = [x for a in R.alerts for x in a]
            r = dict(variant=v, machine=m, 판정=len(J) / len(R) * 100, 새코스배움=int((R.sound_role == "course_learn").sum()),
                     사건=J.sound_events.map(bool).mean() * 100, 큰소리=J.level_events.map(bool).mean() * 100,
                     주의=sum(x.startswith("주의") and "탈수" not in x for x in al),
                     고장의심=sum(x.startswith("고장 의심") and "탈수" not in x for x in al),
                     알림내용="; ".join(f"{i + 1}번째 {x.split('→')[0].strip()}" for i, a in enumerate(R.alerts) for x in a if x.startswith("고장 의심")) or "-")
            if m in DUM:
                det = {}
                for d in DUM[m]:
                    key = (d["kor"], d["snr"])
                    if role.get(d["wash"]) != "judge" or len(det.get(key, [])) >= tel.N_DET:
                        continue
                    ev = sustained_events(used[d["wash"]].score(d["F"], d["st"]), d["S"], d["st"])
                    det.setdefault(key, []).append(any(x < d["t0"] + d["L"] and y > d["t0"] for x, y, _ in ev))
                r.update({f"{k}@{s}": np.mean(x) * 100 for (k, s), x in det.items()})
            rows.append(r)
            print(f"  [{v}] {m}: 판정 {r['판정']:.0f}% 새코스 {r['새코스배움']} 사건 {r['사건']:.0f}% 큰소리 {r['큰소리']:.0f}% 주의 {r['주의']} 고장의심 {r['고장의심']}", flush=True)
    D = pd.DataFrame(rows); D.to_csv(RESULTS / "course_baseline.csv", index=False, encoding="utf-8-sig")
    det_cols = [c for c in D.columns if "@" in c]
    N = D[~D.machine.str.contains("flt")]
    log("\n[정상기 3대] 판정·사건은 평균 %, 새 코스 배움·주의·고장 의심은 합계")
    log(N.groupby("variant", sort=False)[["판정", "사건", "큰소리"]].mean().join(
        N.groupby("variant", sort=False)[["새코스배움", "주의", "고장의심"]].sum()).round(1).to_string())
    log("\n[기기별]"); log(N.set_index(["variant", "machine"])[["판정", "새코스배움", "사건", "큰소리", "주의", "고장의심"]].round(0).to_string())
    log("\n[합성 고장 탐지 %, 정상기 3대 평균 (판정 세탁만)]"); log(N.groupby("variant", sort=False)[det_cols].mean().round(0).to_string())
    log("\n[고장기 becken-flt 고장 의심 알림]")
    for r in D[D.machine.str.contains("flt")].itertuples():
        log(f"  {r.variant}: {r.알림내용}")
    (RESULTS / "course_baseline.txt").write_text("\n".join(lines), encoding="utf-8")
