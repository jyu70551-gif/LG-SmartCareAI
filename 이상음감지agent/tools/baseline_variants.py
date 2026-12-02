"""②-c 자기 기준선 구성 비교: (처음 기준 수집 세탁 수, 누적에 더하는 사건 없던 최근 세탁 수, 다시 맞추는 간격).

설정마다 기기 4대의 모든 세탁을 최종 모니터(평소보다 큰 소리 켬, 반복 최근 5회 중 3회)에 시간순으로 넣는다.
  정상기 3대: 판정 비율, 지속 이상음 사건 %, 평소보다 큰 소리 %, 고장 의심 알림 수
  고장기: 첫 알림(종류별)
  합성 고장 4종 탐지(0 dB): 정상기 판정 세탁에 섞어 그 세탁을 판정한 기준으로 (tune_event_length와 같은 섞기)
실행: python tools/baseline_variants.py [기기·시나리오당 세탁 수=10]   출력: outputs/results/baseline_variants.txt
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
CONFIGS = [(7, 7, 5), (7, 5, 5), (5, 5, 5), (7, 5, 1), (5, 5, 1)]

if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); seg = pd.read_csv(CACHE / "segments.csv"); model_rpm = rpm_reference("becken_BWM5381IX")
    order = {m: sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"]) for m in MACHINES}
    print("합성 고장 섞는 중...", flush=True)
    DUM = {m: [d for d in tel.dummies(m, order[m][5:], seg, pl) if d["snr"] == 0] for m in MACHINES[:3]}
    rows = []
    for K, R, E in CONFIGS:
        for m in MACHINES:
            mon = WasherMonitor(rpm_model_centers=model_rpm if "flt" in m else None, safety=True, base_washes=K, recent_washes=R, refit_every=E)
            recs, used = [], {}
            for c in order[m]:
                F, S, st = load_cached(c); used[c] = mon.sound.model
                recs.append(mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values, load_level(c)))
            Rr = pd.DataFrame(recs); J = Rr[Rr.sound_role == "judge"]
            al = [f"{x.split(':')[1].split('→')[0].strip()} {i + 1}번째" for i, a in enumerate(Rr.alerts) for x in a if "고장 의심" in x]
            r = dict(설정=f"처음 {K} + 최근 {R}, {E}회마다", machine=m, 판정=len(J) / len(Rr) * 100,
                     소리사건=J.sound_events.map(bool).mean() * 100, 큰소리=J.level_events.map(bool).mean() * 100,
                     알림=len(al), 알림내용=", ".join(al) if al else "-")
            if m in DUM:
                js = set(J.wash); det = {}
                for d in DUM[m]:
                    if d["wash"] in js and len(det.get(d["kor"], [])) < tel.N_DET:
                        ev = sustained_events(used[d["wash"]].score(d["F"], d["st"]), d["S"], d["st"])
                        det.setdefault(d["kor"], []).append(any(x < d["t0"] + d["L"] and y > d["t0"] for x, y, _ in ev))
                r.update({f"{k}@0dB": np.mean(v) * 100 for k, v in det.items()})
            rows.append(r)
            print(f"  {r['설정']} {m}: 판정 {r['판정']:.0f}% 소리 {r['소리사건']:.0f}% 큰소리 {r['큰소리']:.0f}% 알림 {r['알림내용']}", flush=True)
    D = pd.DataFrame(rows); D.to_csv(RESULTS / "baseline_variants.csv", index=False, encoding="utf-8-sig")
    det = [c for c in D.columns if c.endswith("@0dB")]
    N = D[~D.machine.str.contains("flt")]
    log("②-c 자기 기준선 구성 비교 (정상기 3대 평균 %, 알림은 합계)")
    log(N.groupby("설정", sort=False)[["판정", "소리사건", "큰소리"] + det].mean().join(N.groupby("설정", sort=False).알림.sum()).round(0).to_string())
    log("\n[고장기 becken-flt 고장 의심 알림]")
    for r in D[D.machine.str.contains("flt")].itertuples():
        log(f"  {r.설정}: {r.알림내용}")
    (RESULTS / "baseline_variants.txt").write_text("\n".join(lines), encoding="utf-8")
