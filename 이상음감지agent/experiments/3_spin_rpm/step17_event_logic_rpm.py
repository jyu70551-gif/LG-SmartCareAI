"""STEP 17. 정리한 전체 로직(②-b → ②+ 중복 집계 → ⑤ 반복 집계)에 회전 속도 경로를 실제로 흘려보내기.

입력: step15 정속 구간(소리 전용, 시간축 CNN 구간) — 판정 규칙은 step13과 같다(2단계, 조건 단위 5겹 교차검증).
  ②-b  정속 구간마다 느림 지수 = rpm / 공칭 단계 rpm (공칭 단계·기준선은 학습 묶음에서만)
       세탁 1회의 중앙값 < 기준선 → 이 세탁은 '느린 탈수'. 정속 구간이 없으면 보류.
  ②+   느린 탈수 세탁 1회 = 사건 1건, count = 기준선 미만인 정속 구간 수 (중복 집계)
  ⑤    기기별로 세탁 시작 시각 순서대로 RepeatCounter(N, T)에 넣어 고장 의심 알림 시점을 본다.
출력: outputs/step17_report.txt, outputs/step17_events.csv
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from common import OUT, AUDIO_META
from step11_rpm_analysis import centers_from, MIN_SHARP, MIN_DUR
from events import Detection, cycle_events, RepeatCounter

SOUND = "slow_spin"

if __name__ == "__main__":
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am = am.set_index("cycle"); am = am[am.machine.str.contains("BWM5381")]
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None)
    am["key"] = am.program_name + "|" + am.program_heat.astype(str) + "|" + am.target_load.astype(str)
    am["faulty"] = (am.state == "faulty").astype(int)

    pa = pd.read_csv(OUT / "step15_plateaus.csv")
    pa = pa[(pa.end - pa.start >= MIN_DUR) & (np.abs(pa.rpm / 1500 - 1) > 0.01)]
    t1 = pa[pa.sharp >= MIN_SHARP]
    t2 = pa[(pa.sharp >= 10) & (pa.sharp < MIN_SHARP) & ~pa.cycle.isin(t1.cycle)]
    p = pd.concat([t1, t2])
    m = am[am.index.isin(p.cycle)]

    # ②-b: 조건 단위 5겹 교차검증으로 정속 구간별 느림 지수·세탁별 판정
    rows = []
    for tr, te in GroupKFold(5).split(m, m.faulty, m.key):
        trc, tec = m.index[tr], m.index[te]
        C = centers_from(t1[t1.cycle.isin(trc[m.faulty.iloc[tr] == 0])].rpm.values, min_n=5)

        def ratios(q):
            near = np.abs(q.rpm.values[:, None] / C[None] - 1)
            return q.assign(ratio=q.rpm / C[near.argmin(1)])[near.min(1) < 0.03]
        r_tr = ratios(t1[t1.cycle.isin(trc)]); s_tr = r_tr.groupby("cycle").ratio.median()
        f_tr = m.loc[s_tr.index].faulty
        thr = (s_tr[f_tr == 0].median() + s_tr[f_tr == 1].median()) / 2
        rows.append(ratios(p[p.cycle.isin(tec)]).assign(thr=thr))
    q = pd.concat(rows)
    cyc = q.groupby("cycle").agg(score=("ratio", "median"), thr=("thr", "first"))
    cyc["slow"] = cyc.score < cyc.thr

    # ②+ 중복 집계 → 사건, ⑤ 반복 집계
    ev_rows = []
    for unit, name in [("new", "정상기"), ("faulty", "고장기")]:
        log(f"\n[{name}] 세탁 {int((am.state == unit).sum())}회 (판정 보류 포함, 시간 순)")
        order = am[am.state == unit].sort_values("t")
        for N, T in [(1, 14), (2, 14), (3, 14), (3, 7), (5, 30)]:
            rc = RepeatCounter(n=N, t_days=T); alerts = []
            for k, (cid, r) in enumerate(order.iterrows()):
                if cid not in cyc.index or not cyc.loc[cid, "slow"]:
                    continue                                    # 정상 판정 또는 보류 → 사건 없음
                g = q[q.cycle == cid]
                dets = [Detection(x.start, x.end, SOUND if x.ratio < x.thr else "normal", "배수") for x in g.itertuples()]
                for ev in cycle_events(cid, r.t, dets):
                    a = rc.add(ev)
                    if (N, T) == (3, 14):
                        ev_rows.append(dict(unit=name, cycle=cid, started=r.t, count=ev.count, alert=a is not None))
                    if a:
                        alerts.append((k + 1, r.t.date(), len(a["evidence"])))
            first = alerts[0] if alerts else None
            log(f"  N={N}, T={T}일: 고장 의심 알림 {len(alerts)}회"
                + (f", 첫 알림 = {first[0]}번째 세탁({first[1]}), 근거 세탁 {first[2]}회" if first else ""))
    ev = pd.DataFrame(ev_rows)
    log("\n[②+ 중복 집계] 느린 탈수 사건의 세탁당 발생 횟수(느린 정속 구간 수)")
    for u, g in ev.groupby("unit"):
        log(f"  {u}: 사건 {len(g)}건, 발생 횟수 중앙값 {g['count'].median():.0f} (최소 {g['count'].min()}, 최대 {g['count'].max()})")
    log(f"\n세탁 판정: 정상기 느림 {int(cyc.loc[cyc.index.isin(am[am.state == 'new'].index)].slow.sum())}"
        f" / 고장기 느림 {int(cyc.loc[cyc.index.isin(am[am.state == 'faulty'].index)].slow.sum())}"
        f"  (판정 {len(cyc)}, 보류 {len(am) - len(cyc)})")
    ev.to_csv(OUT / "step17_events.csv", index=False, encoding="utf-8-sig")
    (OUT / "step17_report.txt").write_text("\n".join(lines), encoding="utf-8")
