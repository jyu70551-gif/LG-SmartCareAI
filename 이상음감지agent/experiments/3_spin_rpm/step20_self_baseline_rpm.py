"""STEP 20. ②-b 회전 속도를 '처음 보는 세탁기'에 쓰는 방법 — 자기 기준선(설치 직후 세탁 K회) 시뮬레이션.

배경(step18): 정상기도 설계값(400·600·800…)에 딱 맞지 않는다. KUBO 596.9/795.8, KUNFT 959.5/1215.2.
  → 고정 설계값 기준은 쓸 수 없다. 대신 같은 기기 안 세탁 간 흔들림은 0.04~0.3%로 작다.
방법
  - 기기별로 세탁 시작 시각 순서. 처음 K회 세탁의 정속 구간 → 단계 중심 rpm(기준선, 이후 고정).
  - 이후 세탁: 정속 구간마다 비율 = rpm / 가장 가까운 기준 중심(±3% 안), 세탁 점수 = 비율 중앙값.
  - 점수 < 1 - DELTA 이면 '느린 탈수' 사건. ⑤ 반복 집계 RepeatCounter(N=3, T=14일).
평가
  A. 정상 3대(becken, KUBO, KUNFT) 원래 데이터 → 느린 세탁 수, 고장 의심 알림 수 (= 오탐)
  B. 정상 3대에 '세탁 j번째부터 rpm × (1 - d)'를 주입 → 첫 알림까지 걸린 세탁 수 (= 탐지 지연)
  C. 고장기를 자기 기준선으로 → 처음부터 느린 기기라 못 잡는다(한계 확인)
     고장기를 같은 모델 정상기 기준선으로 → 모델 기준선 방식(step13)과 같은 결과인지
입력: step15_plateaus.csv(BWM, 소리 전용 구간), step18_plateaus.csv(KUBO·KUNFT, 저음 에너지 후보 구간)
출력: outputs/step20_report.txt, outputs/step20_cycles.csv
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd
from common import OUT, AUDIO_META
from step11_rpm_analysis import centers_from, MIN_SHARP, MIN_DUR
from events import Detection, cycle_events, RepeatCounter

K = 5          # 기준선 세탁 수 [확인 필요]
DELTA = 0.005  # 느림 판정 폭 0.5% (알려진 고장 효과 약 1%의 절반) [확인 필요]
N, T = 3, 14
MAX_RPM = 1600       # 가정용 세탁기 탈수 상한 근처, 넘으면 배음 착시
CLUSTER_TOL = 0.006
LEARN_N = 3          # 새 단계 학습에 필요한 서로 다른 세탁 수 [확인 필요]  # 단계 묶음 허용폭 (같은 기기 세탁 간 흔들림 ≈0.1%; KUBO는 795/806 두 단계가 1.4% 차)


def load():
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None)
    am = am.set_index("cycle")
    a = pd.read_csv(OUT / "step18_plateaus.csv")
    b = pd.read_csv(OUT / "step15_plateaus.csv")
    p = pd.concat([a[["cycle", "start", "end", "sharp", "rpm"]], b[["cycle", "start", "end", "sharp", "rpm"]]])
    p = p[(p.end - p.start >= MIN_DUR) & (np.abs(p.rpm / 1500 - 1) > 0.01)]   # 1500rpm = 전원 험 착시
    t1 = p[p.sharp >= MIN_SHARP]
    t2 = p[(p.sharp >= 10) & (p.sharp < MIN_SHARP) & ~p.cycle.isin(t1.cycle)]
    p = pd.concat([t1, t2])
    p = p[p.cycle.isin(am.index)]
    p["machine"] = am.loc[p.cycle, "machine"].values
    # 배음 착시 제거: 1600rpm 초과(가정용 상한) 또는 같은 세탁 안 다른 정속 구간의 2배(±1%)
    p = p[p.rpm <= MAX_RPM]
    keep = []
    for _, g in p.groupby("cycle"):
        r = g.rpm.values
        dbl = (np.abs(r[:, None] / 2 / r[None] - 1) < 0.01).any(1)
        keep.append(g[~dbl])
    return am, pd.concat(keep)


def centers(p_base):
    v = p_base.rpm.values
    return centers_from(v, tol=CLUSTER_TOL, min_n=3) if len(v) >= 3 else np.array([])


def score_cycles(p, C):
    near = np.abs(p.rpm.values[:, None] / C[None] - 1)
    q = p.assign(ratio=p.rpm.values / C[near.argmin(1)])[near.min(1) < 0.03]
    half = (np.abs(q.rpm.values[:, None] / 2 / C[None] - 1) < 0.01).any(1)   # 기준 중심의 2배 = 배음
    q = q[~half]
    return q


def run_unit(order, p, C, base_cycles, shift=None, learn=True):
    """order: 시간순 세탁 id. shift=(j, d): j번째(0부터) 세탁부터 rpm×(1-d).
    learn: 기준선에 없는 단계(모든 중심에서 3% 밖)는 서로 다른 세탁 LEARN_N회 관찰되면 중심으로 추가.
    반환: 세탁별 표, 알림 목록(세탁 순번)."""
    C = np.array(C, float); pend = []          # [(rpm, cycle)]
    rc = RepeatCounter(n=N, t_days=T); rows, alerts = [], []
    for k, (cid, t) in enumerate(order.items()):
        if cid in base_cycles:
            rows.append(dict(cycle=cid, k=k, role="base")); continue
        g = p[p.cycle == cid]
        if shift and k >= shift[0]:
            g = g.assign(rpm=g.rpm * (1 - shift[1]))
        q = score_cycles(g, C) if len(g) and len(C) else g.iloc[:0].assign(ratio=[])
        if learn:
            new = g[~g.index.isin(q.index)] if len(C) else g
            new = new[~(np.abs(new.rpm.values[:, None] / 2 / C[None] - 1) < 0.01).any(1)] if len(C) else new
            pend += [(r, cid) for r in new.rpm]
            if pend:
                v = np.array([r for r, _ in pend]); cy = np.array([c for _, c in pend])
                for c0 in centers_from(v, tol=CLUSTER_TOL, min_n=1):
                    m = np.abs(v / c0 - 1) < CLUSTER_TOL
                    if len(set(cy[m])) >= LEARN_N and (len(C) == 0 or np.abs(c0 / C - 1).min() >= 0.03):
                        C = np.sort(np.r_[C, np.median(v[m])])
                        pend = [x for x, mm in zip(pend, m) if not mm]
                        v = np.array([r for r, _ in pend]) if pend else np.array([1.0]); cy = np.array([c for _, c in pend]) if pend else np.array([""])
        if len(q) == 0:
            rows.append(dict(cycle=cid, k=k, role="hold")); continue
        s = q.ratio.median(); slow = bool(s < 1 - DELTA)
        rows.append(dict(cycle=cid, k=k, role="judge", score=s, slow=slow, n_plateau=len(q)))
        if slow:
            dets = [Detection(x.start, x.end, "slow_spin" if x.ratio < 1 - DELTA else "normal", "배수") for x in q.itertuples()]
            for ev in cycle_events(cid, t, dets):
                if rc.add(ev):
                    alerts.append(k)
    return pd.DataFrame(rows), alerts, C


def baseline_of(order, p):
    """시간순 앞에서부터 정속 구간이 있는 세탁 K회를 기준선으로."""
    have = [c for c in order.index if c in set(p.cycle)][:K]
    return set(have), centers(p[p.cycle.isin(have)])


if __name__ == "__main__":
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    am, p = load()
    units = {"becken_BWM5381IX": "becken 정상", "KUBO-1_KBWM8321": "KUBO 정상", "KUNFT_KWM5316": "KUNFT 정상",
             "becken-flt_BWM5381IX": "becken 고장"}
    log(f"②-b 자기 기준선: 처음 {K}회 세탁(정속 구간 있는 것)으로 단계 중심 고정, 느림 = 점수 < {1-DELTA:.3f}, ⑤ N={N}, T={T}일")
    allrows = []

    log("\n[A] 원래 데이터 (정상 3대 → 알림이 나면 오탐)")
    for m, name in units.items():
        order = am[am.machine == m].sort_values("t").t
        base, C = baseline_of(order, p)
        df, al, Cf = run_unit(order, p, C, base)
        j = df[df.role == "judge"]
        log(f"  {name}: 세탁 {len(order)}, 기준선 {len(base)}, 판정 {len(j)}, 보류 {int((df.role == 'hold').sum())}, "
            f"느림 {int(j.slow.astype(bool).sum())}, 점수 중앙값 {j.score.median():.4f} (5~95% {j.score.quantile(.05):.4f}~{j.score.quantile(.95):.4f}), "
            f"고장 의심 알림 {len(al)}회" + (f" (첫 알림 {al[0]+1}번째 세탁)" if al else "")
            + f"\n      기준 중심 처음 {np.round(C).astype(int).tolist()} → 학습 후 {np.round(Cf).astype(int).tolist()}")
        allrows.append(df.assign(unit=name, test="A"))

    log("\n[B] 정상 3대에 '세탁 j번째부터 d만큼 느려짐' 주입 → 주입 후 첫 알림까지 세탁 수 (j = 기준선 후 10번째 세탁)")
    for d in [0.005, 0.0075, 0.01, 0.02]:
        res = []
        for m, name in list(units.items())[:3]:
            order = am[am.machine == m].sort_values("t").t
            base, C = baseline_of(order, p)
            j0 = max(order.index.get_loc(c) for c in base) + 10
            df, al, Cf = run_unit(order, p, C, base, shift=(j0, d))
            pre = [a for a in al if a < j0]; post = [a for a in al if a >= j0]
            res.append(f"{name} " + (f"{post[0] - j0 + 1}번째 세탁" if post else "못 잡음") + (f"(주입 전 오탐 {len(pre)})" if pre else ""))
        log(f"  {d*100:.2f}% 느려짐: " + " | ".join(res))

    log("\n[C] 고장기")
    order = am[am.machine == "becken-flt_BWM5381IX"].sort_values("t").t
    base, C = baseline_of(order, p)
    df, al, Cf = run_unit(order, p, C, base)
    j = df[df.role == "judge"]
    log(f"  자기 기준선: 느림 {int(j.slow.astype(bool).sum())}/{len(j)}, 알림 {len(al)}회 → 처음부터 느린 기기는 자기 기준선으로 못 잡음(예상된 한계)")
    nb = am[am.machine == "becken_BWM5381IX"].sort_values("t").t
    nbase, nC = baseline_of(nb, p)
    df, al, Cf = run_unit(order, p, nC, set(), learn=False)
    j = df[df.role == "judge"]
    log(f"  같은 모델 정상기 기준선(처음 {K}회): 느림 {int(j.slow.astype(bool).sum())}/{len(j)}, 점수 중앙값 {j.score.median():.4f}, "
        f"알림 {len(al)}회" + (f" (첫 알림 {al[0]+1}번째 세탁)" if al else ""))
    allrows.append(df.assign(unit="becken 고장(모델 기준선)", test="C"))

    pd.concat(allrows).to_csv(OUT / "step20_cycles.csv", index=False, encoding="utf-8-sig")
    (OUT / "step20_report.txt").write_text("\n".join(lines), encoding="utf-8")
