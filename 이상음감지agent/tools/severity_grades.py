"""'평소와 다른 정도' 등급(약/중/강)별로 정상 세탁과 고장(더미) 세탁에서 얼마나 나오는가.

평소와 다른 정도 S = 세탁 1회의 ②-c 사건(15초 이상 지속) 중 가장 센 사건의 창 점수 중앙값.
  창 점수 1 = 이 기기 평소 범위의 경계(기준 세탁 점수 99.5% 지점). S 2 = 경계보다 2배 멀리 벗어남.
등급 (결과를 보기 전에 고정): 사건 없음 / 약 1 ≤ S < 1.5 / 중 1.5 ≤ S < 2 / 강 S ≥ 2
데이터
  정상: LARCO 정상기 3대의 판정 세탁 전체 (최종 설정)
  고장(더미): 같은 정상기 판정 세탁에 합성 고장 4종(베어링·배수펌프·벨트 끼익·급수밸브)을 SNR 0 / -6 dB로 섞은 세탁
출력: 등급별 '정상 세탁 1,000회 중 몇 회 / 고장 세탁 1,000회 중 몇 회'와 그 비(우도비), 가정한 고장 비율별 '이 등급이면 고장일 비율'
실행: python tools/severity_grades.py [기기·시나리오당 세탁 수=15]   출력: outputs/results/severity_grades.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import soundcare.config as cfg
from soundcare.config import RESULTS, AUDIO_META, DENSE_DIR, CACHE
from soundcare.features import load_cached
from soundcare.events import runs
from soundcare.monitor import WasherMonitor
from soundcare.level import load_level
from soundcare.reference import cached_plateaus

sys.argv = sys.argv[:2]
import tune_event_length as tel                       # 합성 고장 섞기(같은 방식)

NORMALS = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
CUTS = [(0, "사건 없음"), (1.0, "약"), (1.5, "중"), (2.0, "강")]


def severity(score, S, st):
    rs = [r for r in runs(score > 1, S, st) if r["n"] >= cfg.M_EVENT]
    if not rs:
        return 0.0
    out = []
    for r in rs:
        k = (st == r["stage"]) & (S >= r["first"]) & (S <= r["last"]) & (score > 1)
        out.append(float(np.median(score[k])))
    return max(out)


def grade(s):
    g = "사건 없음"
    for c, name in CUTS[1:]:
        if s >= c:
            g = name
    return g


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); seg = pd.read_csv(CACHE / "segments.csv")
    rows = []
    for m in NORMALS:
        order = sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        mon = WasherMonitor(safety=True); used = {}; judged = []
        for c in order:
            F, S, st = load_cached(c); used[c] = mon.sound.model
            r = mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values, load_level(c))
            if r["sound_role"] == "judge":
                judged.append(c); rows.append(dict(machine=m, kind="정상", snr=None, S=severity(used[c].score(F, st), S, st)))
        js = set(judged); n = {}
        for d in tel.dummies(m, judged, seg, pl):
            key = (d["kor"], d["snr"])
            if d["wash"] not in js or n.get(key, 0) >= tel.N_DET:
                continue
            n[key] = n.get(key, 0) + 1
            rows.append(dict(machine=m, kind="고장(더미)", scen=d["kor"], snr=d["snr"], S=severity(used[d["wash"]].score(d["F"], d["st"]), d["S"], d["st"])))
        print(f"  {m}: 정상 {len(judged)}, 더미 {sum(n.values())}", flush=True)
    D = pd.DataFrame(rows); D["grade"] = D.S.map(grade)
    D.to_csv(RESULTS / "severity_grades.csv", index=False, encoding="utf-8-sig")
    order = [name for _, name in CUTS]
    nor, flt = D[D.kind == "정상"], D[D.kind == "고장(더미)"]
    log("'평소와 다른 정도' 등급별 빈도 (②-c 소리 사건, LARCO 정상기 3대)")
    log(f"정상 세탁 {len(nor)}회, 고장(더미) 세탁 {len(flt)}회 (합성 4종 × SNR 0/-6 dB)")
    log("\n| 등급 | 정상 세탁 1,000회 중 | 고장(더미) 1,000회 중 | 0 dB만 | -6 dB만 | 비(고장/정상) |")
    log("|---|---|---|---|---|---|")
    P = {}
    for g in order:
        pn, pf = (nor.grade == g).mean(), (flt.grade == g).mean()
        p0, p6 = (flt[flt.snr == 0].grade == g).mean(), (flt[flt.snr == -6].grade == g).mean()
        P[g] = (pn, pf)
        lr = "∞(정상에서 0회)" if pn == 0 and pf > 0 else (f"{pf / pn:.1f}" if pn > 0 else "-")
        log(f"| {g} | {pn * 1000:.0f} | {pf * 1000:.0f} | {p0 * 1000:.0f} | {p6 * 1000:.0f} | {lr} |")
    log(f"\n정상 세탁에서 사건이 난 세탁 수: {int((nor.grade != '사건 없음').sum())} (등급별 " +
        ", ".join(f"{g} {int((nor.grade == g).sum())}" for g in order[1:]) + ")")
    log("\n[가정한 고장 비율별 '이 등급이 나온 세탁이 고장일 비율'] (실제 고장 비율은 모른다 → 예시)")
    for prior in [0.01, 0.05, 0.2]:
        out = []
        for g in order[1:]:
            pn, pf = P[g]
            pn_ = max(pn, 0.5 / len(nor))                # 정상에서 0회면 '0.5회'로 보수적으로 둠
            out.append(f"{g} {pf * prior / (pf * prior + pn_ * (1 - prior)) * 100:.0f}%")
        log(f"  고장 비율 {prior * 100:.0f}% 가정: " + ", ".join(out))
    log("\n시나리오별 등급 분포 (고장 더미, %)")
    log((pd.crosstab([flt.scen, flt.snr], flt.grade, normalize="index").reindex(columns=order, fill_value=0) * 100).round(0).to_string())
    (RESULTS / "severity_grades.txt").write_text("\n".join(lines), encoding="utf-8")
