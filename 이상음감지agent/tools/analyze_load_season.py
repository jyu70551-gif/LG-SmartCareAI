"""데이터 분석: 빨래 무게(kg)와 기온(계절)에 따라 '정상' 세탁기 소리가 얼마나 달라지나 (LARCO), 그리고 MIMII에서 소리 크기만으로 고장을 가를 수 있나.

LARCO 정상기 3대의 모든 세탁 (outputs/cache/dense + level, 메타데이터 aggregated_data_audio.csv)
  - 무게: actual_weight(kg). 구간 0(빈 통) / 0.5~3 / 3~5 / 5~7 / 7 이상
  - 기온: temperature(바깥 기온, ℃), ambient_temp(실험실 온도). 기기 안에서 낮은/중간/높은 기온 3등분
  - 소리: 단계별 음량(3초 창 RMS dB 중앙값), 급수 기준 상대 음량, 최종 설정의 '평소와 다른 소리' 사건 여부
  - 기울기: 기기 안에서 '무게 1 kg당 단계 음량 변화(dB)' 직선 맞춤, 같은 코스(cotton)만으로도 다시 계산(코스 섞임 배제)
MIMII 펌프·밸브 (data/mimii, 6 dB): 기계(id)별 정상·고장 클립 음량(dB) 분포, 고장 클립 중 정상 음량 범위 밖 비율.
  MIMII에는 무게·기온 기록이 없어 그 분석은 못 한다.
실행: python tools/analyze_load_season.py   출력: outputs/results/load_season.txt, load_season.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf
from soundcare.config import RESULTS, AUDIO_META, DENSE_DIR, DATA, STAGES
from soundcare.features import load_cached
from soundcare.level import load_level
from soundcare.monitor import WasherMonitor
from soundcare.reference import cached_plateaus

NORMALS = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
KG_BINS = [-0.01, 0.5, 3, 5, 7, 99]
KG_LAB = ["0 (빈 통)", "0.5~3", "3~5", "5~7", "7 이상"]


def slope(x, y):
    k = ~(np.isnan(x) | np.isnan(y))
    return np.polyfit(x[k], y[k], 1)[0] if k.sum() >= 5 and np.ptp(x[k]) > 0 else np.nan


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); rows = []
    for m in NORMALS:
        order = sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        mon = WasherMonitor(safety=True)
        for c in order:
            F, S, st = load_cached(c); L = load_level(c)
            r = mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values, L)
            lv = {s: float(np.median(L[st == s])) if (st == s).sum() >= 3 else np.nan for s in range(3)}
            a = am.loc[c]
            rows.append(dict(machine=m, cycle=c, t=a.t, kg=a.actual_weight, program=a.program_name, heat=a.program_heat,
                             outdoor=a.temperature, room=a.ambient_temp, humidity=a.humidity, judged=r["sound_role"] == "judge",
                             event=bool(r["sound_events"] or r["level_events"]),
                             fill=lv[0], wash=lv[1], spin=lv[2], wash_rel=lv[1] - lv[0], spin_rel=lv[2] - lv[0]))
    D = pd.DataFrame(rows); D["kg_bin"] = pd.cut(D.kg, KG_BINS, labels=KG_LAB)
    D.to_csv(RESULTS / "load_season.csv", index=False, encoding="utf-8-sig")
    J = D[D.judged]
    log("데이터 분석: 빨래 무게·기온에 따른 정상 세탁기 소리 (LARCO 정상기 3대) + MIMII 소리 크기")
    log(f"세탁 {len(D)}회 (판정 {len(J)}회). 무게 기록 있는 세탁 {int(D.kg.notna().sum())}회, 기온 기록 {int(D.outdoor.notna().sum())}회")

    log("\n[1. 무게별 단계 음량 (dB, 평균 ± 표준편차), 사건 비율(판정 세탁)]")
    for m, g in D.groupby("machine"):
        log(f"\n  {m}")
        t = g.groupby("kg_bin", observed=True).agg(세탁=("cycle", "size"), 세탁단계=("wash", "mean"), 세탁단계_sd=("wash", "std"),
                                                   탈수단계=("spin", "mean"), 탈수단계_sd=("spin", "std"))
        ev = g[g.judged].groupby("kg_bin", observed=True).event.mean().mul(100).rename("사건%")
        log(t.join(ev).round(1).to_string())
    log("\n[2. 무게 1 kg당 단계 음량 변화 (dB/kg)] 전체 코스 / cotton 코스만")
    for m, g in D.groupby("machine"):
        cot = g[g.program == "cotton"]
        log(f"  {m}: 세탁 단계 {slope(g.kg.values, g.wash.values):+.2f} / {slope(cot.kg.values, cot.wash.values):+.2f}, "
            f"탈수 단계 {slope(g.kg.values, g.spin.values):+.2f} / {slope(cot.kg.values, cot.spin.values):+.2f}, "
            f"급수 단계 {slope(g.kg.values, g.fill.values):+.2f} / {slope(cot.kg.values, cot.fill.values):+.2f} (cotton {len(cot)}회)")

    log("\n[3. 기온(바깥) 3등분별 단계 음량 (dB)과 사건 비율] 기기 안에서 나눔")
    for m, g in D.groupby("machine"):
        g = g.dropna(subset=["outdoor"]).copy()
        g["기온"] = pd.qcut(g.outdoor, 3, labels=["낮음", "중간", "높음"])
        t = g.groupby("기온", observed=True).agg(세탁=("cycle", "size"), 기온범위=("outdoor", lambda x: f"{x.min():.0f}~{x.max():.0f}℃"),
                                              급수단계=("fill", "mean"), 세탁단계=("wash", "mean"), 탈수단계=("spin", "mean"))
        ev = g[g.judged].groupby("기온", observed=True).event.mean().mul(100).rename("사건%")
        log(f"\n  {m} (기간 {g.t.min():%Y-%m}~{g.t.max():%Y-%m})"); log(t.join(ev).round(1).to_string())
    log("\n[4. 상관계수 (기기 안)] 급수 단계 음량과 바깥 기온·실내 온도, 사건과 기온")
    for m, g in D.groupby("machine"):
        log(f"  {m}: 급수-바깥기온 {g.fill.corr(g.outdoor):+.2f}, 급수-실내온도 {g.fill.corr(g.room):+.2f}, "
            f"탈수-무게 {g.spin.corr(g.kg):+.2f}, 사건-바깥기온 {g[g.judged].event.astype(float).corr(g[g.judged].outdoor):+.2f}")

    log("\n[5. MIMII: 소리 크기(dB)만으로 고장을 가를 수 있나] 기계별 정상·고장 클립 음량, 고장 중 정상 범위(최소~최대) 밖 비율")
    for kind in ["pump", "valve"]:
        for d in sorted((DATA / "mimii" / kind).iterdir()):
            db = {}
            for cond in ["normal", "abnormal"]:
                v = []
                for p in sorted((d / cond).glob("*.wav")):
                    y, _ = sf.read(p, dtype="float32"); v.append(10 * np.log10(np.mean(y.astype(np.float64) ** 2) + 1e-12))
                db[cond] = np.array(v)
            n, a = db["normal"], db["abnormal"]
            out = np.mean((a < n.min()) | (a > n.max())) * 100
            log(f"  {kind} {d.name}: 정상 {n.mean():.1f}±{n.std():.1f} dB, 고장 {a.mean():.1f}±{a.std():.1f} dB, "
                f"차이 {a.mean() - n.mean():+.1f} dB, 고장 중 정상 음량 범위 밖 {out:.0f}%")
    log("\n주의: LARCO 정상기 3대는 측정 시기가 서로 달라(becken 여름, KUBO 겨울~봄, KUNFT 여름~겨울) 기기 사이 비교는 계절과 기기 차이가 섞인다. "
        "기기 안 비교만 본다. 무게는 코스와 함께 바뀌므로 cotton 코스만으로도 다시 봤다.")
    (RESULTS / "load_season.txt").write_text("\n".join(lines), encoding="utf-8")
