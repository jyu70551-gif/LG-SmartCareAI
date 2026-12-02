"""②-c 보조 규칙 '평소보다 큰 소리' 시험: 정상 세탁 오탐과, 한 구간을 키웠을 때 몇 dB부터 잡는지.

방식 (soundcare/level.py)
  off  : 음량 규칙 끔 (지금 설정)
  fill : 같은 세탁의 급수 음량을 0 dB로 맞춘 상대 음량 (추천안 — 센서 감도 변화 상쇄, 급수는 판정 안 함)
  abs  : 창 음량 그대로 (자기 기준선만)
측정
  오탐 : 정상기 3대 판정 세탁 중 음량 사건 비율, 소리(MFCC) 사건과 합친 비율, 알림 수 / 고장기도 같이
  탐지 : 정상기 판정 세탁의 세탁 또는 배수·탈수 단계 전체를 +3 / +6 / +10 dB 키움 → 그 세탁을 판정한 음량 기준으로 사건 여부
         (음색은 그대로 두고 크기만 바꿈 = MFCC 판정이 못 잡는 경우만 따로 봄)
임계값은 config(LEVEL_MARGIN)를 따른다. 처음 시험한 '창 단위 + 지속 규칙'은 정상 오탐 28~37%로 버렸다.
실행: python tools/evaluate_loudness.py   출력: outputs/results/loudness.txt, loudness.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import soundcare.config as cfg
from soundcare.config import RESULTS, AUDIO_META, DENSE_DIR
from soundcare.features import load_cached
from soundcare.monitor import WasherMonitor
from soundcare.level import load_level, stage_levels
from soundcare.reference import cached_plateaus, rpm_reference

MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321", "becken-flt_BWM5381IX"]
GAINS = [3, 6, 10]


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); model_rpm = rpm_reference("becken_BWM5381IX")
    log(f"'평소보다 큰 소리' 규칙 시험 (단계 음량 > 기준 세탁 최댓값 + {cfg.LEVEL_MARGIN} dB; 소리 사건 {cfg.M_EVENT * 3}초, α={cfg.ALPHA})")
    rows, det = [], []
    for mode in ["off", "fill", "abs"]:
        cfg.LEVEL_ON, cfg.LEVEL_REF = mode != "off", (mode if mode != "off" else "fill")
        for mch in MACHINES:
            rng = np.random.default_rng(13)
            order = sorted([c for c in am[am.machine == mch].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
            mon = WasherMonitor(rpm_model_centers=model_rpm if "flt" in mch else None, safety=True); recs, used = [], {}
            for c in order:
                F, S, st = load_cached(c); used[c] = mon.sound.lmodel
                recs.append(mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values, load_level(c)))
            R = pd.DataFrame(recs); J = R[R.sound_role == "judge"]
            lev, snd = J.level_events.map(bool), J.sound_events.map(bool)
            al = [x for a in R.alerts for x in a]
            rows.append(dict(mode=mode, machine=mch, 판정=len(J) / len(R) * 100, 소리사건=snd.mean() * 100, 음량사건=lev.mean() * 100,
                             합친사건=(snd | lev).mean() * 100, 음량알림=sum("큰 소리" in x for x in al), 소리알림=sum("지속 이상음" in x for x in al),
                             재수집=sum("재수집" in x for x in al)))
            log(f"  [{mode}] {mch}: " + ", ".join(f"{k} {v:.0f}" for k, v in rows[-1].items() if k not in ("mode", "machine")))
            if mode == "off" or "flt" in mch:
                continue
            for c in J[~(snd | lev)].wash:                   # 사건 없던 판정 세탁
                F, S, st = load_cached(c); L = load_level(c)
                if used[c] is None:
                    continue
                for s in (1, 2):
                    if (st == s).sum() < cfg.LEVEL_MIN_WIN:
                        continue
                    for g in GAINS:
                        L2 = L.copy(); L2[st == s] += g; lv = stage_levels(L2, st)
                        if lv is None:
                            continue
                        det.append(dict(mode=mode, machine=mch, stage=cfg.STAGES[s], gain=g, event=any(n == cfg.STAGES[s] for n, _ in used[c].events(lv))))
    D, T = pd.DataFrame(rows), pd.DataFrame(det)
    D.to_csv(RESULTS / "loudness.csv", index=False, encoding="utf-8-sig")
    T.to_csv(RESULTS / "loudness_detect.csv", index=False, encoding="utf-8-sig")
    log("\n[오탐: 정상기 3대 평균 %, 알림은 합계]")
    N = D[~D.machine.str.contains("flt")]
    log(N.groupby("mode", sort=False)[["판정", "소리사건", "음량사건", "합친사건"]].mean().join(N.groupby("mode", sort=False)[["음량알림", "소리알림", "재수집"]].sum()).round(1).to_string())
    log("\n[고장기 becken-flt]"); log(D[D.machine.str.contains("flt")].drop(columns="machine").round(0).to_string(index=False))
    log("\n[탐지: 단계 전체를 키웠을 때 사건 난 비율 %] (정상기 3대, 사건 없던 판정 세탁)")
    log((T.pivot_table(index=["mode", "stage"], columns="gain", values="event", aggfunc="mean") * 100).round(0).to_string())
    log("\n[기기별 탐지 %]"); log((T.pivot_table(index=["mode", "machine"], columns="gain", values="event", aggfunc="mean") * 100).round(0).to_string())
    log("세탁 수: " + ", ".join(f"{m} {int(n)}" for m, n in T[T.gain == GAINS[0]].groupby("mode").size().items()))
    (RESULTS / "loudness.txt").write_text("\n".join(lines), encoding="utf-8")
