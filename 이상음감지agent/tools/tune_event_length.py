"""②-c 사건 길이 줄이기: 15초(M=5창) → 9초(M=3창). 짧게 하면 오탐이 늘므로 임계값 배율 α를 올려 보상한다.

설정마다 기기 4대의 모든 세탁을 최종 모니터(누적 기준 + 재수집)에 시간순으로 넣는다.
  오탐   : 정상기 3대, 판정 세탁 중 ②-c 사건 비율 / 고장 의심 알림 수
  고장기 : 사건 비율, 첫 '지속 이상음' 알림 시점
  탐지   : 합성 고장 4종(베어링·배수펌프·벨트 끼익·급수밸브) 60초 이하, SNR 0 / -6 dB, 정상기 판정 세탁에 섞음
고르기(becken) / 보고(KUNFT·KUBO)를 나눈다: becken 오탐 ≤ 현재 설정(15초, α=1.0)인 가장 작은 α.
실행: python tools/tune_event_length.py [기기·시나리오당 세탁 수=10]   출력: outputs/results/event_length.txt, event_length.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf
import soundcare.config as cfg
from soundcare.config import CACHE, RESULTS, SR, AUDIO_META, DENSE_DIR
from soundcare.features import load_cached, window_feats
from soundcare.events import sustained_events
from soundcare.monitor import WasherMonitor
from soundcare.reference import cached_plateaus, rpm_reference
from soundcare.dummy_faults import make, mix
from evaluate import flac_of, span_in, SCN

MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321", "becken-flt_BWM5381IX"]
CONFIGS = [(5, 1.0)] + [(3, a) for a in [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]]
N_DET = int(sys.argv[1]) if len(sys.argv) > 1 else 10


def dummies(mch, cands, seg, pl):
    """정상기 후보 세탁마다 시나리오별로 섞은 특징을 미리 만든다 (설정과 무관한 부분)."""
    rng = np.random.default_rng(7); out = []
    for name, (kor, kind) in SCN.items():
        n = 0
        for c in rng.permutation(cands):
            if n >= N_DET * 2: break
            F, S, st = load_cached(c)
            if kind == "spin":
                p = pl[(pl.cycle == c) & (pl.end - pl.start >= 34)]
                if not len(p): continue
                q = p.iloc[rng.integers(len(p))]; sp = span_in(S, st, 2, int(q.start), int(q.end), rng); f = q.rpm / 60
            elif kind == "drain":
                g = seg[(seg.cycle == c) & (seg.stage == "배수")]
                if not len(g): continue
                q = g.iloc[rng.integers(len(g))]; sp = span_in(S, st, 2, int(q.start), int(q.end), rng); f = 1.0
            else:
                sp = span_in(S, st, 0, rng=rng); f = 0.8
            if sp is None: continue
            t0, nw = sp; L = nw * 3
            y, _ = sf.read(flac_of(c), start=t0 * SR, stop=(t0 + L) * SR, dtype="float32")
            if len(y) < L * SR: continue
            comp = make(name, len(y), SR, f, rng); keep = ~((S >= t0) & (S < t0 + L)); sid = st[np.argmin(np.abs(S - t0))]
            for snr in [0, -6]:
                Fw, Sw = window_feats(mix(y, comp, snr), t0)
                out.append(dict(wash=c, kor=kor, snr=snr, t0=t0, L=L, F=np.concatenate([F[keep], Fw]),
                                S=np.concatenate([S[keep], Sw]), st=np.concatenate([st[keep], np.full(len(Sw), sid)])))
            n += 1
    return out


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    pl = cached_plateaus(); seg = pd.read_csv(CACHE / "segments.csv"); model_rpm = rpm_reference("becken_BWM5381IX")
    order = {m: sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"]) for m in MACHINES}
    print("합성 고장 특징 만드는 중...", flush=True)
    DUM = {m: dummies(m, order[m][cfg.BASE_WASHES:], seg, pl) for m in MACHINES[:3]}
    rows = []
    for M, a in CONFIGS:
        cfg.M_EVENT, cfg.ALPHA = M, a
        for mch in MACHINES:
            mon = WasherMonitor(rpm_model_centers=model_rpm if "flt" in mch else None, safety=True); recs, used = [], {}
            for c in order[mch]:
                F, S, st = load_cached(c); used[c] = mon.sound.model
                recs.append(mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values))
            R = pd.DataFrame(recs); J = R[R.sound_role == "judge"]
            snd = [(i + 1, (R.when[i] - R.when[0]).days) for i, al in enumerate(R.alerts) for x in al if "지속 이상음" in x]
            r = dict(M=M, 초=M * 3, alpha=a, machine=mch, 판정=len(J) / len(R) * 100, 사건=J.sound_events.map(bool).mean() * 100,
                     소리알림=len(snd), 첫알림=f"{snd[0][0]}번째({snd[0][1]}일)" if snd else "-",
                     재수집=sum("재수집" in x for al in R.alerts for x in al))
            if mch in DUM:
                judged = set(J.wash); det = {}
                for d in DUM[mch]:
                    if d["wash"] not in judged or len(det.get((d["kor"], d["snr"]), [])) >= N_DET: continue
                    ev = sustained_events(used[d["wash"]].score(d["F"], d["st"]), d["S"], d["st"])
                    det.setdefault((d["kor"], d["snr"]), []).append(any(x < d["t0"] + d["L"] and y > d["t0"] for x, y, _ in ev))
                r.update({f"{k}@{s}": np.mean(v) * 100 for (k, s), v in det.items()})
            rows.append(r)
            print(f"  M={M} α={a} {mch}: 판정 {r['판정']:.0f}% 사건 {r['사건']:.0f}% 소리알림 {r['소리알림']} {r['첫알림']}", flush=True)
    D = pd.DataFrame(rows); D.to_csv(RESULTS / "event_length.csv", index=False, encoding="utf-8-sig")
    det_cols = [c for c in D.columns if "@" in c]
    cur = D[(D.M == 5) & (D.alpha == 1.0) & (D.machine == "becken_BWM5381IX")].사건.iloc[0]
    tune = D[(D.M == 3) & (D.machine == "becken_BWM5381IX") & (D.사건 <= cur + 1e-9) & (D.소리알림 == 0)]
    pick = float(tune.alpha.min()) if len(tune) else None
    log("②-c 사건 길이 15초 → 9초: 임계값 배율 α 보상 (정상기 판정 세탁 기준, %)")
    for title, ms in [("고르기: becken", ["becken_BWM5381IX"]), ("보고: KUNFT·KUBO", ["KUNFT_KWM5316", "KUBO-1_KBWM8321"]),
                      ("정상기 3대", MACHINES[:3])]:
        g = D[D.machine.isin(ms)].groupby(["초", "alpha"], sort=False)
        t = g[["판정", "사건"] + det_cols].mean().join(g.소리알림.sum()).round(0)
        log(f"\n[{title}]"); log(t.to_string())
    log("\n[고장기 becken-flt]"); log(D[D.machine.str.contains("flt")][["초", "alpha", "판정", "사건", "소리알림", "첫알림", "재수집"]].round(0).to_string(index=False))
    log(f"\n선택(becken 오탐 ≤ 현재 {cur:.0f}%이고 알림 0인 가장 작은 α): {pick}")
    (RESULTS / "event_length.txt").write_text("\n".join(lines), encoding="utf-8")
