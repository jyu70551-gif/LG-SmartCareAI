"""공개된 실제 기계 고장음(MIMII, Hitachi, CC BY-SA 4.0)으로 ②-c 지속 이상음 탐지 시험.

세탁기 고장음이 아니다. '우리 모델이 처음 듣는, 제3자가 녹음한 실제 손상 부품 소리'를 세탁기 정상 녹음에 섞었을 때
지속 이상음 사건이 나는지 본다. 같은 기계의 정상 녹음을 똑같이 섞은 대조와의 차이가 '고장다움'을 잡은 몫이다.

- 소리: data/mimii/ (tools/fetch_mimii.py, 6 dB 버전 = 공장 배경 소음이 가장 작음, 0번 채널), 16 kHz → 11025 Hz
- 넣는 곳: 펌프 → 세탁기 배수(탈수 전) 구간, 밸브 → 급수 구간 (세탁기 부품 위치에 맞춤)
- 지속: 같은 기계(id)·같은 상태의 10초 클립을 이어 붙여 구간 전체(30~60초)에 섞음
- 크기: SNR +6 / 0 / -6 dB (성분 RMS ÷ 그 구간 세탁기 소리 RMS)
- 모델: 최종 설정(soundcare: 누적 기준 + 재수집, 15초 지속), 각 세탁을 '그 세탁을 판정한 기준'으로
실행: python tools/evaluate_mimii.py   출력: outputs/mimii_evaluation.txt, outputs/mimii_hits.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf, librosa
from soundcare.config import CACHE, RESULTS, SR, AUDIO_META, DENSE_DIR, DATA
from soundcare.features import load_cached, window_feats
from soundcare.events import sustained_events
from soundcare.monitor import WasherMonitor
from soundcare.reference import cached_plateaus
from soundcare.dummy_faults import mix

MIMII = DATA / "mimii"
MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
KINDS = {"pump": ("배수펌프", "drain"), "valve": ("급수밸브", "fill")}
SNRS = [6, 0, -6]
N_WASH = 20
rng = np.random.default_rng(11)


def mimii_index(kind):
    """data/mimii/<kind>/<id>/<normal|abnormal>/*.wav (tools/fetch_mimii.py로 받음)."""
    rows = [dict(name=p, id=p.parts[-3], cond=p.parts[-2]) for p in sorted((MIMII / kind).rglob("*.wav"))]
    return None, pd.DataFrame(rows)


def load_clip(z, name):
    y, sr = sf.read(name, dtype="float32")
    return librosa.resample(y, orig_sr=sr, target_sr=SR)


def component(z, idx, kind_id, cond, n):
    """같은 기계 id·같은 상태의 클립을 이어 붙여 n 표본."""
    pool = idx[(idx.id == kind_id) & (idx.cond == cond)].name.values
    out = []
    while sum(len(x) for x in out) < n:
        out.append(load_clip(z, pool[rng.integers(len(pool))]))
    y = np.concatenate(out)[:n]
    return y / (np.sqrt(np.mean(y ** 2)) + 1e-12)


def span_in(S, st, sid, lo=None, hi=None, min_w=10, max_w=20):
    o = np.argsort(S); S, st = S[o], st[o]; out, i = [], 0
    while i < len(S):
        j = i
        while j + 1 < len(S) and S[j + 1] - S[j] == 3 and st[j + 1] == st[i]:
            j += 1
        if st[i] == sid:
            a, b = S[i], S[j] + 3
            if lo is not None:
                a, b = max(a, lo), min(b, hi); a = S[i] + int(np.ceil((a - S[i]) / 3)) * 3
            if (b - a) // 3 >= min_w:
                out.append((int(a), int(min((b - a) // 3, max_w))))
        i = j + 1
    return out[rng.integers(len(out))] if out else None


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    seg = pd.read_csv(CACHE / "segments.csv"); pl = cached_plateaus()
    flac = {p.stem: p for p in (DATA / "audio" / "audio").rglob("*.flac")}
    zs = {k: mimii_index(k) for k in KINDS}
    for k, (z, idx) in zs.items():
        log(f"MIMII {k}: 기계 {sorted(idx.id.unique())}, 정상 {int((idx.cond == 'normal').sum())} / 고장 {int((idx.cond == 'abnormal').sum())} 클립")
    hits = []
    for mch in MACHINES:
        order = sorted([c for c in am[am.machine == mch].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        mon = WasherMonitor(safety=True); used = {}; judged = []
        for c in order:
            F, S, st = load_cached(c); used[c] = mon.sound.model
            r = mon.add_wash(c, am.loc[c, "t"], F, S, st, pl[pl.cycle == c].rpm.values)
            if r["sound_role"] == "judge" and not r["sound_events"]:
                judged.append(c)                       # 원래 사건이 없던 판정 세탁에만 섞는다
        log(f"\n[{mch}] 사건 없던 판정 세탁 {len(judged)}")
        for kind, (kor, where) in KINDS.items():
            z, idx = zs[kind]; n = 0
            for c in rng.permutation(judged):
                if n >= N_WASH: break
                F, S, st = load_cached(c)
                if where == "drain":
                    g = seg[(seg.cycle == c) & (seg.stage == "배수")]
                    if not len(g): continue
                    q = g.iloc[rng.integers(len(g))]; sp = span_in(S, st, 2, int(q.start), int(q.end))
                else:
                    sp = span_in(S, st, 0)
                if sp is None: continue
                t0, nw = sp; L = nw * 3
                y, _ = sf.read(flac[c], start=t0 * SR, stop=(t0 + L) * SR, dtype="float32")
                if len(y) < L * SR: continue
                mid = sorted(idx.id.unique())[rng.integers(idx.id.nunique())]
                comps = {cond: component(z, idx, mid, cond, len(y)) for cond in ["abnormal", "normal"]}
                keep = ~((S >= t0) & (S < t0 + L)); sid = st[np.argmin(np.abs(S - t0))]
                for cond, comp in comps.items():
                    for snr in SNRS:
                        Fw, Sw = window_feats(mix(y, comp, snr), t0)
                        Fm, Sm = np.concatenate([F[keep], Fw]), np.concatenate([S[keep], Sw]); stm = np.concatenate([st[keep], np.full(len(Sw), sid)])
                        ev = sustained_events(used[c].score(Fm, stm), Sm, stm)
                        hits.append(dict(machine=mch, kind=kor, mimii_id=mid, cond="고장" if cond == "abnormal" else "정상(대조)",
                                         snr=snr, span_s=L, event=any(a < t0 + L and b > t0 for a, b, _ in ev)))
                n += 1
            h = pd.DataFrame([x for x in hits if x["machine"] == mch and x["kind"] == kor])
            t = h.pivot_table(index="cond", columns="snr", values="event", aggfunc="mean") * 100
            log(f"  {kor} (세탁 {n}): " + " | ".join(f"{cond} " + ", ".join(f"{s:+d}dB {t.loc[cond, s]:.0f}%" for s in SNRS) for cond in t.index))
    H = pd.DataFrame(hits); H.to_csv(RESULTS / "mimii_hits.csv", index=False, encoding="utf-8-sig")
    log("\n[정상기 3대 합계] 사건 난 비율(%)")
    T = H.pivot_table(index=["kind", "cond"], columns="snr", values="event", aggfunc="mean") * 100
    log(T[SNRS].round(0).to_string())
    log("\n[고장 - 대조] (고장다움을 잡은 몫, %p)")
    for kind in H.kind.unique():
        d = T.loc[(kind, "고장")] - T.loc[(kind, "정상(대조)")]
        log(f"  {kind}: " + ", ".join(f"{s:+d}dB {d[s]:+.0f}" for s in SNRS))
    (RESULTS / "mimii_evaluation.txt").write_text("\n".join(lines), encoding="utf-8")
