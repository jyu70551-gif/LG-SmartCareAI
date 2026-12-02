"""짧은 충격음(딸깍·쿵·달그락)을 살리면 우리 방향(갑자기 생긴 이상음이 반복되면 점검 권장)과 맞는가 — 충격음 감지기 시제품 시험.

현재 모델은 15초 이상 이어지는 소리만 사건으로 보아 충격음은 범위 밖이다(LG 이물질 딸그락 2%, 댐퍼 쿵 0% 탐지).
시제품 '충격음 사건': 3초 창 특징 중 'c0 최대 상승'(3초 안에서 소리가 갑자기 튄 정도, 특징 80번째)을 쓴다.
  1) 단계마다 기준 세탁 창의 99% 지점을 '튐' 기준으로 둔다
  2) 이번 세탁에서 단계마다 튄 창 비율을 센다
  3) 기준 세탁들의 그 비율 최댓값 + 2%p를 넘고 튄 창이 3개 이상이면 '충격음 사건'
  4) 기준 = 처음 7회 + 사건 없던 최근 7회. 최근 5회 중 2회 주의, 3회 고장 의심 (지금과 같은 반복 규칙)
시험 (LARCO 정상기 3대, 소리 조각은 LG 공식 정상음에서 잘라 씀 — 실제 고장 녹음 아님)
  정상       : 아무것도 섞지 않은 전체 세탁 → 잘못된 알림
  고장 1      : 드럼에 낀 이물질 — 세탁 단계, 드럼 1회전마다 딸그락(R2), 매 세탁
  고장 2      : 댐퍼 불량 — 배수·탈수 단계, 불규칙 쿵쿵(R4), 매 세탁
  고장 아님   : 단추·지퍼 — 세탁 단계, 무작위 딸그락, 세탁의 40%에만
  고장·고장 아님은 기준 수집 뒤 8번째 세탁부터 10회, SNR 0 / -6 dB. 섞는 구간 60초 이하.
실행: python tools/impact_test.py   출력: outputs/results/impact_test.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf
from soundcare.config import RESULTS, CACHE, SR, AUDIO_META, DENSE_DIR, BASE_WASHES, RECENT_WASHES
from soundcare.features import load_cached, window_feats
from soundcare.dummy_faults import mix
from soundcare import dummy_faults_lg as lg
_argv, sys.argv = sys.argv, sys.argv[:1]
from evaluate import flac_of, span_in
sys.argv = _argv

NORMALS = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321"]
ON, WATCH, SNRS = 8, 10, [0, -6]
RISE = 79                                     # 특징 열: c0 최대 상승


def obj_events():
    return lg._events(lg._src(lg.RAW["R2_object"][2], SR), SR)


def comp_object(n, f, rng):                   # 드럼 1회전마다 딸그락
    times = np.arange(0, n / SR, 1 / f) * SR + rng.normal(0, 0.01 * SR, int(np.ceil(n / SR * f)))
    return lg._norm(lg._place(n, times, obj_events(), rng))


def comp_buttons(n, f, rng):                  # 단추·지퍼: 무작위 시각 딸그락
    times = np.sort(rng.uniform(0, n, int(n / SR * 1.5)))
    return lg._norm(lg._place(n, times, obj_events(), rng))


def comp_damper(n, f, rng):
    return lg.make("R4_damper", n, SR, f, rng)


SOUNDS = {"드럼 이물질 (고장)": (comp_object, 1, 1.0), "댐퍼 불량 (고장)": (comp_damper, 2, 1.0),
          "단추·지퍼 40% (고장 아님)": (comp_buttons, 1, 0.4)}     # (소리, 단계, 섞는 세탁 비율)


def mixed(c, comp, sid, snr, rng):
    F, S, st = load_cached(c)
    sp = span_in(S, st, sid, rng=rng)
    if sp is None:
        return F, S, st
    t0, nw = sp; n = nw * 3
    y, _ = sf.read(flac_of(c), start=t0 * SR, stop=(t0 + n) * SR, dtype="float32")
    if len(y) < n * SR:
        return F, S, st
    Fw, Sw = window_feats(mix(y, comp(len(y), 0.8, rng), snr), t0)
    keep = ~((S >= t0) & (S < t0 + n))
    o = np.argsort(np.concatenate([S[keep], Sw]))
    return np.concatenate([F[keep], Fw])[o], np.concatenate([S[keep], Sw])[o], np.concatenate([st[keep], np.full(len(Sw), sid)])[o]


class ImpactDetector:
    def __init__(self):
        self.anchor, self.clean, self.hist = [], [], []

    def _fit(self):
        base = self.anchor + self.clean[-RECENT_WASHES:]
        self.thr = {s: np.percentile(np.concatenate([F[st == s, RISE] for F, st in base if (st == s).any()]), 99) for s in range(3)}
        self.rmax = {s: max(self._rate(F, st, s)[0] for F, st in base) for s in range(3)}

    def _rate(self, F, st, s):
        k = st == s
        if not k.any():
            return 0.0, 0
        hit = int((F[k, RISE] > self.thr[s]).sum())
        return hit / k.sum(), hit

    def step(self, F, st):
        if len(self.anchor) < BASE_WASHES:
            self.anchor.append((F, st))
            if len(self.anchor) == BASE_WASHES:
                self._fit()
            return None
        ev = []
        for s in range(3):
            r, hit = self._rate(F, st, s)
            if hit >= 3 and r > self.rmax[s] + 0.02:
                ev.append(s)
        if not ev:
            self.clean.append((F, st)); self._fit()
        self.hist.append(bool(ev))
        k = sum(self.hist[-5:])
        note = "고장 의심" if (ev and k >= 3) else "주의" if (ev and k == 2) else None
        return dict(event=bool(ev), note=note)


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    log("짧은 충격음 감지기 시제품 시험 (LARCO 정상기 3대, LG 정상음 조각으로 만든 충격음 — 실제 고장 녹음 아님)")
    rows = []
    for m in NORMALS:
        order = sorted([c for c in am[am.machine == m].index if (DENSE_DIR / f"{c}.npz").exists()], key=lambda c: am.loc[c, "t"])
        det = ImpactDetector(); ev, notes = [], []
        for c in order:
            F, S, st = load_cached(c); r = det.step(F, st)
            if r:
                ev.append(r["event"]); notes += [r["note"]] if r["note"] else []
        rows.append(dict(machine=m, 소리="정상 (아무것도 안 섞음)", snr=None, 사건=np.mean(ev) * 100, 주의=notes.count("주의"), 고장의심=notes.count("고장 의심"), 첫고장의심=None))
        log(f"  [정상] {m}: 충격음 사건 {np.mean(ev) * 100:.0f}% ({sum(ev)}/{len(ev)}), 주의 {notes.count('주의')}, 고장 의심 {notes.count('고장 의심')}")
        start = BASE_WASHES + ON - 1
        for name, (comp, sid, rate) in SOUNDS.items():
            for snr in SNRS:
                rng = np.random.default_rng(abs(hash((m, name, snr))) % 2 ** 32)
                use = rng.random(WATCH) < rate if rate < 1 else np.ones(WATCH, bool)
                det = ImpactDetector(); ev, notes, first = [], [], None
                for i, c in enumerate(order[:start + WATCH]):
                    if i >= start and use[i - start]:
                        F, S, st = mixed(c, comp, sid, snr, rng)
                    else:
                        F, S, st = load_cached(c)
                    r = det.step(F, st)
                    if r and i >= start:
                        ev.append(r["event"])
                        if r["note"]:
                            notes.append(r["note"])
                            if r["note"] == "고장 의심" and first is None:
                                first = i - start + 1
                rows.append(dict(machine=m, 소리=name, snr=snr, 사건=np.mean(ev) * 100, 주의=notes.count("주의"), 고장의심=notes.count("고장 의심"), 첫고장의심=first))
                log(f"  [{name} {snr:+d} dB] {m}: 사건 {sum(ev)}/{len(ev)}, 주의 {notes.count('주의')}, 고장 의심 {notes.count('고장 의심')} (첫 {first}번째)")
    D = pd.DataFrame(rows); D.to_csv(RESULTS / "impact_test.csv", index=False, encoding="utf-8-sig")
    log("\n[요약] 정상기 3대 합계 (고장·고장 아님은 시작 후 10회)")
    for (name, snr), g in D.groupby(["소리", "snr"], dropna=False, sort=False):
        fa = g.첫고장의심.dropna()
        log(f"  {name}{'' if pd.isna(snr) else f' {int(snr):+d} dB'}: 사건 {g.사건.mean():.0f}%, 주의 {g.주의.sum()}, 고장 의심 뜬 기기 {int((g.고장의심 > 0).sum())}/3"
            + (f", 첫 고장 의심 중앙값 {np.median(fa):.0f}번째" if len(fa) else ""))
    log("\n판단: 고장 2종은 고장 의심이 떠야 하고, 정상·단추·지퍼에서는 고장 의심이 없어야 '충격음을 살려도 방향과 맞다'.")
    (RESULTS / "impact_test.txt").write_text("\n".join(lines), encoding="utf-8")
