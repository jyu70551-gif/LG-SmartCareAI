"""파이프라인 시험: 1) k-NN 이상 -> 2) 생활 소음 판별(CRNN) -> 3) 카운트 -> 4) 반복 시 알림.

비교 (세 가지 모두 '세탁 1회 안에서 카운트된 조각이 2번 연속이면 경보', 4) 는 3번 중 2번 같은 단계)
  V0 k-NN만             : 기준 밖이면 카운트
  V1 k-NN + 소음 판별   : 기준 밖이고 생활 소음이 아니면 카운트
  V2 전체 파이프라인    : 기준 밖이고, 크기만 변한 게 아니고((가)), 생활 소음이 아니면 카운트

생활 소음은 '진짜 소음 녹음'(ESC-50 집 안 소리 + 말소리)에서 판별기 학습에 쓰지 않은 시험용 클립만 쓴다.
  세탁 1회 동안 5~30초씩 무작위로 켜짐 (켜짐 사이 10~70초, 약 30%), 클립도 무작위 (말소리 반, 집 안 소리 반)
  세기 = 300~3400Hz 기준, 그 단계 세탁기 소리(중앙값) 대비 dB
  섞기: 원본 녹음의 프레임 멜 파워에 소음 프레임 멜 파워를 더함 -> 1초 값은 프레임 평균 (실시간 계산과 같음)

케이스
  학습에 안 쓴 16℃ 정상 30회 (5묶음 교차검증, test_cases.py 와 같은 나누기)
    정상 / 정상+생활 소음(-10, -5, 0, +5dB) / 센서 크기 ±6dB /
    베어링 흉내 +2dB / 충격음 흉내 +6dB / 끊겼다 났다 +6dB / 베어링 흉내 +2dB + 생활 소음 0dB
  정상 30회 전체로 만든 판정기
    실제 고장 A (16℃ 10회) / 실제 고장 A + 생활 소음 0dB / 실제 고장 32℃ 설정 A (32회) / 25℃ 정상 (23회)
    (25℃ 정상은 소음 판별기 학습에 쓴 세탁기 소리라 2) 단계에는 유리함)

출력: outputs/results/pipeline_test/ (summary.txt, results.csv, cycles.csv), outputs/figures/pipeline_test/T3_pipeline.png
사용법: python pipeline_test.py
"""
import time

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.model_selection import KFold

from common import FEAT_DIR, HOP, PHASES, RESULT_DIR, ROOT, SR
from dataset import load_index
from detector import MEL_F, apply_rule
from make_figures import FIG, plt
from noise_gate import SEG_FRAMES, NoiseGate, frame_power, load_clips
from realtime import segments
from test_cases import ALPHA, GROUPS, ON_20_40, ROTATE, RULE, Detector, add_band, repeat_rate, rng_for, shape, to_p
from unsupervised_test import p_value

OUT = RESULT_DIR / "pipeline_test"
FIG_OUT = FIG / "pipeline_test"
BAND = (MEL_F >= 300) & (MEL_F < 3400)
VARIANTS = {"V0": "k-NN만", "V1": "k-NN + 소음 판별", "V2": "전체 파이프라인"}


# ---------------------------------------------------------------- 프레임 <-> 1초
def cycle_frames(path):
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    assert sr == SR
    return frame_power(y)


def sec_edges(T):
    """s초 = 시작 위치가 [s*SR, (s+1)*SR) 인 프레임들 -> 프레임 번호 경계."""
    return -(-(np.arange(T + 1) * SR) // HOP)


def to_seconds(F, T):
    e = sec_edges(T)
    T = int(min(T, np.searchsorted(e, len(F), side="right") - 1))
    e = e[:T + 1]
    S = np.add.reduceat(F[:e[-1]], e[:-1], axis=0) / np.diff(e)[:, None]
    return 10 * np.log10(S + 1e-10), T


def frame_sec(n):
    return (np.arange(n) * HOP) // SR


# ---------------------------------------------------------------- 장면 만들기
def add_sec_power(F, A_sec):
    """1초 단위로 더할 파워 (T,128) -> 그 초의 모든 프레임에 더함 (1초 평균에 정확히 A_sec 이 더해짐)."""
    fs = frame_sec(len(F))
    ok = fs < len(A_sec)
    F2 = F.copy()
    F2[ok] += A_sec[fs[ok]]
    return F2


def mel_change(F, mel, ph, fn):
    """test_cases 의 1초 dB 변환 fn(mel, ph) 을 프레임 파워에 같은 양만큼 반영."""
    return add_sec_power(F, np.maximum(to_p(fn(mel, ph)) - to_p(mel), 0))


def household_events(T, ph, mel, clips, level, rng):
    """생활 소음 사건 목록 [(시작 프레임, 소음 프레임 파워)]."""
    P = to_p(mel)[:, BAND].sum(1)
    ref = {p: np.median(P[ph == p]) for p in np.unique(ph) if (ph == p).sum() > 30}
    ref_all = np.median(P[ph != "정지"])
    ev, t = [], 0
    while True:
        t += int(rng.integers(10, 71))
        d = int(rng.integers(5, 31))
        if t + d >= T:
            break
        clip = clips[int(rng.integers(0, len(clips)))]
        nfr = int(d * SR / HOP)
        off = int(rng.integers(0, len(clip)))
        seg = np.tile(clip, (int(np.ceil((nfr + off) / len(clip))) + 1, 1))[off:off + nfr]
        bp = seg[:, BAND].sum(1)
        act = bp > bp.max() * 0.01
        g = ref.get(ph[t], ref_all) * 10 ** (level / 10) / max(bp[act].mean(), 1e-20)
        ev.append((int(sec_edges(t)[-1]), (g * seg).astype(np.float32)))
        t += d
    return ev


def add_events(F, ev):
    F2 = F.copy()
    for f0, N in ev:
        n = min(len(N), len(F2) - f0)
        if n > 0:
            F2[f0:f0 + n] += N[:n]
    return F2


# ---------------------------------------------------------------- 판정
def run_pipeline(det, gate, F, ph_full):
    mel, T = to_seconds(F, len(ph_full))
    X, P, S = segments(mel, ph_full[:T], GROUPS)
    o, s = np.zeros(len(P), bool), np.zeros(len(P), bool)
    for p in det.m:
        mp = P == p
        if not mp.any():
            continue
        d, _ = det.m[p][0].score(X[mp])
        o[mp] = p_value(det.m[p][1]["knn"], d) < ALPHA
        d2, _ = det.ms[p][0].score(shape(X[mp]))
        s[mp] = p_value(det.ms[p][1]["knn"], d2) < ALPHA
    noise = np.zeros(len(P), bool)
    cand = np.flatnonzero(o)
    if len(cand):
        e = sec_edges(int(S.max()) + 11)
        k0 = e[S[cand]]
        frames = [F[k:k + SEG_FRAMES] for k in k0]
        pr = gate.probs(frames)
        noise[cand] = pr >= gate.thr
    res = {"windows": len(P), "exceed": int(o.sum()), "held": int((o & noise).sum()),
           "size_only": int((o & ~s).sum())}
    for v, e in (("V0", o), ("V1", o & ~noise), ("V2", o & s & ~noise)):
        a = apply_rule(e, *RULE)
        res[f"{v}_alarm"] = bool(a.any())
        res[f"{v}_onsets"] = int((np.diff(np.r_[0, a.astype(int)]) == 1).sum())
        res[f"{v}_first_min"] = S[np.argmax(a)] / 60 if a.any() else np.nan
        res[f"{v}_phases"] = "|".join(sorted(set(P[a])))
    return res


def scenarios(clips):
    """(케이스, 설명, 기대, 함수(F, mel, ph, cid) -> F)"""
    def noise(level):
        return lambda F, mel, ph, cid: add_events(F, household_events(len(ph), ph, mel, clips, level,
                                                                      rng_for(cid, f"hh{level}")))
    cs = [("N-1", "정상", "경보 없음", lambda F, mel, ph, cid: F)]
    for lv in (-10, -5, 0, 5):
        cs.append(("N-3", f"정상 + 생활 소음 {lv:+d}dB", "경보 없음", noise(lv)))
    for g in (-6, 6):
        cs.append(("N-4", f"센서 크기 {g:+d}dB", "경보 없음 (센서 점검)", lambda F, mel, ph, cid, g=g: F * 10 ** (g / 10)))
    cs += [
        ("S-1", "베어링 흉내 +2dB", "경보",
         lambda F, mel, ph, cid: mel_change(F, mel, ph, lambda m, p: add_band(m, p, ROTATE, 200, 2000, 2))),
        ("S-3", "충격음 흉내 +6dB (탈수)", "경보",
         lambda F, mel, ph, cid: mel_change(F, mel, ph, lambda m, p: add_band(m, p, ("탈수",), 1000, 5500, 6))),
        ("S-6", "끊겼다 났다 +6dB", "경보",
         lambda F, mel, ph, cid: mel_change(F, mel, ph, lambda m, p: add_band(m, p, ROTATE, 200, 2000, 6,
                                                                              ON_20_40(len(m))))),
        ("S-1+N", "베어링 흉내 +2dB + 생활 소음 0dB", "경보",
         lambda F, mel, ph, cid: noise(0)(mel_change(F, mel, ph, lambda m, p: add_band(m, p, ROTATE, 200, 2000, 2)),
                                          mel, ph, cid)),
    ]
    return cs, noise


def summarize(df):
    rows = []
    for key, g in df.groupby(["case", "desc", "expect"], sort=False):
        r = dict(zip(["case", "desc", "expect"], key))
        r["세탁 수"] = len(g)
        hours = g.windows.sum() * 10 / 3600
        r["보류 비율%(이상 후보 중)"] = round(g.held.sum() / max(g.exceed.sum(), 1) * 100, 1)
        r["크기만 변함%(이상 후보 중)"] = round(g.size_only.sum() / max(g.exceed.sum(), 1) * 100, 1)
        for v in VARIANTS:
            r[f"{v} 경보 난 세탁%"] = round(g[f"{v}_alarm"].mean() * 100, 1)
            r[f"{v} 시간당 경보"] = round(g[f"{v}_onsets"].sum() / hours, 2)
            r[f"{v} 첫 경보(분)"] = round(g[f"{v}_first_min"].median(), 1)
            r[f"{v} 3번중2번%"] = round(repeat_rate(g[f"{v}_phases"].tolist()), 1)
        rows.append(r)
    return pd.DataFrame(rows)


def write_summary(res, gate):
    L = ["파이프라인 시험: 1) k-NN 이상 -> 2) 생활 소음 판별(CRNN) -> 3) 카운트 -> 4) 반복(3번 중 2번 같은 단계) 알림",
         f"소음 판별 기준값 {gate.thr:.3f}. 생활 소음은 판별기 학습에 쓰지 않은 시험용 클립.",
         "V0 = k-NN만, V1 = k-NN + 소음 판별, V2 = 전체 (k-NN + (가) 크기 변화 검사 + 소음 판별)",
         "각 칸: 세탁 1회 경보 난 세탁% / 4) 세탁 3번 뒤 '고장 의심(반복)'이 될 확률%", ""]
    hdr = f"  {'케이스':<36}{'n':>4}{'보류%':>7}{'크기%':>7}" + "".join(f"{VARIANTS[v]:>22}" for v in VARIANTS)
    L.append(hdr)
    for _, r in res.iterrows():
        cells = "".join(f"{r[f'{v} 경보 난 세탁%']:>12.1f} /{r[f'{v} 3번중2번%']:>7.1f}" for v in VARIANTS)
        L.append(f"  {r.case + ' ' + r.desc:<36}{r['세탁 수']:>4}{r['보류 비율%(이상 후보 중)']:>7.1f}"
                 f"{r['크기만 변함%(이상 후보 중)']:>7.1f}{cells}   (기대: {r.expect})")
    L += ["", "보류% = k-NN 이상 후보 중 생활 소음으로 보고 보류한 비율, 크기% = 크기만 변함으로 본 비율",
          "첫 경보(분, V2): " + ", ".join(f"{r.case} {r.desc} {r['V2 첫 경보(분)']}" for _, r in res.iterrows()
                                         if not np.isnan(r["V2 첫 경보(분)"]) and not r.case.startswith("N"))]
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def figure(res):
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    normal_side = res.case.str.startswith("N")
    res = pd.concat([res[normal_side], res[~normal_side]], ignore_index=True)   # 정상 계열을 왼쪽에
    labels = [f"{r.desc}" for _, r in res.iterrows()]
    x = np.arange(len(res))
    fig, ax = plt.subplots(figsize=(14, 4.8))
    spec = [("V0 경보 난 세탁%", "#c9c9c9", "k-NN만 (세탁 1회 경보)"),
            ("V2 경보 난 세탁%", "#7fb1ea", "전체 파이프라인 (세탁 1회 경보)"),
            ("V2 3번중2번%", "#257de0", "전체 파이프라인 + 반복 → 고장 의심 알림")]
    for i, (col, c, name) in enumerate(spec):
        ax.bar(x + (i - 1) * 0.27, res[col], 0.27, color=c, label=name)
    sep = int(np.flatnonzero(~res.case.str.startswith("N").values)[0]) - 0.5
    ax.axvline(sep, color="#191919", lw=0.8)
    ax.text(sep - 0.2, 104, "← 정상인데 경보 (낮을수록 좋음)", ha="right", fontsize=9)
    ax.text(sep + 0.2, 104, "고장(흉내·실제)인데 경보 (높을수록 좋음) →", ha="left", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("%")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.3)
    fig.legend(loc="upper right", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("이상음 판정 파이프라인 시험 (생활 소음 = 판별기가 처음 듣는 진짜 소음 녹음)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG_OUT / "T3_pipeline.png", dpi=150)
    plt.close(fig)


def main():
    import torch
    torch.set_num_threads(8)
    t0 = time.time()
    gate = NoiseGate()
    clips, meta = load_clips()
    test_clips = [clips[i] for i in np.flatnonzero(meta.split == "test")]
    idx = load_index("all")
    base = idx[(idx["실내온도"] == 16) & (idx["녹음설정"] == "A")]
    normal = base[base.label == 0].cycle_id.values
    cs, noise = scenarios(test_clips)
    rows = []

    def load_cycle(cid):
        ph = np.array(PHASES, dtype=object)[np.load(FEAT_DIR / f"{cid}.npz")["phase"]]
        F = cycle_frames(ROOT / idx.set_index("cycle_id").loc[cid, "audio_path"])
        mel, T = to_seconds(F, len(ph))
        return F, mel, ph[:T]

    for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(normal)):
        print(f"[교차검증 {fold + 1}/5] ({time.time() - t0:.0f}초)", flush=True)
        det = Detector(normal[tr])
        for cid in normal[te]:
            F, mel, ph = load_cycle(cid)
            for case, desc, expect, fn in cs:
                rows.append({"case": case, "desc": desc, "expect": expect, "cycle_id": cid,
                             **run_pipeline(det, gate, fn(F, mel, ph, cid), ph)})
            print(f"   {cid} ({time.time() - t0:.0f}초)", flush=True)

    print(f"[전체 판정기] ({time.time() - t0:.0f}초)", flush=True)
    det = Detector(normal)
    ext = [("F-1", "실제 고장 A (16℃)", "경보", (idx.label == 1) & (idx["실내온도"] == 16) & (idx["녹음설정"] == "A"), [None, 0]),
           ("F-3", "실제 고장 32℃ (설정 A)", "경보", (idx.label == 1) & (idx["실내온도"] == 32) & (idx["녹음설정"] == "A"), [None]),
           ("N-2", "25℃ 정상", "경보 없음", (idx.label == 0) & (idx["실내온도"] == 25), [None])]
    for case, desc, expect, m, levels in ext:
        for cid in idx[m].cycle_id:
            F, mel, ph = load_cycle(cid)
            for lv in levels:
                F2 = F if lv is None else noise(lv)(F, mel, ph, cid)
                d = desc if lv is None else f"{desc} + 생활 소음 {lv:+d}dB"
                rows.append({"case": case if lv is None else case + "+N", "desc": d, "expect": expect,
                             "cycle_id": cid, **run_pipeline(det, gate, F2, ph)})
        print(f"   {desc} ({time.time() - t0:.0f}초)", flush=True)

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "cycles.csv", index=False, encoding="utf-8-sig")
    res = summarize(df)
    res.to_csv(OUT / "results.csv", index=False, encoding="utf-8-sig")
    write_summary(res, gate)
    figure(res)
    print(f"끝 ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
