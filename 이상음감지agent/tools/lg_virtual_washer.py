"""LG 공식 음성 기반 가상 세탁기로 ①~⑤ 전체 흐름 시험 (2026-12-02 결정: 정상음·이상음 모두 LG 공식 음성 기반, 단계는 정답 단계 = 센서 단계 구분이 맞았다고 가정).

정상 세탁 만들기 (세탁 1회 ≈ 10분으로 줄임)
  ① 단계 = 만들 때 붙인 정답 단계(센서 단계 구분이 맞았다고 가정. LG 공식 17종으로는 단계 모델을 학습할 수 없음, tools/lg_stage_check.py)
  급수 60초 : 02·03 급수 소리 (+ 01 도어 잠금 처음)
  세탁 300초: 03·04 철퍼덕·딸그락, 05 우웅 퉁퉁, 05 물 순환, 02 모터 기어, 04 세탁통 흔들림
  배수 240초: 06 탈수 배수 60초 → 탈수 180초 (07·08 탈수 진입·고속, 09 덜덜덜·타닥타닥, 06 쇠갈림, 07 타다닥, 08 텅텅)
  클립에서 2~8초 조각을 무작위로 잘라 이어 붙임, 조각마다 ±2 dB, 세탁마다 ±1.5 dB, 아주 작은 배경 잡음
  ②-b용 드럼 회전 성분: LG 클립은 휴대폰 녹음·탈수 진입 구간이라 정속 rpm이 안 잡힌다(1,384~1,742 rpm 흔들림, 정속 구간 0).
       그래서 탈수 마지막 150초에 rpm/60 Hz 기본파+배음 2개를 합성해 넣는다(LG 정상음 + 합성 회전 성분).
       rpm 단계: 1,400(빨래 보통 60%) / 1,200(무거운 빨래 40%, 세탁기가 스스로 낮춤 — LARCO에서 확인), 세탁마다 ±0.05%
고장 시나리오 = LG 공식 정상음을 변형해 만든 고장 시나리오 데이터 (soundcare/dummy_faults_lg.py R1~R6), 해당 단계 60초에 섞음.
  대조 = 같은 원본을 변형 없이(control). 탈수 느림 = 그 세탁의 rpm 단계 × 0.99.
순서: 가상 세탁기(시드) 3대 × [정상 40회] 와 [정상 15회 → 고장 10회]
측정: 정상 40회의 사건·주의·고장 의심(잘못된 알림), 고장마다 사건 비율·고장 의심 뜬 기기 수·첫 고장 의심 시점
실행: python tools/lg_virtual_washer.py   출력: outputs/results/lg_virtual_washer.txt
"""
import sys, glob, os
from pathlib import Path
from datetime import datetime, timedelta
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, librosa
from concurrent.futures import ProcessPoolExecutor
from soundcare.config import RESULTS, DATA, SR
from soundcare.features import window_feats
from soundcare.level import window_level
from soundcare.monitor import WasherMonitor
from soundcare import rpm as R
from soundcare.dummy_faults import mix
from soundcare import dummy_faults_lg as lg

POOL = {0: ["02_급수시", "03_급수시"],
        1: ["03_세탁시_철퍼덕", "04_세탁시_철퍼덕", "05_세탁_시_우", "05_세탁_헹굼", "02_모터_기어", "04_세탁통을"],
        "drain": ["06_탈수_배수"],
        "spin": ["07_탈수_진입", "08_탈수_진입", "09_탈수_할_때", "09_탈수시_타닥", "06_급탈수", "07_탈수_시_타다닥", "08_탈수_초반"]}
RARE = {"06_급탈수", "07_탈수_시_타다닥", "08_탈수_초반", "04_세탁통을"}       # 가끔 나는 소리: 뽑힐 확률 1/4
LEN = {0: 60, 1: 300, 2: 240}
TIERS, HEAVY = [1400, 1200], 0.4
N_NORMAL, ON, WATCH, SEEDS = 40, 15, 10, [1, 2, 3]
FAULTS = [(c, s) for c in lg.RAW for s in (0, -6)] + [(c, "대조") for c in lg.RAW] + [("SLOW", 0)]


def clip(prefix):
    f = [p for p in glob.glob(str(DATA / "lg_audio" / "*.mp3")) if os.path.basename(p).startswith(prefix)][0]
    return librosa.load(f, sr=SR)[0].astype(np.float64)


CLIPS = {p: clip(p) for k in POOL for p in POOL[k] + (["01_도어"] if k == 0 else [])}


def collage(names, sec, rng):
    out, n = [], int(sec * SR)
    w = np.array([0.25 if x in RARE else 1.0 for x in names]); w /= w.sum()
    fade = int(0.05 * SR)
    while sum(map(len, out)) < n:
        y = CLIPS[names[rng.choice(len(names), p=w)]]
        L = min(len(y), int(rng.uniform(2, 8) * SR)); a = rng.integers(0, len(y) - L + 1)
        seg = y[a:a + L] / (np.sqrt(np.mean(y ** 2)) + 1e-12) * 10 ** (rng.uniform(-2, 2) / 20)
        seg[:fade] *= np.linspace(0, 1, fade); seg[-fade:] *= np.linspace(1, 0, fade)
        out.append(seg)
    return np.concatenate(out)[:n]


def rotation(n, rpm, rng):
    t = np.arange(n) / SR; f = rpm / 60
    x = sum(a * np.sin(2 * np.pi * k * f * t + rng.uniform(0, 6.3)) for k, a in [(1, 1.0), (2, 0.5), (3, 0.3)])
    return x / np.sqrt(np.mean(x ** 2))


def wash(seed, i, fault=None):
    """세탁 1회 오디오와 단계 번호(초 단위)."""
    rng = np.random.default_rng([seed, i, 0 if fault is None else FAULTS.index(fault) + 1])
    tier = TIERS[int(rng.random() < HEAVY)] * (1 + rng.normal(0, 0.0005))
    fill = np.r_[collage(["01_도어"], 3, rng), collage(POOL[0], LEN[0] - 3, rng)]
    washp = collage(POOL[1], LEN[1], rng)
    drain, spin = collage(POOL["drain"], 60, rng), collage(POOL["spin"], LEN[2] - 60, rng)
    code, snr = fault if fault else (None, None)
    if code == "SLOW":
        tier *= 0.99
    k = int(150 * SR)
    spin[-k:] = mix(spin[-k:], rotation(k, tier, rng), -6)               # 합성 회전 성분 (탈수 음량 대비 -6 dB)
    parts = {0: fill, 1: washp, 2: np.r_[drain, spin]}
    if code and code != "SLOW":
        sid = {"급수": 0, "세탁": 1, "배수": 2, "탈수": 2}[lg.RAW[code][1]]
        y = parts[sid]; L = min(len(y), 60 * SR)
        a = (len(y) - L) if code in ("R1_bearing", "R4_damper", "R5_motor") else int(rng.integers(0, len(y) - L + 1))
        comp = lg.make(code, L, SR, tier / 60 / 16, rng, control=(snr == "대조"))   # 드럼 1회전 ≈ 0.8~1.5 Hz (세탁 중 회전)
        y[a:a + L] = mix(y[a:a + L], comp, 0 if snr == "대조" else snr)
    g = 10 ** (rng.uniform(-1.5, 1.5) / 20)
    y = np.concatenate([parts[0], parts[1], parts[2]]) * g * 0.05
    y = (y + rng.normal(0, 1e-4, len(y))).astype(np.float32)
    st_sec = np.r_[np.zeros(LEN[0]), np.ones(LEN[1]), np.full(LEN[2], 2)].astype(int)
    return y, st_sec


def analyse(args):
    seed, i, fault = args
    y, st_sec = wash(seed, i, fault)
    F, S = window_feats(y)
    st = st_sec[S.astype(int)]
    lv = window_level(y, S)
    rp = [p["rpm"] for p in R.plateaus(np.asarray(y[(LEN[0] + LEN[1] + 60) * SR:], np.float64))]
    return (seed, i, fault), (F, S, st, lv, rp)


def run(seq):
    mon = WasherMonitor(safety=True); t0 = datetime(2026, 1, 1); out = []
    for i, (F, S, st, lv, rp) in enumerate(seq):
        out.append(mon.add_wash(i, t0 + timedelta(days=i), F, S, st, rp, lv, "표준"))
    return out


def name(f):
    if f[0] == "SLOW":
        return "탈수 느림 (rpm 단계 × 0.99)"
    kor, stg = lg.RAW[f[0]][:2]
    return f"{kor} ({stg}) " + ("대조: 원본 그대로 0 dB" if f[1] == "대조" else f"{f[1]:+d} dB")


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    jobs = [(s, i, None) for s in SEEDS for i in range(N_NORMAL)] + [(s, i, f) for s in SEEDS for f in FAULTS for i in range(ON, ON + WATCH)]
    print(f"가상 세탁 {len(jobs)}회 만드는 중...", flush=True)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as ex:
        W = dict(ex.map(analyse, jobs, chunksize=4))
    log("LG 공식 음성 기반 가상 세탁기 시험 (단계 = 정답 단계, 정상음·고장 시나리오 모두 LG 공식 음성 기반, 회전 성분만 합성)")
    log(f"가상 세탁기 {len(SEEDS)}대, 정상 {N_NORMAL}회 / 고장은 정상 {ON}회 뒤 {WATCH}회\n")
    rows = []
    for s in SEEDS:
        res = run([W[(s, i, None)] for i in range(N_NORMAL)])
        J = [r for r in res if r["sound_role"] == "judge"]; al = [x for r in res for x in r["alerts"]]
        rj = [r for r in res if r["rpm_role"] == "judge"]
        rows.append(dict(seed=s, 판정=len(J), 사건=np.mean([bool(r["sound_events"]) for r in J]) * 100, 큰소리=np.mean([bool(r["level_events"]) for r in J]) * 100,
                         느림=np.mean([r["slow"] for r in rj]) * 100 if rj else np.nan, rpm판정=len(rj),
                         주의=sum(x.startswith("주의") for x in al), 고장의심=sum(x.startswith("고장 의심") for x in al)))
    N = pd.DataFrame(rows)
    log("[정상 40회] 판정 세탁 중 % / 알림은 합계")
    log(N.round(1).to_string(index=False))
    log("\n[고장 시나리오] 고장 10회 동안: 사건 비율(지속 이상음/큰 소리/탈수 느림 중 하나), 고장 의심 뜬 기기 수/3, 첫 고장 의심(고장 시작 후 몇 번째)")
    for f in FAULTS:
        ev, first, kinds = [], [], {}
        for s in SEEDS:
            res = run([W[(s, i, None)] for i in range(ON)] + [W[(s, i, f)] for i in range(ON, ON + WATCH)])
            fa = None
            for j, r in enumerate(res[ON:]):
                ev.append(bool(r["sound_events"]) or bool(r["level_events"]) or r["slow"])
                for x in r["alerts"]:
                    if x.startswith("고장 의심"):
                        kinds[x.split(":")[1].split("반복")[0].strip()] = 1
                        fa = fa or j + 1
            first.append(fa)
        got = [x for x in first if x]
        log(f"  {name(f)}: 사건 {np.mean(ev) * 100:.0f}%, 고장 의심 {len(got)}/3" + (f" (첫 {int(np.median(got))}번째, 종류 {'·'.join(kinds)})" if got else ""))
    log("\n읽는 법: 고장은 고장 의심이 떠야 하고, 정상·대조(원본 그대로)는 안 떠야 한다. 대조가 뜨면 '고장다움'이 아니라 '새 소리'를 잡은 것.")
    (RESULTS / "lg_virtual_washer.txt").write_text("\n".join(lines), encoding="utf-8")
