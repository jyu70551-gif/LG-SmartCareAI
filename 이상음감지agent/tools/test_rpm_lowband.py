"""②-b 기기 탑재용 저역 rpm 계산 검증: 원래 계산(11025 Hz, 2^18점 FFT, 메모리 약 2 MB)과
저역 계산(525 Hz로 낮춰 2^14점 FFT, 약 64 KB — 아두이노 Nano ESP32급에서 가능)이 같은 결과를 내는가.

LARCO 기기 4대의 모든 세탁 전체 오디오를 soundcare.rpm.wash_plateaus(소리만: 탈수 후보 구간 → 정속 구간, 험은 세탁 중앙값)로
원래 계산과 저역 계산 두 번 처리하고, 최종 평가에 쓴 캐시(experiments step15·18)와도 비교한다.
  1) 짝 비교: 같은 시각의 정속 구간끼리 rpm 차이(%), 구간 수
  2) 판정 비교: 각 정속 구간 목록으로 탈수 느림 판정(자기 기준선 / 고장기는 같은 모델 정상기 처음 10회 모델 기준)
실행: python tools/test_rpm_lowband.py [작업 프로세스 수=4]
출력: outputs/cache/rpm_lowband/<세탁>.csv(두 방식 정속 구간, 이어서 계산 가능), outputs/results/rpm_lowband.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf
from concurrent.futures import ProcessPoolExecutor
from soundcare.config import CACHE, RESULTS, SR, AUDIO_DIR, AUDIO_META, MODEL_REF_WASHES
from soundcare import rpm
from soundcare.reference import cached_plateaus

MACHINES = ["becken_BWM5381IX", "KUNFT_KWM5316", "KUBO-1_KBWM8321", "becken-flt_BWM5381IX"]
PART = CACHE / "rpm_lowband"                 # 세탁마다 따로 저장 → 중간에 끊겨도 이어서 계산


def one(args):
    cycle, path = args
    dst = PART / f"{cycle}.csv"
    if dst.exists():
        return cycle
    y, _ = sf.read(path, dtype="float32")
    rows = [dict(cycle=cycle, mode=mode, **p) for mode, low in [("full", False), ("low", True)] for p in rpm.wash_plateaus(y, low=low)]
    pd.DataFrame(rows, columns=["cycle", "mode", "start", "end", "rpm", "sharp"]).to_csv(dst.with_suffix(".tmp"), index=False)
    dst.with_suffix(".tmp").replace(dst)
    return cycle


def judge(pl, order, centers=None):
    base = rpm.RpmBaseline(centers); res = []
    for c in order:
        r = base.step(c, pl[pl.cycle == c].rpm.values)
        res.append(r)
    J = [r for r in res if r["role"] == "judge"]
    slow = [i + 1 for i, r in enumerate(res) if r.get("slow")]
    return len(J), sum(r["slow"] for r in J), (slow[2] if len(slow) >= 3 else None)


if __name__ == "__main__":
    am = pd.read_csv(AUDIO_META); am["cycle"] = am.file_name.str.replace(".wav", "", regex=False)
    am["t"] = pd.to_datetime(am.timestamp).dt.tz_localize(None); am = am.set_index("cycle")
    flac = {p.stem: p for p in AUDIO_DIR.rglob("*.flac")}
    order = {m: sorted([c for c in am[am.machine == m].index if c in flac], key=lambda c: am.loc[c, "t"]) for m in MACHINES}
    PART.mkdir(exist_ok=True)
    jobs = [(c, flac[c]) for m in MACHINES for c in order[m] if not (PART / f"{c}.csv").exists()]
    print(f"남은 세탁 {len(jobs)}", flush=True)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        for k, _ in enumerate(ex.map(one, jobs), 1):
            if k % 20 == 0:
                print(f"  {k}/{len(jobs)} 세탁", flush=True)
    P = pd.concat([pd.read_csv(f) for f in PART.glob("*.csv")])
    F, L = P[P["mode"] == "full"], P[P["mode"] == "low"]
    C = cached_plateaus()
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    log("②-b 저역 rpm 계산(525 Hz, 2^14점 FFT) vs 원래 계산(11025 Hz, 2^18점 FFT) — LARCO 4대 배수 구간")
    # 1) 짝 비교: 같은 세탁에서 시간이 절반 이상 겹치는 구간
    pairs = []
    for c, f in F.groupby("cycle"):
        l = L[L.cycle == c]
        for r in f.itertuples():
            ov = (np.minimum(l.end, r.end) - np.maximum(l.start, r.start)) / (r.end - r.start)
            if len(l) and ov.max() >= 0.5:
                pairs.append((l.rpm.values[ov.argmax()] / r.rpm - 1) * 100)
    d = np.abs(pairs)
    log(f"\n정속 구간 수: 원래 {len(F)}, 저역 {len(L)}, 짝 {len(pairs)} (원래 구간의 {len(pairs) / len(F) * 100:.0f}%)")
    log(f"짝 rpm 차이: 중앙값 {np.median(d):.4f}%, 95% {np.percentile(d, 95):.4f}%, 최대 {d.max():.3f}%, 0.1% 넘는 짝 {int((d > 0.1).sum())}개 "
        f"(탈수 느림 기준 0.5%)")
    # 2) 판정 비교
    log("\n탈수 느림 판정 (판정 세탁 / 느림 / 느림 3회째 세탁)")
    ref = lambda pl: rpm.centers_from(rpm.clean_rpms(pl[pl.cycle.isin([c for c in order["becken_BWM5381IX"] if c in set(pl.cycle)][:MODEL_REF_WASHES])].rpm.values))
    for m in MACHINES:
        out = []
        for name, pl in [("캐시", C), ("원래", F), ("저역", L)]:
            out.append(f"{name} {judge(pl, order[m], ref(pl) if 'flt' in m else None)}")
        log(f"  {m}: " + " | ".join(out))
    (RESULTS / "rpm_lowband.txt").write_text("\n".join(lines), encoding="utf-8")
