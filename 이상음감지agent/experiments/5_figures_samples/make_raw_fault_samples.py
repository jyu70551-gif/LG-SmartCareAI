"""lg_audio 변형 더미 고장음(R) + 대조(C) 10초 샘플. 정상기(becken 정상) 녹음의 해당 구간에 SNR 0 / -6 dB로 섞음.
출력: data/synthetic_faults/raw/<코드>_{clean,fault_snr0,fault_snr-6,control_snr0}.wav, README.md
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf
from common import OUT, SR, cycle_files, DATA
from fault_scenarios import mix
from raw_fault_scenarios import RAW, make

DST = DATA / "synthetic_faults" / "raw"
rng = np.random.default_rng(2)
if __name__ == "__main__":
    DST.mkdir(parents=True, exist_ok=True)
    seg = pd.read_csv(OUT / "segments.csv")
    pl = pd.read_csv(OUT / "step15_plateaus.csv")
    p = pl[pl.cycle.str.contains("becken_BWM") & (pl.sharp >= 15) & (pl.end - pl.start >= 30) & pl.rpm.between(1000, 1250)]
    p = p.iloc[len(p) // 2]; c0 = p.cycle; s = seg[seg.cycle == c0]
    where = {"탈수": (int(p.start) + 5, p.rpm / 60), "급수": (int(s[s.stage == "급수"].sort_values("dur").iloc[-1].start) + 5, 0.8),
             "세탁": (int(s[(s.stage == "세탁") & (s.motor_frac > 0.6)].sort_values("dur").iloc[-1].start) + 30, 0.8),
             "배수": (int(s[s.stage == "배수"].sort_values("dur").iloc[-1].start) + 5, 1.0)}
    rows = []
    for code, (kor, stage, src, desc) in RAW.items():
        t0, f = where[stage]
        y, _ = sf.read(cycle_files()[c0][0], start=t0 * SR, stop=(t0 + 10) * SR, dtype="float32")
        fault = make(code, len(y), SR, f, rng); ctrl = make(code, len(y), SR, f, rng, control=True)
        outs = {"clean": y, "fault_snr0": mix(y, fault, 0), "fault_snr-6": mix(y, fault, -6), "control_snr0": mix(y, ctrl, 0)}
        pk = max(np.abs(v).max() for v in outs.values())
        for tag, v in outs.items():
            sf.write(DST / f"{code}_{tag}.wav", v / pk * 0.9, SR)
        rows.append(f"| {code} | {kor} | {stage} | {src} | {desc} |")
    (DST / "README.md").write_text(
        "# lg_audio 변형 더미 고장음\n\n**실제 고장 녹음이 아니다.** 원본은 LG 정상 작동음(휴대폰 녹음)이고, 이를 고장처럼 변형해 "
        "정상기 LARCO 녹음 10초에 섞었다. `control_snr0`은 같은 원본을 변형 없이 섞은 대조다.\n\n"
        "| 코드 | 시나리오 | 구간 | 원본 | 변형 |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))
