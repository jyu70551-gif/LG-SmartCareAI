"""더미 고장음 10초 샘플 + 스펙트로그램 비교 그림.

정상기(becken 정상) 녹음의 해당 단계 10초에 시나리오 성분을 SNR 0 / -6 dB로 섞는다.
탈수 시나리오(S1, S4, S5)는 실제 탈수 정속 구간(step15 측정 rpm)에서 자르고 그 rpm으로 회전 연동 성분을 만든다.
출력: data/synthetic_faults/<시나리오>_{clean,snr0,snr-6}.wav, README.md, outputs/figures/synthetic_faults.png
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, soundfile as sf, librosa, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import OUT, SR, cycle_files, DATA
from fault_scenarios import SCENARIOS, make, mix

plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
DST = DATA / "synthetic_faults"
WASH_ROT = 0.8   # 세탁 중 드럼 회전 약 48 rpm 가정 [확인 필요]
rng = np.random.default_rng(1)

if __name__ == "__main__":
    DST.mkdir(exist_ok=True)
    seg = pd.read_csv(OUT / "segments.csv")
    pl = pd.read_csv(OUT / "step15_plateaus.csv")
    pl = pl[pl.cycle.str.contains("becken_BWM") & (pl.sharp >= 15) & (pl.end - pl.start >= 30) & (pl.rpm.between(1000, 1250))]
    p = pl.iloc[len(pl) // 2]
    spin = (p.cycle, int(p.start) + 5, p.rpm / 60)
    c0 = p.cycle
    s = seg[seg.cycle == c0]
    pick = {"급수": s[s.stage == "급수"].sort_values("dur").iloc[-1], "세탁": s[(s.stage == "세탁") & (s.motor_frac > 0.6)].sort_values("dur").iloc[-1],
            "배수": s[s.stage == "배수"].sort_values("dur").iloc[-1]}
    rows = []
    fig, ax = plt.subplots(len(SCENARIOS), 3, figsize=(15, 3 * len(SCENARIOS)), constrained_layout=True)
    for k, (name, (kor, stage, desc)) in enumerate(SCENARIOS.items()):
        if name in ("S1_bearing", "S4_damper", "S5_belt"):
            cyc, t0, f_rot = spin; where = f"탈수 정속 {f_rot * 60:.0f} rpm"
        else:
            r = pick[stage]; cyc, t0 = c0, int(r.start + min(30, r.dur / 3))
            f_rot = WASH_ROT if stage == "세탁" else 0
            where = {"급수": "급수", "세탁": "세탁(교반)", "배수": "배수(탈수 전)"}[stage]
        y, _ = sf.read(cycle_files()[cyc][0], start=t0 * SR, stop=(t0 + 10) * SR, dtype="float32")
        comp = make(name, len(y), SR, max(f_rot, 0.1), rng)
        outs = {"clean": y, "snr0": mix(y, comp, 0), "snr-6": mix(y, comp, -6)}
        peak = max(np.abs(v).max() for v in outs.values())
        for tag, v in outs.items():
            sf.write(DST / f"{name}_{tag}.wav", v / peak * 0.9, SR)
        for j, tag in enumerate(outs):
            S = librosa.amplitude_to_db(np.abs(librosa.stft(outs[tag], n_fft=1024, hop_length=256)), ref=np.max)
            librosa.display.specshow(S, sr=SR, hop_length=256, x_axis="time", y_axis="linear", ax=ax[k, j], vmin=-80, vmax=0, cmap="magma") \
                if hasattr(librosa, "display") else ax[k, j].imshow(S, origin="lower", aspect="auto", vmin=-80, vmax=0, cmap="magma")
            ax[k, j].set_title(f"{kor} · {where} · {'정상' if tag == 'clean' else tag.replace('snr', 'SNR ') + ' dB'}", fontsize=9)
        rows.append(f"| {name} | {kor} | {where} | {desc} |")
    fig.suptitle("더미 고장음 6종 (정상 녹음 + 합성 고장 성분) — 실제 고장 녹음 아님", fontsize=13)
    fig.savefig(OUT / "figures" / "synthetic_faults.png", dpi=110)
    (DST / "README.md").write_text(
        "# 더미 고장음 (합성)\n\n**실제 고장 녹음이 아니다.** 정상기(becken BWM5381IX 정상) LARCO 녹음 10초에 "
        "`fault_scenarios.py`로 합성한 고장 성분을 더했다. 각 고장의 물리적 특징을 단순화한 것이며, "
        "이 데이터로 얻은 탐지율은 '이런 성분이 섞이면 잡힌다'까지만 의미한다.\n\n"
        "파일: `<시나리오>_clean.wav`(정상), `_snr0.wav`(성분 = 녹음과 같은 크기), `_snr-6.wav`(녹음보다 6 dB 작게). "
        "세 파일은 같은 배율로 정규화해 크기 비교가 된다.\n\n"
        "| 코드 | 시나리오 | 넣은 구간 | 합성 방법 |\n|---|---|---|---|\n" + "\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))
