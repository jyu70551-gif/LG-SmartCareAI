"""귀로 정상기/고장기를 구분할 수 있을까? — 지각 요소 비교 + 블라인드 청취 키트.

샘플(data/samples_10s)의 탈수 정속 클립에서 사람이 듣는 세 요소를 잰다.
  크기     A가중 RMS (dB)
  밝기     스펙트럼 무게중심 (Hz)  — 음색이 맑게/둔하게 들리는 정도
  음높이   회전음 기본 주파수 (rpm/60, Hz)
비교
  기기 간 차이   같은 조건·같은 단계의 정상 클립 vs 고장 클립
  자연 변동     같은 사이클 안에서 같은 단계를 다시 돌 때 생기는 차이 (같은 기기)
기기 간 차이가 자연 변동보다 작으면 귀로 구분할 근거가 없다.
출력: outputs/listening_check_report.txt, data/listening_test/ (A/B 짝 + 정답지는 answer_key.csv)
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import itertools, shutil
import numpy as np, pandas as pd, soundfile as sf, librosa
from common import OUT, DATA, SR

S = DATA / "samples_10s"


def a_weight_db(x):
    f = np.fft.rfftfreq(len(x), 1 / SR); X = np.abs(np.fft.rfft(x)) ** 2
    f2 = f ** 2
    ra = (12194 ** 2 * f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2) + 1e-30)
    return 10 * np.log10((X * ra ** 2).sum() / len(x) ** 2 + 1e-20)


if __name__ == "__main__":
    m = pd.read_csv(S / "manifest.csv")
    sp = m[m.stage == "탈수 정속"].copy()
    feats = []
    for r in sp.itertuples():
        x, _ = sf.read(S / r.file, dtype="float32")
        feats.append(dict(loud=a_weight_db(x), bright=float(librosa.feature.spectral_centroid(y=x, sr=SR).mean()),
                          f0=r.rpm / 60))
    sp = pd.concat([sp.reset_index(drop=True), pd.DataFrame(feats)], axis=1)
    sp["step"] = sp.file.str.extract(r"spin(\d+)")[0].astype(int)

    rows_between, rows_within = [], []
    for (cond, step), g in sp.groupby(["condition", "step"]):
        n, f = g[g.label == "정상음"], g[g.label == "고장음"]
        for a, b in itertools.product(n.itertuples(), f.itertuples()):
            rows_between.append(dict(loud=abs(a.loud - b.loud), bright=abs(a.bright - b.bright) / a.bright * 100,
                                     pitch=abs(a.f0 - b.f0) / a.f0 * 100, signed_pitch=(b.f0 - a.f0) / a.f0 * 100))
        for _, gg in g.groupby("cycle"):
            for a, b in itertools.combinations(gg.itertuples(), 2):
                rows_within.append(dict(loud=abs(a.loud - b.loud), bright=abs(a.bright - b.bright) / a.bright * 100,
                                        pitch=abs(a.f0 - b.f0) / a.f0 * 100))
    B, W = pd.DataFrame(rows_between), pd.DataFrame(rows_within)
    lines = [f"탈수 정속 클립 {len(sp)}개 (정상 {int((sp.label == '정상음').sum())}, 고장 {int((sp.label == '고장음').sum())})",
             f"기기 간 짝 {len(B)}개, 같은 사이클 안 반복 짝 {len(W)}개", "",
             "| 요소 | 기기 간 차이 (정상 vs 고장, 중앙값) | 자연 변동 (같은 기기·같은 사이클, 중앙값) |",
             "| --- | --- | --- |",
             f"| 크기 (dB) | {B.loud.median():.2f} | {W.loud.median():.2f} |",
             f"| 밝기 (스펙트럼 무게중심, %) | {B.bright.median():.1f} | {W.bright.median():.1f} |",
             f"| 음높이 (%) | {B.pitch.median():.2f} (고장기가 낮은 짝 {(B.signed_pitch < 0).mean() * 100:.0f}%) | {W.pitch.median():.2f} |"]
    print("\n".join(lines))
    (OUT / "listening_check_report.txt").write_text("\n".join(lines), encoding="utf-8")

    # 블라인드 청취 키트: 같은 조건·같은 단계에서 정상/고장 1개씩, A/B 순서 무작위
    rng = np.random.default_rng(7)
    kit = DATA / "listening_test"
    if kit.exists():
        shutil.rmtree(kit)
    kit.mkdir()
    keys = []
    for i, ((cond, step), g) in enumerate(sp.groupby(["condition", "step"])):
        n, f = g[g.label == "정상음"], g[g.label == "고장음"]
        if not len(n) or not len(f):
            continue
        pair = [n.iloc[0], f.iloc[0]]
        if rng.random() < 0.5:
            pair = pair[::-1]
        k = len(keys) + 1
        for tag, r in zip("AB", pair):
            # 크기를 같은 A가중 레벨(-30 dB)로 맞춰, 음높이·음색만 비교하게 한다
            x, _ = sf.read(S / r.file, dtype="float32")
            x = x * 10 ** ((-30 - a_weight_db(x)) / 20)
            sf.write(kit / f"pair{k:02d}_{tag}.wav", np.clip(x, -1, 1), SR, subtype="PCM_16")
        keys.append(dict(pair=f"pair{k:02d}", 조건=cond, 단계_rpm=step,
                         고장기=("A" if pair[0].label == "고장음" else "B"), 정답_더_낮은_쪽=("A" if pair[0].label == "고장음" else "B")))
    pd.DataFrame(keys).to_csv(kit / "answer_key.csv", index=False, encoding="utf-8-sig")
    (kit / "README.md").write_text(
        f"# 블라인드 청취 시험 ({len(keys)}쌍)\n\n"
        "각 짝(pairXX_A, pairXX_B)은 같은 코스·같은 탈수 단계에서 정상기 1개, 고장기 1개다. 순서는 무작위다.\n\n"
        "1. `answer_key.csv`는 열지 않는다.\n2. 짝마다 A와 B를 번갈아 듣고 '어느 쪽이 고장기(더 낮게·이상하게 들림)인지' 적는다.\n"
        "3. 다 적은 뒤 정답지와 비교한다. 맞힌 비율이 50% 근처면 귀로 구분되지 않는다는 근거다.\n\n"
        "헤드폰 권장. 회전음은 저음이라 노트북 스피커로는 잘 안 들릴 수 있다.\n\n"
        "모든 파일은 크기를 같은 레벨로 맞췄다. 두 기기 녹음은 원래 크기·음색이 다른데(녹음 조건 차이, 급수 구간에도 있음), "
        "그 차이로 맞히면 고장을 들은 것이 아니기 때문이다. 음색(밝기) 차이는 남아 있으니, 짝마다 "
        "'음높이가 낮아서' 골랐는지 '음색이 달라서' 골랐는지도 함께 적는다.\n", encoding="utf-8")
    print(f"\n청취 키트: {kit} ({len(keys)}쌍)")
