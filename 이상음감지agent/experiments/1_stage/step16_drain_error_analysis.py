"""STEP 16. 고장기 배수 재현율이 낮은 이유 분석.

시간축 CNN(step14, BWM5381IX 미학습)의 초별 예측(step15 저장)을 센서 정답과 비교.
  [1] 기기별 재현율: 센서 '배수(펌프)' 초 / '탈수(회전)' 초를 각각 얼마나 '배수'로 맞히는지
  [2] 탈수 라벨 구간 안의 위치별(앞 25%·…·뒤 25%) 오분류율
  [3] 탈수 라벨 구간 길이별 오분류율 (긴 구간 = 재시도가 있었던 탈수)
  [4] 틀린 초가 어디로 갔는지(세탁/급수)와 그때의 오디오 저음 수준
출력: outputs/step16_report.txt
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd
from common import OUT, BAND_EDGES
from step03_stage_segments import runs, fill_gaps

BC = np.sqrt(BAND_EDGES[:-1] * BAND_EDGES[1:] + 1)

if __name__ == "__main__":
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    al = pd.read_csv(OUT / "alignment.csv").set_index("cycle")
    rows, phase_rows = [], []
    for cid in al.index[al.ok]:
        if "BWM5381" not in cid:
            continue
        f = OUT / "sound_only_ctx" / f"{cid}_sec.npy"
        if not f.exists():
            continue
        pred = np.load(f).astype(int)
        code = np.load(OUT / "frame_labels" / f"{cid}.npz")["code"]
        A = np.load(OUT / "band_energy" / f"{cid}.npy").astype(np.float32)
        lf = A[:, BC < 300].mean(1); lf = lf - np.median(lf)
        n = min(len(pred), len(code)); pred, code, lf = pred[:n], code[:n], lf[:n]
        unit = "고장기" if "flt" in cid else "정상기"
        for c, name in [(3, "배수(펌프)"), (4, "탈수(회전)")]:
            k = code == c
            if k.sum():
                rows.append(dict(cycle=cid, unit=unit, part=name, n=int(k.sum()), ok=int((pred[k] == 2).sum()),
                                 to_wash=int((pred[k] == 1).sum()), to_fill=int((pred[k] == 0).sum()),
                                 lf_ok=float(lf[k & (pred == 2)].mean()) if (k & (pred == 2)).any() else np.nan,
                                 lf_bad=float(lf[k & (pred != 2)].mean()) if (k & (pred != 2)).any() else np.nan))
        # 탈수 라벨 구간별
        for s, e, v in runs(fill_gaps(code == 4, 30).astype(int)):
            if v != 1 or e - s < 60:
                continue
            seg = pred[s:e] == 2
            q = np.array_split(seg, 4)
            phase_rows.append(dict(cycle=cid, unit=unit, dur=e - s, miss=1 - seg.mean(),
                                   **{f"q{i + 1}": 1 - x.mean() for i, x in enumerate(q)}))
    df = pd.DataFrame(rows); ph = pd.DataFrame(phase_rows)

    log("[1] 기기별 재현율 (센서 정답 초 중 '배수'로 맞힌 비율)")
    g = df.groupby(["unit", "part"])[["n", "ok", "to_wash", "to_fill"]].sum()
    for (u, p), r in g.iterrows():
        log(f"  {u} {p}: 재현율 {r.ok / r.n:.3f}  (틀린 것 중 세탁 {r.to_wash / max(1, r.n - r.ok):.2f}, 급수 {r.to_fill / max(1, r.n - r.ok):.2f}, n={int(r.n)})")
    log("\n[2] 탈수 라벨 구간 안 위치별 오분류율 (앞 25% → 뒤 25%)")
    for u, gg in ph.groupby("unit"):
        log(f"  {u}: " + "  ".join(f"{q} {gg[q].mean():.3f}" for q in ["q1", "q2", "q3", "q4"]) + f"   (구간 {len(gg)})")
    log("\n[3] 탈수 라벨 구간 길이별 오분류율")
    ph["len"] = pd.cut(ph.dur, [0, 300, 450, 600, 5000], labels=["~5분", "5~7.5분", "7.5~10분", "10분~"])
    t = ph.groupby(["unit", "len"], observed=False).agg(n=("miss", "size"), miss=("miss", "mean")).round(3)
    log(t.to_string())
    log("\n[4] 맞힌 초 vs 틀린 초의 오디오 저음 수준 (사이클 중앙값 대비 dB)")
    for (u, p), gg in df.groupby(["unit", "part"]):
        log(f"  {u} {p}: 맞힘 {gg.lf_ok.mean():+.1f} dB / 틀림 {gg.lf_bad.mean():+.1f} dB")
    (OUT / "step16_report.txt").write_text("\n".join(lines), encoding="utf-8")
