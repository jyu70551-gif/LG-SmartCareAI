"""STEP 4. 구간 라벨 검증 (소리와 맞는가?).

(1) 1초 대역에너지 → 구간(급수/세탁/배수/탈수) 분류, 기종 단위 교차검증(leave-one-machine-out).
(2) 정렬 lag를 일부러 ±k초 틀었을 때 정확도 변화 — 정렬이 맞다면 0에서 최고.
(3) 예시 사이클 그림: outputs/figures/segments_<cycle>.png
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from common import OUT, cycle_files
from step02_align_audio_sensor import load_sensor
from step03_stage_segments import sensor_frame_labels, to_audio, STAGES, TRIM

plt.rcParams["font.family"] = "Malgun Gothic"
rng = np.random.default_rng(0)
al = pd.read_csv(OUT / "alignment.csv").set_index("cycle")
seg = pd.read_csv(OUT / "segments.csv")
cf = cycle_files()


def feats(A):
    A = A.astype(np.float32)
    return A - np.median(A, 0)  # 사이클별 녹음 레벨 차이 제거


def sample(cid, shift=0, per_stage=60):
    """구간 내부 프레임을 단계별 최대 per_stage개 샘플. shift: lag 오프셋 실험용."""
    A = feats(np.load(OUT / "band_energy" / f"{cid}.npy"))
    if shift:
        code_s, _ = sensor_frame_labels(load_sensor(cf[cid][1]))
        code = to_audio(code_s, int(al.loc[cid].lag) + shift, len(A))
        # 경계 TRIM 적용
        trimmed = code.copy()
        ch = np.flatnonzero(np.diff(code) != 0) + 1
        for c in ch:
            trimmed[max(0, c - TRIM): c + TRIM] = 0
        code = trimmed
    else:
        code = np.zeros(len(A), int)
        for r in seg[seg.cycle == cid].itertuples():
            code[r.start:r.end] = STAGES.index(r.stage)
    X, y = [], []
    for c in range(1, 5):
        idx = np.flatnonzero(code == c)
        if len(idx):
            idx = rng.choice(idx, min(per_stage, len(idx)), replace=False)
            X.append(A[idx]); y += [c] * len(idx)
    return (np.concatenate(X), np.array(y)) if X else (np.zeros((0, A.shape[1])), np.array([]))


def lomo(shift=0, cycles=None):
    cycles = cycles if cycles is not None else seg.cycle.unique()
    data = {c: sample(c, shift) for c in cycles}
    mach = {c: seg[seg.cycle == c].machine.iloc[0] for c in cycles}
    res, cms = {}, 0
    for m in sorted(set(mach.values())):
        tr = [c for c in cycles if mach[c] != m]; te = [c for c in cycles if mach[c] == m]
        Xtr = np.concatenate([data[c][0] for c in tr]); ytr = np.concatenate([data[c][1] for c in tr])
        Xte = np.concatenate([data[c][0] for c in te]); yte = np.concatenate([data[c][1] for c in te])
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
        p = clf.predict(Xte)
        res[m] = balanced_accuracy_score(yte, p)
        cms = cms + confusion_matrix(yte, p, labels=[1, 2, 3, 4])
    return res, cms


if __name__ == "__main__":
    res, cm = lomo()
    print("[1] 기종 단위 교차검증 balanced accuracy (구간 4종, 우연 수준 0.25)")
    for m, v in res.items():
        print(f"   {m:24s} {v:.3f}")
    cmn = cm / cm.sum(1, keepdims=True)
    print("   혼동행렬(행=정답, 열=예측, 비율):")
    print(pd.DataFrame(cmn, index=STAGES[1:], columns=STAGES[1:]).round(2).to_string())

    print("\n[2] lag를 일부러 틀렸을 때 (사이클 80개 표본)")
    sub = rng.choice(seg.cycle.unique(), 80, replace=False)
    for sh in [-20, -10, -5, -2, 0, 2, 5, 10, 20]:
        r, _ = lomo(sh if sh else 0, sub) if sh else lomo(0, sub)
        print(f"   shift {sh:+3d}s  mean bal.acc {np.mean(list(r.values())):.3f}")

    # [3] 예시 그림 (정상기/고장기 각 1개)
    (OUT / "figures").mkdir(exist_ok=True)
    colors = {"급수": "tab:blue", "세탁": "tab:green", "배수": "tab:orange", "탈수": "tab:red"}
    for cid in ["wm_becken_BWM5381IX_cold_cotton_40_6", "wm_becken-flt_BWM5381IX_cold_cotton_40_6"]:
        if cid not in set(seg.cycle):
            continue
        A = np.load(OUT / "band_energy" / f"{cid}.npy").astype(np.float32)
        fig, ax = plt.subplots(2, 1, figsize=(16, 6), sharex=True, gridspec_kw=dict(height_ratios=[4, 1]))
        ax[0].imshow(A.T, aspect="auto", origin="lower", cmap="magma",
                     vmin=np.percentile(A, 5), vmax=np.percentile(A, 99.5))
        ax[0].set_ylabel("대역 (저→고)")
        ax[0].set_title(f"{cid}  (lag {int(al.loc[cid].lag)}s)")
        for r in seg[seg.cycle == cid].itertuples():
            ax[1].axvspan(r.start, r.end, color=colors[r.stage], lw=0)
        ax[1].set_yticks([]); ax[1].set_xlabel("오디오 시간 (초)")
        ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()],
                     labels=list(colors), ncol=4, loc="upper left", fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / "figures" / f"segments_{cid}.png", dpi=110); plt.close(fig)
    print("\n그림 저장: outputs/figures/")
