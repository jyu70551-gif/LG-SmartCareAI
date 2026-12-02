"""LG 공식 음성 17종으로 ① 단계(급수/세탁/배수·탈수)를 소리만으로 나눌 수 있나 — 클립 하나씩 빼기 시험.

라벨 = 파일 이름의 단계 (01 도어 잠금은 세탁 시작 = 급수로 둠, 02 모터 기어·04 세탁통 흔들림 = 세탁).
특징 = 3초 창(1초 간격) MFCC 특징 80개(features.feats, ②-c와 같은 것). 분류기 = 표준화 + 로지스틱 회귀.
평가: 클립 하나를 통째로 빼고 나머지로 학습 → 뺀 클립의 창 단계 정확도, 클립 다수결 정답 여부.
비교: LARCO로 학습한 지금 단계 CNN(stage.py)을 그대로 쓴 결과.
실행: python tools/lg_stage_check.py   출력: outputs/results/lg_stage_check.txt
"""
import sys, glob, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, librosa
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score
from soundcare.config import RESULTS, DATA, SR, STAGES, WIN_S, HOP
from soundcare.features import mfcc, feats
from soundcare.stage import StageClassifier

FPW = WIN_S * SR // HOP + 1


def label(n):
    if "급수" in n or n.startswith("01_"):
        return 0
    if "탈수" in n:
        return 2
    return 1


def windows(y):
    M = mfcc(y); step = SR // HOP
    return np.array([feats(M[:, a:a + FPW]) for a in range(0, M.shape[1] - FPW + 1, step)])


if __name__ == "__main__":
    lines = []
    log = lambda s="": (print(s, flush=True), lines.append(s))
    files = sorted(glob.glob(str(DATA / "lg_audio" / "*.mp3")))
    names = [os.path.basename(f)[:-4] for f in files]
    Y = [librosa.load(f, sr=SR)[0] for f in files]
    X = [windows(y) for y in Y]; lab = [label(n) for n in names]
    clf0 = StageClassifier()
    log("LG 공식 음성으로 단계 구분 — 클립 하나씩 빼기 (3초 창, 1초 간격)")
    log(f"클립 수: 급수 {lab.count(0)}, 세탁 {lab.count(1)}, 배수·탈수 {lab.count(2)} / 창 수 {sum(map(len, X))}\n")
    yt, yp, y0, ok, ok0 = [], [], [], 0, 0
    for i, n in enumerate(names):
        tr = [j for j in range(len(names)) if j != i]
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced"))
        m.fit(np.concatenate([X[j] for j in tr]), np.concatenate([[lab[j]] * len(X[j]) for j in tr]))
        p = m.predict(X[i]); p0 = clf0.predict(Y[i])
        yt += [lab[i]] * len(p); yp += list(p); y0 += list(np.resize(p0, len(p))) if len(p0) else [2] * len(p)
        maj = np.bincount(p, minlength=3).argmax(); ok += maj == lab[i]
        maj0 = np.bincount(p0, minlength=3).argmax() if len(p0) else -1; ok0 += maj0 == lab[i]
        log(f"  {n[:30]:30s} 정답 {STAGES[lab[i]]:3s} | LG 학습: {STAGES[maj]} (창 {np.mean(p == lab[i]) * 100:3.0f}%) | LARCO CNN: {STAGES[maj0] if maj0 >= 0 else '-'}")
    log(f"\n클립 다수결 정답: LG 학습 {ok}/{len(names)}, LARCO CNN {ok0}/{len(names)}")
    log(f"창 balanced accuracy: LG 학습 {balanced_accuracy_score(yt, yp):.2f}, LARCO CNN {balanced_accuracy_score(yt, y0):.2f}")
    (RESULTS / "lg_stage_check.txt").write_text("\n".join(lines), encoding="utf-8")
