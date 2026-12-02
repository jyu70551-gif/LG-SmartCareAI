"""블라인드 퀴즈(data/blind_quiz) 채점: 모델 판정 + 내 답을 정답과 비교.
실행: python tools/blind_score.py
모델 = becken 정상기의 처음 10회 세탁 기준, 사건 = 범위 밖 15초 이상 지속(최종 설정). 단계는 CNN 추정.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd, soundfile as sf
from soundcare.config import DATA, STAGES
from soundcare.features import window_feats
from soundcare.stage import StageClassifier
from soundcare.events import sustained_events
from soundcare.reference import machine_reference

Q = DATA / "blind_quiz"

if __name__ == "__main__":
    key = pd.read_csv(Q / "_정답_채점전에_열지_마세요.csv", encoding="utf-8-sig")
    ans = pd.read_csv(Q / "답안지.csv", encoding="utf-8-sig", dtype=str).fillna("")
    nr, _, _ = machine_reference("becken_BWM5381IX"); clf = StageClassifier(); rows = []
    for r in key.itertuples():
        y, _ = sf.read(Q / f"{r.번호}.wav", dtype="float32")
        F, S = window_feats(y); st = clf.predict(y)[:len(F)]; F, S = F[:len(st)], S[:len(st)]
        sc = nr.score(F, st); ev = bool(sustained_events(sc, S, st))
        rows.append(dict(번호=r.번호, 정답=r.정답, 시나리오=r.시나리오, SNR=r.SNR_dB, 실제단계=r.실제단계,
                         모델단계=STAGES[np.bincount(st, minlength=3).argmax()], 모델판정="평소와 다른 소리" if ev else "정상 범위",
                         범위밖=f"{np.mean(sc > 1) * 100:.0f}%", 모델맞음=ev == (r.정답 != "정상")))
    R = pd.DataFrame(rows).merge(ans[["번호", "내답_정상또는고장"]], on="번호")
    R["내답맞음"] = np.where(R.내답_정상또는고장.str.strip() == "", None, R.내답_정상또는고장.str.contains("고장") == (R.정답 != "정상"))
    pd.set_option("display.width", 250)
    print(R.drop(columns=["내답맞음"]).to_string(index=False))
    f, n = R[R.정답 != "정상"], R[R.정답 == "정상"]
    print(f"\n모델: 정확도 {R.모델맞음.mean() * 100:.0f}% | 더미 고장 탐지 {f.모델맞음.sum()}/{len(f)} | 정상→정상 {n.모델맞음.sum()}/{len(n)} | ① 단계 일치 {(R.모델단계 == R.실제단계.replace('탈수', '배수')).mean() * 100:.0f}%")
    if R.내답맞음.notna().any():
        print(f"사람: 정확도 {R[R.내답맞음.notna()].내답맞음.mean() * 100:.0f}%")
