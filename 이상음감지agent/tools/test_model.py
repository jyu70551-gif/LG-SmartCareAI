"""녹음 파일 하나 판정해 보기.
실행: python tools/test_model.py <파일.wav|mp3|flac> [--machine becken_BWM5381IX] [--seg 30]

seg초 구간마다 ① 단계, ②-c(정상 범위 / 평소와 다른 소리), 배수 구간이면 ②-b(탈수 rpm)를 출력한다.
기준 = 선택한 LARCO 기기의 처음 10회 세탁. 휴대폰·다른 세탁기 녹음은 기준과 마이크·기기가 달라
대부분 '평소와 다른 소리'로 나온다(고장이라는 뜻이 아님).
"""
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, librosa
from soundcare.config import SR, STAGES, RPM_SLOW
from soundcare.features import window_feats
from soundcare.stage import StageClassifier
from soundcare.events import sustained_events
from soundcare.rpm import plateaus
from soundcare.reference import machine_reference

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file"); ap.add_argument("--machine", default="becken_BWM5381IX"); ap.add_argument("--seg", type=int, default=30)
    a = ap.parse_args()
    y, _ = librosa.load(a.file, sr=SR)
    nr, rpm_c, _ = machine_reference(a.machine); clf = StageClassifier()
    print(f"파일 {a.file}  길이 {len(y) / SR:.0f}초  기준 기기 {a.machine} (처음 10회 세탁)\n")
    n_ev = 0
    for s0 in range(0, max(1, len(y) - 3 * SR), a.seg * SR):
        seg = y[s0:s0 + a.seg * SR]
        F, S = window_feats(seg, s0 // SR); st = clf.predict(seg)[:len(F)]; F, S = F[:len(st)], S[:len(st)]
        if not len(F):
            continue
        sc = nr.score(F, st); ev = sustained_events(sc, S, st); n_ev += bool(ev)
        stage = STAGES[np.bincount(st, minlength=3).argmax()]
        msg = "평소와 다른 소리(판단 보류)" if ev else "정상 범위"
        if stage == "배수" and len(seg) >= 20 * SR and len(rpm_c):
            ps = plateaus(seg, s0 // SR)
            if ps:
                r = np.median([p["rpm"] for p in ps]); k = np.abs(r / rpm_c - 1).argmin(); ratio = r / rpm_c[k]
                msg += f" | 탈수 {r:.0f} rpm, 기준 대비 {ratio:.4f}" + (" → 탈수 느림" if abs(ratio - 1) < 0.03 and ratio < RPM_SLOW else "")
        print(f"{s0 // SR:5d}~{min(len(y), s0 + a.seg * SR) // SR:5d}초  단계 {stage}  범위 밖 {np.mean(sc > 1) * 100:3.0f}%  → {msg}")
    print(f"\n지속 이상음 구간 {n_ev}개. '평소와 다른 소리'는 고장 확정이 아니며, 여러 세탁에서 반복될 때만 '고장 의심'으로 넘어간다.")
