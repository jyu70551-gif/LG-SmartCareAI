"""큰 기간 평가: 세탁 기간(첫 탈수 전) / 헹굼 기간(첫 탈수 ~ 마지막 탈수 시작 전) / 최종 탈수(마지막 탈수 구간 시작 이후).
가열은 세탁 기간에 포함. 정답·예측 모두 같은 규칙으로 7단계 열에서 기간을 만든다. 탈수 구간은 30초 이상만 인정(짧은 오검출 무시)."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_larco as L
HERE = os.path.dirname(os.path.abspath(__file__))
SUB = sys.argv[1] if len(sys.argv) > 1 else "pred8"
MODELS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["T0", "T1", "T2"]
def period(y):
    n = len(y); spins = [(s, e) for t, s, e in L.runs(y) if t == 5 and e - s >= 30]
    p = np.zeros(n, int)
    if not spins: return p
    p[spins[0][0]:] = 1
    p[spins[-1][0]:] = 2
    return p
NAMES = ["세탁 기간", "헹굼 기간", "최종 탈수"]
out = {}
for m in MODELS:
    cm = np.zeros((3, 3)); accs = []; berr = []
    for f in sorted(glob.glob(os.path.join(HERE, SUB, "*.npz"))):
        z = np.load(f); g = period(z["gt"].astype(int)); p = period(z[m].astype(int))
        np.add.at(cm, (g, p), 1); accs.append((g == p).mean())
        for k in (1, 2):
            gi, pi = np.argmax(g >= k) if (g >= k).any() else None, np.argmax(p >= k) if (p >= k).any() else None
            if gi is not None and pi is not None: berr.append((k, abs(int(gi) - int(pi))))
    be = {NAMES[k] + " 시작 오차(초) 중앙값/p90": [float(np.median([d for kk, d in berr if kk == k])), float(np.percentile([d for kk, d in berr if kk == k], 90))] for k in (1, 2)}
    out[m] = dict(정확도=round(float(np.mean(accs)), 3), 재현율={NAMES[i]: round(cm[i, i] / cm[i].sum(), 3) for i in range(3)}, **be)
json.dump(out, open(os.path.join(HERE, f"period_eval_{SUB}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
