"""STEP 14. 세탁 구간 정확도 개선 — 앞뒤 맥락을 보는 시간축 CNN.

문제: 3초 창 CNN은 세탁(드럼 10~15초 회전/휴지 리듬)을 배수로 자주 착각 (미학습 기기 세탁 재현율 0.50).
방법:
  입력  1초 MFCC = 캐시된 24대역 로그 에너지(step01, 소리)를 사이클별 CMVN 후 DCT → 24계수
  모델  1D 팽창 합성곱(dilation 1~32, 수용 범위 약 4분) → 초마다 급수/세탁/배수 예측
  라벨  센서 구간(step03, 학습용 정답), 정지는 손실에서 제외
평가 (센서는 정답으로만):
  [A] KUBO·KUNFT로 학습 → BWM5381IX 평가 (소리 전용 흐름과 같은 조건), 기존 3초 창 CNN과 비교
  [B] 기종 4개 하나씩 빼기 교차검증
출력: outputs/stage_context_cnn.pt, outputs/step14_report.txt
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.fft import dct
from scipy.stats import mode
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from common import OUT
from step05_mfcc_windows import STAGES3

torch.set_num_threads(12)
SENSOR3 = np.array([-1, 0, 1, 2, 2])   # 정지,급수,세탁,배수,탈수 → -1,0,1,2,2
CROP, EPOCHS, BS = 900, 25, 16


def load_cycles():
    al = pd.read_csv(OUT / "alignment.csv").set_index("cycle")
    data = {}
    for cid in al.index[al.ok]:
        A = np.load(OUT / "band_energy" / f"{cid}.npy").astype(np.float32)
        A = A - np.median(A, 0)                       # 사이클별 CMVN (녹음 레벨·채널 차이 제거)
        X = dct(A, type=2, norm="ortho", axis=1)      # 1초 MFCC (24계수)
        code = np.load(OUT / "frame_labels" / f"{cid}.npz")["code"]
        n = min(len(X), len(code))
        data[cid] = (X[:n], SENSOR3[code[:n]])
    return data


class TemporalCNN(nn.Module):
    def __init__(self, n_in=24, ch=64, n_out=3, dil=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.inp = nn.Conv1d(n_in, ch, 1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(ch, ch, 3, padding=d, dilation=d), nn.BatchNorm1d(ch),
                                                   nn.ReLU(), nn.Dropout(0.2)) for d in dil])
        self.out = nn.Conv1d(ch, n_out, 1)

    def forward(self, x):            # x [B, 24, T]
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)           # [B, 3, T]


def fit(data, cycles, seed=0, log=print):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Xs = [data[c][0] for c in cycles]; ys = [data[c][1] for c in cycles]
    mu = np.concatenate(Xs).mean(0); sd = np.concatenate(Xs).std(0) + 1e-6
    yall = np.concatenate(ys); cnt = np.bincount(yall[yall >= 0], minlength=3)
    w = torch.tensor(cnt.sum() / (3 * cnt.clip(1)), dtype=torch.float32)
    model = TemporalCNN(); opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-3)
    steps = EPOCHS * max(1, len(cycles) // BS) * 4
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    lossf = nn.CrossEntropyLoss(weight=w, ignore_index=-1)
    model.train()
    for st in range(steps):
        xb, yb = [], []
        for i in rng.integers(0, len(Xs), BS):
            s = rng.integers(0, max(1, len(Xs[i]) - CROP))
            x = (Xs[i][s:s + CROP] - mu) / sd; y = ys[i][s:s + CROP]
            if len(x) < CROP:
                x = np.pad(x, ((0, CROP - len(x)), (0, 0))); y = np.pad(y, (0, CROP - len(y)), constant_values=-1)
            xb.append(x.T); yb.append(y)
        loss = lossf(model(torch.tensor(np.stack(xb))), torch.tensor(np.stack(yb)).long())
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (st + 1) % (steps // 5) == 0:
            log(f"    step {st + 1}/{steps} loss {loss.item():.4f}")
    model.eval()
    return model, mu, sd


@torch.no_grad()
def predict(model, mu, sd, X):
    return model(torch.tensor(((X - mu) / sd).T[None].astype(np.float32)))[0].argmax(0).numpy()


def to3s(pred_sec, y_sec):
    """3초 창 단위 다수결 (기존 평가와 같은 단위). 정답이 정지인 창은 제외."""
    n = len(y_sec) // 3
    p = np.array([np.bincount(pred_sec[i * 3:i * 3 + 3], minlength=3).argmax() for i in range(n)])
    yy = y_sec[: n * 3].reshape(n, 3)
    t = np.array([np.bincount(r[r >= 0], minlength=3).argmax() if (r >= 0).sum() >= 2 else -1 for r in yy])
    k = t >= 0
    return t[k], p[k]


def evaluate(model, mu, sd, data, cycles):
    T, P = [], []
    for c in cycles:
        X, y = data[c]
        t, p = to3s(predict(model, mu, sd, X), y)
        T.append(t); P.append(p)
    T, P = np.concatenate(T), np.concatenate(P)
    cm = confusion_matrix(T, P, labels=[0, 1, 2])
    return balanced_accuracy_score(T, P), cm / cm.sum(1, keepdims=True)


def baseline_bwm(cycles):
    """기존 3초 창 CNN(KUBO·KUNFT 학습, step12 결과)의 같은 단위 성능."""
    from step12_sound_only_pipeline import SMOOTH, DST
    T, P = [], []
    for c in cycles:
        pr = np.load(DST / f"{c}_stage.npy").astype(np.float32).argmax(1)
        pad = np.pad(pr, SMOOTH // 2, mode="edge")
        sm = np.array([mode(pad[i:i + SMOOTH], keepdims=False).mode for i in range(len(pr))])
        code = np.load(OUT / "frame_labels" / f"{c}.npz")["code"]
        y = SENSOR3[code]
        n = min(len(sm), len(y) // 3)
        t, _ = to3s(np.repeat(sm[:n], 3), y[: n * 3])
        yy = y[: n * 3].reshape(n, 3)
        k = np.array([(r >= 0).sum() >= 2 for r in yy])
        T.append(t); P.append(sm[:n][k])
    T, P = np.concatenate(T), np.concatenate(P)
    cm = confusion_matrix(T, P, labels=[0, 1, 2])
    return balanced_accuracy_score(T, P), cm / cm.sum(1, keepdims=True)


if __name__ == "__main__":
    lines = []
    log = lambda s: (print(s, flush=True), lines.append(s))
    data = load_cycles()
    mach = {c: c.split("_")[1] for c in data}
    bwm = [c for c in data if "BWM5381" in c]
    other = [c for c in data if "BWM5381" not in c]
    fmt = lambda cm: pd.DataFrame(cm, index=STAGES3, columns=STAGES3).round(3).to_string()

    log("[A] KUBO·KUNFT 학습 → BWM5381IX 평가 (3초 창)")
    b_acc, b_cm = baseline_bwm(bwm)
    log(f" 기존 3초 창 CNN (+33초 다듬기): balanced acc {b_acc:.3f}, 세탁 재현율 {b_cm[1, 1]:.3f}\n{fmt(b_cm)}")
    model, mu, sd = fit(data, other, log=log)
    a_acc, a_cm = evaluate(model, mu, sd, data, bwm)
    log(f" 시간축 CNN (맥락 약 4분): balanced acc {a_acc:.3f}, 세탁 재현율 {a_cm[1, 1]:.3f}\n{fmt(a_cm)}")
    torch.save({"state": model.state_dict(), "mu": mu, "sd": sd}, OUT / "stage_context_cnn_noBWM.pt")

    log("\n[B] 기종 하나씩 빼기 교차검증 (시간축 CNN)")
    for m in sorted(set(mach.values())):
        tr = [c for c in data if mach[c] != m]; te = [c for c in data if mach[c] == m]
        mdl, mu_, sd_ = fit(data, tr, log=lambda s: None)
        acc, cm = evaluate(mdl, mu_, sd_, data, te)
        log(f"  {m:12s} balanced acc {acc:.3f}  급수 {cm[0, 0]:.2f} 세탁 {cm[1, 1]:.2f} 배수 {cm[2, 2]:.2f}")
    (OUT / "step14_report.txt").write_text("\n".join(lines), encoding="utf-8")
