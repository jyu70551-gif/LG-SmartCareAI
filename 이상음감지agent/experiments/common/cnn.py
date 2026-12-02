"""MFCC 입력용 작은 2D CNN + 학습/예측 유틸."""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, torch, torch.nn as nn

torch.set_num_threads(12)


class MfccCNN(nn.Module):
    def __init__(self, n_out, n_mfcc=40):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.f = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, n_out))

    def forward(self, x):
        return self.head(self.f(x))


class Norm:
    """MFCC 계수별 표준화 (학습셋 통계)."""
    def fit(self, X):
        # float16 그대로 합산하면 오버플로 → float64로 누적
        self.mu = X.mean((0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
        self.sd = (X.std((0, 2), keepdims=True, dtype=np.float64) + 1e-6).astype(np.float32)
        assert np.isfinite(self.mu).all() and np.isfinite(self.sd).all()
        return self

    def __call__(self, X):
        return ((X.astype(np.float32) - self.mu) / self.sd)[:, None]


def train(X, y, n_out, epochs=12, bs=128, lr=2e-3, seed=0, log=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    norm = Norm().fit(X)
    model = MfccCNN(n_out)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((len(X) + bs - 1) // bs))
    w = torch.tensor(len(y) / (n_out * np.bincount(y, minlength=n_out).clip(1)), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w)
    for ep in range(epochs):
        model.train(); idx = rng.permutation(len(X)); tot = 0
        for i in range(0, len(X), bs):
            b = idx[i:i + bs]
            xb = torch.from_numpy(norm(X[b]))
            # 간단한 증강: 시간축 순환 이동
            xb = torch.roll(xb, int(rng.integers(0, xb.shape[-1])), dims=-1)
            loss = lossf(model(xb), torch.from_numpy(y[b]).long())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(b)
        if log:
            log(f"    epoch {ep + 1}/{epochs} loss {tot / len(X):.4f}")
    model.eval()
    return model, norm


@torch.no_grad()
def predict_proba(model, norm, X, bs=512):
    out = [torch.softmax(model(torch.from_numpy(norm(X[i:i + bs]))), 1).numpy() for i in range(0, len(X), bs)]
    return np.concatenate(out)
