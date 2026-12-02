"""① 단계 구분: 3초 MFCC CNN (급수 / 세탁 / 배수). 학습은 experiments/step06."""
import numpy as np, torch, torch.nn as nn
from .config import STAGE_MODEL
from .features import cnn_inputs


class MfccCNN(nn.Module):
    def __init__(self, n_out=3):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, n_out))

    def forward(self, x):
        return self.head(self.f(x))


class StageClassifier:
    def __init__(self, path=STAGE_MODEL):
        ck = torch.load(path, weights_only=False)
        self.net = MfccCNN(3); self.net.load_state_dict(ck["state"]); self.net.eval()
        self.mu, self.sd = ck["mu"], ck["sd"]

    @torch.no_grad()
    def predict(self, y):
        """오디오 → 3초 창마다 단계 번호(0 급수, 1 세탁, 2 배수)."""
        X = cnn_inputs(y)
        if not len(X):
            return np.zeros(0, int)
        X = ((X - self.mu) / self.sd)[:, None].astype(np.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 256):                     # 세탁 전체도 메모리 걱정 없이 (256창씩)
                out.append(self.net(torch.from_numpy(X[i:i + 256])).argmax(1).numpy())
        return np.concatenate(out)
