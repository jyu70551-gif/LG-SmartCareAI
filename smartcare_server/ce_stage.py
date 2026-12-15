"""CE 실시간 세탁 단계 추정 (이건웅, docs/geonwoong-lee/07_stage_segmentation.md SEG-20).

- 1초 특징(64멜 평균·표준편차 + 로그 에너지, 11,025Hz) → 누적 정규화 → 과거만 보는 TCN 2개 평균
  → 세탁 순서 문법(급수→교반→탈수 반복) 전진 디코딩.
- 세탁 한 번 = CEStageSession 하나. 10초씩 push하면 창마다 단계를 돌려준다.
  창 결과는 그 뒤 10초까지 듣고 확정한다(final=True). 마지막 창은 임시(final=False).
- 한 파일(50초)만 받는 경우 mid_cycle=True: 세탁 어디쯤인지 모르므로 문법 시작을 모든 상태로 연다.
  이때는 세탁 앞부분 맥락이 없어 정확도가 전체 세탁 입력보다 낮다(문서 SEG-24).
"""
import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchaudio

SR_IN, SR_FEAT = 16000, 11025
DIL = [1, 2, 4, 8, 16, 32, 64, 128, 256]
RECEPTIVE_S = 4 + 2 * sum(DIL)  # 과거 1,026초
PRIOR_N = 60.0
LAG_S = 10
PH7 = ["inlet", "heat", "wash", "rinse", "drain", "spin", "pause"]
# 화면 호환 4종(inlet/wash/soak/spin). 가열·헹굼 회전·배수는 wash, 긴 정지는 soak.
COMPAT4 = {"inlet": "inlet", "heat": "wash", "wash": "wash", "rinse": "wash", "drain": "wash", "spin": "spin", "pause": "soak"}
ACT6 = ["inlet", "heat", "rotate", "drain", "spin", "pause"]
DEFAULT_DIR = Path(__file__).resolve().parent / "assets" / "ce_stage_v1"


class _Block(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.d = d
        self.c1 = nn.Conv1d(c, c, 3, dilation=d)
        self.c2 = nn.Conv1d(c, c, 1)
        self.bn = nn.BatchNorm1d(c)
        self.dp = nn.Dropout(0.2)

    def forward(self, x):
        h = self.c1(nn.functional.pad(x, (2 * self.d, 0)))
        return x + self.dp(self.c2(torch.relu(self.bn(h))))


class _Net(nn.Module):
    def __init__(self, i=129, c=64):
        super().__init__()
        self.inp = nn.Conv1d(i, c, 5)
        self.blocks = nn.Sequential(*[_Block(c, d) for d in DIL])
        self.out = nn.Conv1d(c, 6, 1)

    def forward(self, x):
        h = self.inp(nn.functional.pad(x.transpose(1, 2), (4, 0)))
        return self.out(self.blocks(torch.relu(h))).transpose(1, 2)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CEStage:
    """가중치를 한 번 불러 두고 세탁마다 session()을 만든다."""

    def __init__(self, folder=DEFAULT_DIR):
        folder = Path(folder)
        self.config = json.loads((folder / "config.json").read_text(encoding="utf8"))
        self.path = folder / "model.pt"
        self.sha256 = _sha(self.path)
        if self.sha256 != self.config["weights_sha256"]:
            raise ValueError("CE stage weights integrity check failed")
        b = torch.load(self.path, weights_only=True)
        self.nets = []
        for name in ("CT1", "CU1"):
            net = _Net()
            net.load_state_dict(b[name])
            net.eval()
            self.nets.append(net)
        self.mu = b["mu"].numpy().astype(np.float64)
        self.sd = b["sd"].numpy().astype(np.float64)
        self.typ, self.pha = b["typ"].numpy(), b["pha"].numpy()
        self.pi, self.pl, self.start = b["pi"].numpy(), b["pl"].numpy(), b["start"].numpy()
        self.mel = torchaudio.transforms.MelSpectrogram(SR_FEAT, n_fft=1024, hop_length=SR_FEAT // 50, n_mels=64,
                                                        f_min=20, f_max=SR_FEAT / 2)

    def verify_unchanged(self):
        assert _sha(self.path) == self.sha256

    def features(self, wave):
        """wave: 16kHz 모노 float, 길이 = 10초 배수. 반환 [초, 129]."""
        w = np.asarray(wave, np.float32)
        if w.ndim != 1 or len(w) % (10 * SR_IN) or not np.isfinite(w).all():
            raise ValueError("Expected finite mono 16kHz audio in 10s multiples")
        out = []
        with torch.inference_mode():
            for a in range(0, len(w), 10 * SR_IN):
                y = torchaudio.functional.resample(torch.from_numpy(w[a:a + 10 * SR_IN]), SR_IN, SR_FEAT)[:10 * SR_FEAT]
                m = torch.log(self.mel(y) + 1e-8).numpy()[:, :500].reshape(64, 10, 50)
                r = y.reshape(10, SR_FEAT).pow(2).mean(1).add(1e-10).log().numpy()
                out.append(np.concatenate([m.mean(2).T, m.std(2).T, r[:, None]], 1))
        return np.concatenate(out).astype(np.float32)

    def session(self, mid_cycle=False):
        return CEStageSession(self, mid_cycle)


class CEStageSession:
    """세탁 한 번의 누적 상태. push는 순서대로만 호출한다."""

    def __init__(self, model, mid_cycle=False):
        self.m = model
        self.mid_cycle = mid_cycle
        self.n = PRIOR_N
        self.s1 = PRIOR_N * model.mu
        self.s2 = PRIOR_N * (model.sd ** 2 + model.mu ** 2)
        self.buf = np.zeros((0, 129), np.float32)  # 정규화된 과거 특징(수용영역만큼)
        self.d = None
        self.bp = deque(maxlen=4 * LAG_S)
        self.best = deque(maxlen=4 * LAG_S)
        self.t = 0  # 받은 초 수
        self.probs = deque(maxlen=4 * LAG_S)
        self.pending = []  # 아직 확정 안 된 창 시작 초

    def _normalize(self, X):
        out = np.empty_like(X)
        for i, x in enumerate(X.astype(np.float64)):
            self.n += 1
            self.s1 += x
            self.s2 += x ** 2
            m = self.s1 / self.n
            v = np.maximum(self.s2 / self.n - m ** 2, 1e-8)
            out[i] = (x - m) / (np.sqrt(v) + 1e-6)
        return out

    def _step(self, e):
        m = self.m
        if self.d is None:
            start = np.zeros(len(m.typ)) if self.mid_cycle else m.start
            self.d = start + e[m.typ]
            self.bp.append(np.zeros(len(m.typ), np.int32))
        else:
            cand = self.d[m.pi] + m.pl
            k = cand.argmax(1)
            ar = np.arange(len(m.typ))
            self.bp.append(m.pi[ar, k].astype(np.int32))
            self.d = cand[ar, k] + e[m.typ]
        self.best.append(int(self.d.argmax()))

    def _state_at(self, t):
        """시각 t의 상태: min(지금, t+10초)까지 본 최선 경로를 되짚음."""
        now = self.t - 1
        tt = min(now, t + LAG_S)
        s = self.best[tt - now - 1]
        for u in range(tt, t, -1):
            s = self.bp[u - now - 1][s]
        return int(s)

    def _window(self, s0):
        m = self.m
        st = np.array([self._state_at(t) for t in range(s0, s0 + 10)])
        a, p = m.typ[st], m.pha[st]
        y = np.zeros(10, int)
        for act, code in {0: 0, 1: 1, 3: 4, 4: 5, 5: 6}.items():
            y[a == act] = code
        y[(a == 2) & (p == 0)] = 2
        y[(a == 2) & (p == 1)] = 3
        stage = PH7[int(np.bincount(y, minlength=7).argmax())]
        pr = np.mean([self.probs[t - self.t] for t in range(s0, s0 + 10)], 0)
        return dict(start_s=s0, end_s=s0 + 10, label=COMPAT4[stage], stage=stage,
                    after_first_spin=bool(np.mean(p) >= 0.5) if not self.mid_cycle else None,
                    action_probabilities={k: round(float(v), 4) for k, v in zip(ACT6, pr)},
                    seconds=[PH7[i] for i in y], final=self.t >= s0 + 10 + LAG_S)

    def push(self, wave):
        """10초 배수의 16kHz 모노 파형을 넣고, 이번에 확정된 창 + 임시 창 결과를 돌려준다."""
        X = self.m.features(wave)
        Xn = self._normalize(X)
        ctx = self.buf
        full = np.concatenate([ctx, Xn])
        with torch.inference_mode():
            x = torch.from_numpy(full)[None]
            E = 0.5 * sum(torch.log_softmax(net(x)[0], 1) for net in self.m.nets).numpy()[len(ctx):]
        self.buf = full[-RECEPTIVE_S:]
        out = []
        for e in E:
            self._step(e.astype(np.float64))
            p = np.exp(e - e.max())
            self.probs.append(p / p.sum())
            self.t += 1
            if self.t % 10 == 0:
                self.pending.append(self.t - 10)
            if self.pending and self.t == self.pending[0] + 10 + LAG_S:
                out.append(self._window(self.pending.pop(0)))
        return out + [self._window(s0) for s0 in self.pending]
