"""오디오 → 3초 창 특징.

- feats(): MFCC 3초 창 → 80차원 (c1~c39 평균, c0~c39 표준편차, c0 최대 상승). 절대 음량(c0 평균)은 뺀다.
- window_feats(): 이어진 오디오 → 3초 창마다 80차원 특징. 세탁 전체 캐시(outputs/dense)와 같은 계산.
- cnn_inputs(): ① 단계 CNN 입력(3초 창마다 따로 계산한 MFCC 40×130, 학습 때와 같은 방식).
"""
import numpy as np, librosa
from . import config as cfg
from .config import SR, WIN_S, N_MFCC, NFFT, HOP

FPW = int(WIN_S * SR / HOP)      # 3초 = 129 프레임


def mfcc(y, top_db="cfg"):
    """librosa 기본(멜 128, Slaney, 한 프레임 1024점·간격 256, 가운데 맞춤) → 파워 dB → DCT 40개.
    top_db: 멜 dB 하한. 기본 = config.FEAT_TOP_DB (②-c 특징). 단계 CNN 입력은 3초 조각마다 80 (학습 때와 같음)."""
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=NFFT, hop_length=HOP)
    S = librosa.power_to_db(S, top_db=cfg.FEAT_TOP_DB if top_db == "cfg" else top_db)
    return librosa.feature.mfcc(S=S, n_mfcc=N_MFCC)


def feats(M):
    M = M.astype(np.float64)
    return np.r_[M[1:].mean(1), M.std(1), np.diff(M[0]).max()]


def window_feats(y, t0=0):
    """y(SR, mono) → (F [n,80], 시작초 [n]). t0 = y의 시작 시각(초)."""
    M = mfcc(y)
    F, S = [], []
    for k in range(int(len(y) / SR) // WIN_S):
        f0 = int(k * WIN_S * SR / HOP)
        if f0 + FPW > M.shape[1]:
            break
        F.append(feats(M[:, f0:f0 + FPW])); S.append(t0 + k * WIN_S)
    return np.array(F, np.float32).reshape(-1, 80), np.array(S)


def cnn_inputs(y):
    n = len(y) // (WIN_S * SR)
    return np.stack([mfcc(y[k * WIN_S * SR:(k + 1) * WIN_S * SR], top_db=80).astype(np.float32) for k in range(n)]) if n else np.zeros((0, N_MFCC, 130), np.float32)


def load_cached(cycle):
    """캐시된 세탁 전체 특징: (F [n,80], 시작초, 단계 번호 0/1/2). 단계는 센서로 만든 구간표 기준."""
    z = np.load(cfg.DENSE_DIR / f"{cycle}.npz")
    return z["F"], z["start"], z["stage"]
