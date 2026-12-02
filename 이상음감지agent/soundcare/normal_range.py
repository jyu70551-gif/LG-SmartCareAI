"""②-c 정상 작동 범위: 단계별 특징 분포 → 마할라노비스 거리 / 임계값.

score > 1 이면 그 창은 '범위 밖'. 임계값 = 기준 세탁을 하나씩 빼고 잰 점수의 PCT 백분위 (낙관 편향 방지).
"""
import numpy as np
from sklearn.covariance import LedoitWolf
from . import config as cfg


def _dist(Z, P):
    return np.sqrt(np.einsum("ij,jk,ik->i", Z, P, Z))


def _fit_stage(Z):
    mu, sd = Z.mean(0), Z.std(0) + 1e-9
    return mu, sd, LedoitWolf().fit((Z - mu) / sd).precision_


class NormalRange:
    def __init__(self, F, st, cyc):
        """F [n,80], st 단계 번호 [n], cyc 세탁 id [n] (기준 세탁들의 창)."""
        F = F.astype(np.float64)
        self.m, self.th = {}, {}
        for s in range(3):
            k = st == s
            if k.sum() < 50:
                continue
            self.m[s] = _fit_stage(F[k])
            oos = []
            for c in np.unique(cyc[k]):
                tr, te = k & (cyc != c), k & (cyc == c)
                if tr.sum() < 50:
                    continue
                mu, sd, P = _fit_stage(F[tr])
                oos.append(_dist((F[te] - mu) / sd, P))
            d = np.concatenate(oos) if oos else _dist((F[k] - self.m[s][0]) / self.m[s][1], self.m[s][2])
            self.th[s] = np.percentile(d, cfg.PCT) * cfg.ALPHA

    def score(self, F, st):
        out = np.zeros(len(F))
        for s, (mu, sd, P) in self.m.items():
            k = st == s
            if k.any():
                out[k] = _dist((F[k].astype(np.float64) - mu) / sd, P) / self.th[s]
        return out
