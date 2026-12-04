"""1초 특징 -> 10초 세그먼트 데이터셋.

세그먼트 = 같은 세탁 단계가 연속된 구간을 10초씩 자른 조각.
특징 = 10초 동안 로그-멜(dB)의 중앙값 (짧은 이벤트 소음의 영향을 줄여
지속적인 파형 변화만 보도록 함).
"""
import numpy as np
import pandas as pd

from common import FEAT_DIR, INDEX_CSV, PHASE_ID, PHASES

SEG_SEC = 10
MODEL_PHASES = ["급수", "가열", "세탁", "헹굼", "배수", "탈수"]  # '정지' 제외


SETUP_CHANGE = "2023-10-09"  # 이 날부터 녹음 설정(게인/마이크)이 바뀜. 배경소음 -65 -> -73.5 dB


def load_index(subset="주평가"):
    """주평가: 실내 16℃ (정상 30 / 고장 35)
    동일설정: 실내 16℃ 중 녹음 설정 변경 전 (정상 30 / 고장 10)"""
    idx = pd.read_csv(INDEX_CSV)
    idx["녹음설정"] = np.where(idx.timestamp < SETUP_CHANGE, "A", "B")
    if subset in ("주평가", "동일설정"):
        idx = idx[idx["주평가"]]
    if subset == "동일설정":
        idx = idx[idx["녹음설정"] == "A"]
    return idx.reset_index(drop=True)


def _ref_spectrum(mel, ph, rms, kind):
    """회차 기준 스펙트럼. drain = 배수(펌프) 구간 중앙값, bg = 가장 조용한 5% 초 중앙값."""
    if kind == "drain":
        return np.median(mel[ph == PHASE_ID["배수"]], axis=0)
    return np.median(mel[rms <= np.percentile(rms, 5)], axis=0)


_SETUP_H = {}


def setup_transfer(kind):
    """녹음 설정 B의 주파수 특성 H(f) (dB) = 고장B 기준 스펙트럼 중앙값 - 고장A 기준 스펙트럼 중앙값.
    고장 A/B는 같은 기기 상태이므로 기준 소리(펌프 또는 배경)의 차이 = 녹음 설정 차이로 본다."""
    if kind not in _SETUP_H:
        idx = load_index("주평가")
        refs = {"A": [], "B": []}
        for _, r in idx[idx.label == 1].iterrows():
            z = np.load(FEAT_DIR / f"{r.cycle_id}.npz")
            refs[r["녹음설정"]].append(_ref_spectrum(z["mel"].astype(np.float32), z["phase"], z["rms"], kind))
        _SETUP_H[kind] = np.median(refs["B"], axis=0) - np.median(refs["A"], axis=0)
    return _SETUP_H[kind]


NORMS = ["raw", "drain", "bg", "cmn", "H_drain", "H_bg"]


def normalize(cid, mel, ph, rms, norm):
    """녹음 설정 차이 보정.
    raw     : 보정 없음
    drain   : 회차마다 배수(펌프) 스펙트럼을 뺌 (배수 단계는 학습에서 제외)
    bg      : 회차마다 배경 소음(가장 조용한 5% 초) 스펙트럼을 뺌
    cmn     : 회차마다 '정지' 제외 전체 평균 스펙트럼을 뺌
    H_drain : 녹음 설정 B 회차에만 setup_transfer('drain')을 빼줌 (한 번 추정, 공통 적용)
    H_bg    : 녹음 설정 B 회차에만 setup_transfer('bg')를 빼줌
    """
    if norm == "raw":
        return mel
    if norm in ("drain", "bg"):
        return mel - _ref_spectrum(mel, ph, rms, norm)
    if norm == "cmn":
        return mel - mel[ph != PHASE_ID["정지"]].mean(0)
    if norm in ("H_drain", "H_bg"):
        is_b = cid_setup(cid) == "B"
        return mel - setup_transfer(norm[2:]) if is_b else mel
    raise ValueError(norm)


_SETUP_OF = {}


def cid_setup(cid):
    if not _SETUP_OF:
        idx = pd.read_csv(INDEX_CSV)
        _SETUP_OF.update(dict(zip(idx.cycle_id, np.where(idx.timestamp < SETUP_CHANGE, "A", "B"))))
    return _SETUP_OF[cid]


def cycle_segments(cid, norm="raw", return_starts=False):
    z = np.load(FEAT_DIR / f"{cid}.npz")
    mel = z["mel"].astype(np.float32)
    ph = z["phase"]
    mel = normalize(cid, mel, ph, z["rms"], norm)
    feats, phases, starts = [], [], []
    change = np.flatnonzero(np.diff(ph)) + 1
    bounds = np.concatenate([[0], change, [len(ph)]])
    for a, b in zip(bounds[:-1], bounds[1:]):
        p = PHASES[ph[a]]
        if p not in MODEL_PHASES or (norm == "drain" and p == "배수"):
            continue
        for s in range(a, b - SEG_SEC + 1, SEG_SEC):
            feats.append(np.median(mel[s:s + SEG_SEC], axis=0))
            phases.append(p)
            starts.append(s)
    if return_starts:
        return np.array(feats, np.float32), np.array(phases), np.array(starts)
    return np.array(feats, np.float32), np.array(phases)


def build(subset="주평가", norm="raw"):
    idx = load_index(subset)
    X, P, C = [], [], []
    for cid in idx.cycle_id:
        f, p = cycle_segments(cid, norm)
        X.append(f)
        P.append(p)
        C.append(np.full(len(p), cid, dtype=object))
    seg = pd.DataFrame({"cycle_id": np.concatenate(C), "phase": np.concatenate(P)})
    seg = seg.merge(idx[["cycle_id", "label", "조건", "세탁무게", "실내온도", "녹음설정"]],
                    on="cycle_id", how="left")
    return idx, np.concatenate(X), seg
