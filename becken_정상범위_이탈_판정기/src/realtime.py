"""실시간 판정기 (증명 1 · raw 방식): 학습해서 저장하기 + 새 소리 판정하기.

detector.py 는 교차검증으로 '성능표'만 만든다. 이 파일은 실제로 쓰는 판정기다.

  1) 학습해서 저장
       fit_larco()            LARCO 정상 30회 전체로 학습 (증명 1 데이터, 보정 없음)
       fit_recordings(폴더)   우리 장치(아두이노)로 녹음한 정상 세탁으로 학습
     -> outputs/model/*.pkl  (단계별 정상 특징 + 표준화 값 + 99.5% 기준값)

  2) 판정
       Judge.judge_window(특징, 단계)   10초 특징 하나 판정
       Judge.judge_clip(10초 소리, 단계)  10초 소리 하나 판정
       LiveJudge.push(소리 조각, 단계)    아두이노에서 오는 소리를 계속 넣으면
                                         10초가 찰 때마다 판정 결과를 돌려준다

판정 규칙 (팀 결정): 거리 > 그 단계 정상 거리의 99.5% 지점 이면 '기준 초과',
기준 초과 창이 2개(20초) 연속이면 경보. 세탁 1회가 끝나면 reset().

특징 계산은 extract_features.py / dataset.py / detector.py 와 같다:
  1초마다 Hann 2048 / hop 512 파워 스펙트럼 평균 -> 멜 128 (dB)
  10초 창 = 같은 단계가 이어지는 10초의 1초 멜 중앙값(128) + 대역 에너지 6개 = 134차원
"""
import pickle
from collections import deque
from datetime import datetime
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from common import HOP, N_FFT, N_MELS, OUT, SR
from dataset import MODEL_PHASES, SEG_SEC
from detector import MEL_F, PhaseKNN, band_energy  # noqa: F401  (MEL_F: noise_gate 가 realtime 을 거쳐 씀)

MODEL_DIR = OUT / "model"
LARCO_MODEL = MODEL_DIR / "detector_동일설정_raw.pkl"
PCT = 99.5                 # 기준값: 정상 거리 분포의 99.5% 지점
RULE_M, RULE_N = 2, 2      # 최근 2창 중 2창 초과 -> 경보 (= 2창 연속)
SILENCE_MARGIN_DB = 6.0    # 무음 기준: 정상에서 가장 조용한 조각(하위 0.1%)보다 6dB 더 조용하면 판정하지 않음

# 단계 묶기. "6": 센서 라벨로 나눈 6단계 그대로 (보고서 결과).
# "3": 팀 통합용 급수 / 세탁 / 탈수. 팀원 단계 모델(급수 / 세탁 / 배수·탈수)에 맞춰 배수는 탈수에 넣는다.
PHASE_GROUPS = {
    "6": {p: p for p in MODEL_PHASES},
    "3": {"급수": "급수", "가열": "세탁", "세탁": "세탁", "헹굼": "세탁", "배수": "탈수", "탈수": "탈수"},
    # 단계 구분 없음: 운전 중 모든 단계의 정상 조각을 한 모음에 넣는다. 단계 정보가 없거나 믿기 어려운 곳
    # (SmartCare 서버: 소리 단계 CNN이 becken 녹음에서 54%만 맞음)에서 쓴다.
    # 정상 30회 교차검증 오탐 1.1% (3단계 3.3%), 고장 A 경보 100%, 25℃ 정상 오탐 0% (3단계 8.7%).
    "1": {p: "전체" for p in MODEL_PHASES},
}

MEL_FB = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=0, fmax=SR / 2)
WIN = np.hanning(N_FFT).astype(np.float32)

# 861Hz '삐' 보조 신호 (보고서 부록, tone_extract.py / tone_figures.py 와 같은 계산)
# 1초 Hann FFT(1Hz 간격)에서 845~875Hz 평균 파워 - 양옆(780~830, 890~940Hz) 평균 파워 (dB).
# 고장기 녹음에만 있었지만 출처를 모르므로 경보에는 넣지 않고 따로 표시한다.
TONE_F = np.fft.rfftfreq(SR, 1 / SR)
TONE_CEN = (TONE_F >= 845) & (TONE_F <= 875)
TONE_FLANK = ((TONE_F >= 780) & (TONE_F <= 830)) | ((TONE_F >= 890) & (TONE_F <= 940))
TONE_WIN = np.hanning(SR).astype(np.float32)


def tone_db(y_1s):
    P = np.abs(np.fft.rfft(y_1s * TONE_WIN)) ** 2
    return float(10 * np.log10(P[TONE_CEN].mean() + 1e-20) - 10 * np.log10(P[TONE_FLANK].mean() + 1e-20))


# ---------------------------------------------------------------- 특징 계산
class SecondFeaturizer:
    """소리 샘플을 계속 받아 1초마다 멜 128(dB)과 861Hz 세기를 내보낸다 (extract_features.py 와 같은 계산).

    s초의 값 = 시작 위치가 [s초, s+1초) 안에 있는 2048 프레임들의 파워 평균.
    마지막 프레임이 끝나려면 N_FFT 샘플이 더 필요하므로 약 0.19초 늦게 나온다.
    """

    def __init__(self, keep_frames=False):
        self.buf = np.zeros(0, np.float32)
        self.base = 0        # buf[0] 의 절대 샘플 위치
        self.sec = 0         # 다음에 낼 초
        self.keep_frames = keep_frames
        self.frames = {}     # keep_frames: 초 -> 그 초의 프레임별 멜 파워 (약 21, 128). 생활 소음 판별기 입력

    def push(self, y):
        """y: float32 샘플 (-1~1). 완성된 초의 목록 [(초, mel128, 861Hz dB), ...] 반환."""
        self.buf = np.concatenate([self.buf, np.asarray(y, np.float32)])
        out = []
        while self.base + len(self.buf) >= (self.sec + 1) * SR + N_FFT:
            a, b = self.sec * SR, (self.sec + 1) * SR
            k0, k1 = -(-a // HOP), -(-b // HOP)          # 시작 위치가 [a, b) 인 프레임 번호
            starts = np.arange(k0, k1) * HOP - self.base
            frames = np.lib.stride_tricks.sliding_window_view(self.buf, N_FFT)[starts] * WIN
            tone = tone_db(self.buf[a - self.base:b - self.base])
            if self.keep_frames:                         # 프레임별 멜을 남김 (평균은 아래와 같은 값)
                Fm = (np.abs(np.fft.rfft(frames, axis=1)) ** 2) @ MEL_FB.T
                self.frames[self.sec] = Fm.astype(np.float32)
                mel = 10 * np.log10(Fm.mean(0) + 1e-10)
            else:
                P = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).mean(0)
                mel = 10 * np.log10(P @ MEL_FB.T + 1e-10)
            out.append((self.sec, mel, tone))
            self.sec += 1
            cut = b - self.base                          # 다음 초 시작 앞은 버림
            self.buf, self.base = self.buf[cut:], self.base + cut
        return out


def window_feature(mel_10s):
    """1초 멜 10개 (10,128) -> 판정 특징 134차원."""
    f = np.median(np.asarray(mel_10s, np.float32), axis=0)
    return np.hstack([f, band_energy(f[None])[0]]).astype(np.float32)


def shape_feature(X):
    """(가) 크기 변화 검사용 '모양' 특징: 전체 크기(멜 128칸 평균 dB)를 뺀다.
    모든 주파수가 같은 만큼 커지거나 작아지면(센서 증폭·부착 변화) 값이 그대로다 (test_cases.py 와 같음)."""
    X = np.asarray(X, np.float32)
    return X - X[..., :N_MELS].mean(-1, keepdims=True)


def seconds_feats(y):
    """소리 전체 -> 1초 멜 (T,128), 1초 861Hz 세기 (T,). 끝의 N_FFT 부족분은 0으로 채운다."""
    fz = SecondFeaturizer()
    n_sec = len(y) // SR
    out = fz.push(np.concatenate([y[: n_sec * SR], np.zeros(N_FFT, np.float32)]))
    return np.array([m for _, m, _ in out], np.float32), np.array([t for _, _, t in out], np.float32)


def seconds_mel(y):
    return seconds_feats(y)[0]


def tone_windows(tone_sec):
    """1초 861Hz 세기 -> 10초 창 중앙값 (단계와 관계없이 10초씩)."""
    n = len(tone_sec) // SEG_SEC
    return np.median(np.asarray(tone_sec[: n * SEG_SEC]).reshape(n, SEG_SEC), axis=1)


def segments(mel, phase, groups="6"):
    """1초 멜 + 1초 단계 이름 -> 10초 창 특징, 단계 (dataset.cycle_segments 와 같은 자르기).
    groups="3" 이면 단계를 먼저 묶고 나서 자른다 (세탁->헹굼처럼 같은 묶음 안의 변화는 이어서 본다)."""
    gmap = PHASE_GROUPS[groups]
    phase = np.array([gmap.get(p, "정지") for p in phase], dtype=object)
    feats, phases, starts = [], [], []
    change = np.flatnonzero(phase[1:] != phase[:-1]) + 1
    bounds = np.concatenate([[0], change, [len(phase)]])
    for a, b in zip(bounds[:-1], bounds[1:]):
        p = phase[a]
        if p == "정지":
            continue
        for s in range(a, b - SEG_SEC + 1, SEG_SEC):
            feats.append(window_feature(mel[s:s + SEG_SEC]))
            phases.append(p)
            starts.append(s)
    return np.array(feats, np.float32).reshape(-1, N_MELS + 6), np.array(phases, dtype=object), np.array(starts)


# ---------------------------------------------------------------- 학습해서 저장
def _save(knn, info, path, groups, tone_thr=None, shape_knn=None):
    model = {
        "tone_thr": tone_thr,      # 861Hz 10초 창 중앙값의 정상 99.5% 지점 (dB)
        "phases": {p: {"scaler": sc, "nn": nn, "thr": knn.thr[p][PCT]}
                   for p, (sc, nn) in knn.m.items() if p in knn.thr},
        # (가) 크기 변화 검사: 전체 크기를 뺀 '모양' 특징의 정상 bank 와 기준값
        "shape_phases": None if shape_knn is None else
        {p: {"scaler": sc, "nn": nn, "thr": shape_knn.thr[p][PCT]}
         for p, (sc, nn) in shape_knn.m.items() if p in shape_knn.thr},
        "groups": groups, "phase_map": PHASE_GROUPS[groups],
        "pct": PCT, "rule": (RULE_M, RULE_N), "sr": SR, "seg_sec": SEG_SEC,
        "made": datetime.now().isoformat(timespec="seconds"), **info,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"저장: {path}")
    for p, v in model["phases"].items():
        print(f"  {p}: 정상 10초 창 {v['nn'].n_samples_fit_}개, 기준값(99.5%) {v['thr']:.3f}")
    if tone_thr is not None:
        print(f"  861Hz 보조 신호 기준값(정상 99.5%): {tone_thr:.2f} dB")
    return path


def larco_windows(groups="6", subset="동일설정"):
    """LARCO 1초 특징(outputs/features) -> 10초 창. 실시간 판정과 똑같은 자르기를 쓴다."""
    from common import FEAT_DIR, PHASES
    from dataset import load_index
    idx = load_index(subset)
    X, rows = [], []
    for _, r in idx.iterrows():
        z = np.load(FEAT_DIR / f"{r.cycle_id}.npz")
        f, p, s = segments(z["mel"].astype(np.float32), np.array(PHASES, dtype=object)[z["phase"]], groups)
        X.append(f)
        rows.append(pd.DataFrame({"cycle_id": r.cycle_id, "phase": p, "start": s, "label": r.label}))
    return idx, np.vstack(X), pd.concat(rows, ignore_index=True)


def larco_model_path(groups="6"):
    return LARCO_MODEL if groups == "6" else MODEL_DIR / f"detector_동일설정_raw_{groups}단계.pkl"


def fit_larco(groups="6", path=None):
    """LARCO 증명 1 데이터의 정상 30회 '전체'로 학습 (보정 없음 raw)."""
    idx, X, win = larco_windows(groups)
    m = (win.label == 0).values
    knn = PhaseKNN().fit(X[m], win.phase.values[m], win.cycle_id.values[m])
    shape_knn = PhaseKNN().fit(shape_feature(X[m]), win.phase.values[m], win.cycle_id.values[m])
    tone_thr = None
    tone_dir = OUT / "tone"                       # tone_extract.py 결과 (1초 1Hz 스펙트럼 750~1000Hz)
    if tone_dir.exists():
        f = np.arange(750, 1001)
        cen, flank = (f >= 845) & (f <= 875), ((f >= 780) & (f <= 830)) | ((f >= 890) & (f <= 940))
        tw = []
        for cid in idx[idx.label == 0].cycle_id:
            P = 10 ** (np.load(tone_dir / f"{cid}.npz")["spec"].astype(np.float32) / 10)
            tw.append(tone_windows(10 * np.log10(P[:, cen].mean(1)) - 10 * np.log10(P[:, flank].mean(1))))
        tone_thr = float(np.percentile(np.concatenate(tw), PCT))
    return _save(knn, {"source": f"LARCO becken 정상 30회 (증명 1, raw, {groups}단계)",
                       "n_cycles": int((idx.label == 0).sum())}, path or larco_model_path(groups), groups, tone_thr,
                 shape_knn)


def load_recording(wav_path):
    """record 모드로 저장한 녹음 하나 -> (1초 멜, 1초 단계). 단계는 같은 이름의 _phase.csv."""
    import soundfile as sf
    wav_path = Path(wav_path)
    y, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    mel, tone = seconds_feats(y)
    ph = pd.read_csv(wav_path.with_name(wav_path.stem + "_phase.csv"))
    phase = np.full(len(mel), "정지", dtype=object)
    for _, r in ph.iterrows():                       # 열: start_sec, phase (그 초부터 이 단계)
        phase[int(r.start_sec):] = r.phase
    return mel, phase, tone


def fit_recordings(folder, path=MODEL_DIR / "detector_own.pkl", groups="6"):
    """우리 장치로 녹음한 '정상' 세탁들로 학습. 폴더 안 *.wav 하나 = 세탁 1회 (5회 이상 필요)."""
    wavs = sorted(Path(folder).glob("*.wav"))
    if len(wavs) < 5:
        raise SystemExit(f"정상 세탁 녹음이 {len(wavs)}개입니다. 기준값을 정하려면 5개 이상 필요해요.")
    X, P, C, T = [], [], [], []
    for w in wavs:
        mel, phase, tone = load_recording(w)
        T.append(tone_windows(tone))
        f, p, _ = segments(mel, phase, groups)
        X.append(f)
        P.append(p)
        C.append(np.full(len(p), w.stem, dtype=object))
        print(f"  {w.name}: 10초 창 {len(p)}개")
    X, P, C = np.vstack(X), np.concatenate(P), np.concatenate(C)
    knn = PhaseKNN().fit(X, P, C)
    shape_knn = PhaseKNN().fit(shape_feature(X), P, C)
    missing = [p for p in sorted(set(PHASE_GROUPS[groups].values())) if p not in knn.thr]
    if missing:
        print(f"주의: {missing} 단계는 10초 창이 30개 미만이라 판정하지 않아요.")
    return _save(knn, {"source": f"우리 장치 정상 녹음 {len(wavs)}회 ({folder}, {groups}단계)",
                       "n_cycles": len(wavs)}, path, groups, float(np.percentile(np.concatenate(T), PCT)), shape_knn)


# ---------------------------------------------------------------- 판정
class Judge:
    """저장된 판정기를 불러와 10초 창을 판정한다. 세탁 1회가 끝나면 reset()."""

    def __init__(self, model_path=LARCO_MODEL):
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        self.recent = deque(maxlen=self.model["rule"][1])
        self.alarm_on = False
        self.level_floor = self._level_floor()

    def _level_floor(self):
        """무음 기준 (dB): 정상 모음 10초 조각 크기(멜 128칸 평균)의 하위 0.1% 보다 SILENCE_MARGIN_DB 더 조용한 값.
        마이크가 끊기거나 녹음이 비어 있으면 정상과 거리가 멀어 '이상'으로 나오므로, 이보다 조용한 조각은 판정하지 않는다."""
        lv = [m["scaler"].inverse_transform(m["nn"]._fit_X)[:, :N_MELS].mean(1) for m in self.model["phases"].values()]
        return float(np.percentile(np.concatenate(lv), 0.1)) - SILENCE_MARGIN_DB

    def is_silent(self, feat):
        return float(np.mean(np.asarray(feat)[:N_MELS])) < self.level_floor

    @property
    def phases(self):
        return list(self.model["phases"])

    def reset(self):
        self.recent.clear()
        self.alarm_on = False

    def group(self, phase):
        """6단계 이름 -> 이 판정기의 단계 이름 (3단계 판정기면 헹굼 -> 세탁 등). 모르면 '정지'."""
        return self.model.get("phase_map", PHASE_GROUPS["6"]).get(phase, phase if phase in self.model["phases"] else "정지")

    def score(self, feat, phase):
        """1) k-NN 거리만 계산 (지속 규칙 없음). -> (단계, 거리, 기준 대비 배수, 모양 기준 대비 배수 또는 None)
        판정할 수 없는 단계면 None. 모양 배수는 (가) 크기 변화 검사가 들어 있는 판정기에서만 나온다."""
        phase = self.group(phase)
        m = self.model["phases"].get(phase)
        if m is None:
            return None
        feat = np.asarray(feat, np.float32)[None]
        dist = float(m["nn"].kneighbors(m["scaler"].transform(feat))[0].mean())
        shape_ratio = None
        ms = (self.model.get("shape_phases") or {}).get(phase)
        if ms is not None:
            d2 = float(ms["nn"].kneighbors(ms["scaler"].transform(shape_feature(feat)))[0].mean())
            shape_ratio = d2 / ms["thr"]
        return phase, dist, dist / m["thr"], shape_ratio

    def judge_window(self, feat, phase, t_sec=None, tone=None):
        """feat: 134차원 특징, phase: 단계 이름, tone: 10초 861Hz 세기 중앙값(dB, 없어도 됨).
        판정할 수 없는 단계면 None."""
        s = self.score(feat, phase)
        if s is None:
            return None
        phase, dist, ratio, _ = s
        exceed = ratio > 1
        self.recent.append(exceed)
        M, N = self.model["rule"]
        alarm = sum(self.recent) >= M
        started = alarm and not self.alarm_on
        self.alarm_on = alarm
        thr_t = self.model.get("tone_thr")
        return {"t_sec": t_sec, "phase": phase, "dist": round(dist, 4),
                "ratio": round(ratio, 3),      # 기준값 대비 배수 (1 넘으면 기준 초과)
                "exceed": bool(exceed), "alarm": bool(alarm), "alarm_start": bool(started),
                # 보조 신호: 경보와 별개. 원인 미상 861Hz 소리가 정상 99.5% 지점보다 큼
                "tone_db": None if tone is None else round(float(tone), 2),
                "tone_flag": bool(tone is not None and thr_t is not None and tone > thr_t)}

    def judge_clip(self, y, phase, sr=SR, t_sec=None):
        """10초 소리(float -1~1) 하나 판정. 지속 규칙도 같이 적용된다 (이전 판정을 기억)."""
        y = np.asarray(y, np.float32)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        mel, tone = seconds_feats(y)
        if len(mel) < SEG_SEC:
            raise ValueError(f"소리가 {len(mel)}초입니다. 10초 이상 필요해요.")
        return self.judge_window(window_feature(mel[:SEG_SEC]), phase, t_sec, float(np.median(tone[:SEG_SEC])))


class LiveJudge:
    """소리 조각을 계속 넣으면 10초마다 판정 결과를 돌려준다 (아두이노 실시간용).

    단계가 바뀌면 그때까지 모은 10초 미만 조각은 버린다 (학습 때와 같은 자르기).
    '정지' 등 판정하지 않는 단계는 건너뛰고, 지속 규칙은 판정한 창끼리만 이어진다.
    """

    def __init__(self, judge):
        self.judge = judge
        self.reset()

    def reset(self):
        self.fz = SecondFeaturizer()
        self.phase_of_sec = {}
        self.acc, self.acc_phase, self.acc_start = [], None, 0
        self.tones = []
        self.judge.reset()

    def push(self, y, phase):
        """y: 새 샘플(float -1~1), phase: 지금 단계 이름. 새로 나온 판정 결과 목록 반환."""
        phase = self.judge.group(phase)
        # 이번 조각이 덮는 초에 지금 단계를 적어 둔다 (멜은 약 0.19초 늦게 나오므로)
        s0 = (self.fz.base + len(self.fz.buf)) // SR
        s1 = (self.fz.base + len(self.fz.buf) + len(y)) // SR
        for s in range(s0, s1 + 1):
            self.phase_of_sec.setdefault(s, phase)
        results = []
        for sec, mel, tone in self.fz.push(y):
            p = self.phase_of_sec.pop(sec, phase)
            if p != self.acc_phase:
                self.acc, self.tones, self.acc_phase, self.acc_start = [], [], p, sec
            self.acc.append(mel)
            self.tones.append(tone)
            if len(self.acc) == SEG_SEC:
                r = self.judge.judge_window(window_feature(self.acc), p, t_sec=self.acc_start,
                                            tone=float(np.median(self.tones)))
                if r is not None:
                    results.append(r)
                self.acc, self.tones, self.acc_start = [], [], sec + 1
        return results


# ---------------------------------------------------------------- 세탁 1회 요약 (결과 통합용)
TONE_RATE_WARN = 0.05   # 861Hz 표시가 난 10초 창이 5% 이상이면 '삐 소리 반복'으로 본다 (realtime_check.py [B] 참고)


def summarize_wash(results):
    """세탁 1회의 10초 판정 목록 -> 결과 통합 단계로 넘길 요약 (dict).

    level
      "정상 범위"          경보 없음, 삐 소리 반복 없음
      "주의"               경보는 없지만 원인 미상 861Hz 소리가 반복됨
      "고장 의심"          한 단계 이상에서 평소와 다른 소리가 20초 넘게 이어짐 (경보)
      "고장 의심 (높음)"   경보 + 861Hz 소리 반복
    고장 확정이나 부품 이름은 말하지 않는다 (데이터에 고장 종류가 없음).
    """
    df = pd.DataFrame(results)
    if df.empty:
        return {"level": "판정 없음", "windows": 0}
    alarm_phases = sorted(df[df.alarm_start].phase.unique().tolist())
    tone_rate = float(df.tone_flag.mean()) if "tone_flag" in df else 0.0
    beep = tone_rate >= TONE_RATE_WARN
    if alarm_phases:
        level = "고장 의심 (높음)" if beep else "고장 의심"
    else:
        level = "주의" if beep else "정상 범위"
    alarms = [{"phase": r.phase, "start_sec": int(r.t_sec), "ratio": float(r.ratio)}
              for r in df[df.alarm_start].itertuples()]
    return {
        "level": level,
        "abnormal_phases": alarm_phases,            # 평소와 다른 소리가 이어진 단계
        "alarms": alarms,                           # 경보 시작 시각(세탁 시작 후 초), 단계, 기준 대비 배수
        "exceed_rate_by_phase": (df.groupby("phase").exceed.mean().round(3)).to_dict(),
        "tone_861hz_rate": round(tone_rate, 3),     # 보조 신호: 861Hz 표시가 난 10초 창 비율
        "windows": int(len(df)),
    }
