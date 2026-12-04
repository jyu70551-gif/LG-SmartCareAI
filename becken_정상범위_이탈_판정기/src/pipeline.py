"""이상음 판정 파이프라인 (실시간): 1) k-NN 이상 -> 2) 생활 소음 판별 -> 3) 카운트 -> 4) 반복 시 알림.

  1) k-NN 판정기 (realtime.Judge): 10초 조각이 그 단계 정상 99.5% 지점 밖이면 '이상 후보'.
     (가) 크기 변화 검사: 전체 크기만 바뀐 경우(모양은 정상)는 '크기만 변함'으로 따로 표시하고 카운트하지 않는다.
  2) 생활 소음 판별기 (noise_gate.NoiseGate, CRNN): 이상 후보 조각에 생활 소음이 섞였으면 '판정 보류'.
  3) 카운트: 소음이 아닌 이상 후보만 센다. 카운트된 조각이 2번 연속이면 그 세탁의 '경보' (단계별 기록).
     보류된 조각은 연속을 끊는다 (보수적으로).
  4) 반복 알림: 세탁 기록(history JSON)에 남긴다. 최근 세탁 3번 중 2번 이상 '같은 단계'에서 경보가 나면
     '고장 의심 (반복)' 알림.

세탁 1회 결과 level
  "고장 의심 (반복)"     4) 반복 조건을 만족 (861Hz 반복이 같이 있으면 " · 861Hz 반복" 을 붙임)
  "평소와 다름 (이번 세탁)"  이번 세탁에 경보가 있지만 아직 반복은 아님
  "센서 점검"            경보는 없고 '크기만 변함'이 2번 연속 이상 (센서 부착·증폭 확인)
  "주의"                 경보 없음, 원인 미상 861Hz 소리 반복
  "판정 없음 (소리 없음)"  모든 조각이 무음 (마이크 끊김·빈 녹음)
  "정상 범위"            그 밖

무음: 정상에서 가장 조용한 조각(하위 0.1%)보다 6dB 더 조용한 조각은 판정하지 않고 연속을 끊는다 (realtime.Judge.is_silent).
"""
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from common import OUT
from dataset import SEG_SEC
from realtime import TONE_RATE_WARN, SecondFeaturizer, window_feature

HISTORY_DIR = OUT / "live"
REPEAT_K, REPEAT_N = 2, 3         # 최근 3번 중 2번


class WashHistory:
    """세탁 기록 (JSON). 4) 반복 알림 판단에 쓴다."""

    def __init__(self, path):
        self.path = Path(path)
        self.washes = json.loads(self.path.read_text(encoding="utf-8"))["washes"] if self.path.exists() else []

    def repeat_phases(self, current_phases):
        """이번 세탁 + 직전 세탁 (REPEAT_N-1)번 중 REPEAT_K번 이상 경보가 난 단계 목록."""
        recent = [set(w["alarm_phases"]) for w in self.washes[-(REPEAT_N - 1):]] + [set(current_phases)]
        cnt = {}
        for s in recent:
            for p in s:
                cnt[p] = cnt.get(p, 0) + 1
        return sorted(p for p, c in cnt.items() if c >= REPEAT_K)

    def add(self, entry):
        self.washes.append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"washes": self.washes}, ensure_ascii=False, indent=1), encoding="utf-8")


class LivePipeline:
    """소리 조각을 계속 넣으면 10초마다 판정 결과(1~3단계)를 돌려주고, end_wash() 에서 4단계까지 마친다."""

    def __init__(self, judge, gate=None, history=None):
        self.judge, self.gate, self.history = judge, gate, history
        self.rule_m, self.rule_n = judge.model["rule"]
        self.reset()

    def reset(self):
        self.fz = SecondFeaturizer(keep_frames=self.gate is not None)
        self.phase_of_sec = {}
        self.acc, self.tones, self.secs, self.acc_phase, self.acc_start = [], [], [], None, 0
        self.recent = deque(maxlen=self.rule_n)
        self.recent_size = deque(maxlen=self.rule_n)
        self.alarm_on = False
        self.results = []

    def push(self, y, phase):
        phase = self.judge.group(phase)
        s0 = (self.fz.base + len(self.fz.buf)) // 11025
        s1 = (self.fz.base + len(self.fz.buf) + len(y)) // 11025
        for s in range(s0, s1 + 1):
            self.phase_of_sec.setdefault(s, phase)
        out = []
        for sec, mel, tone in self.fz.push(y):
            p = self.phase_of_sec.pop(sec, phase)
            if p != self.acc_phase:
                self._drop(self.secs)
                self.acc, self.tones, self.secs, self.acc_phase, self.acc_start = [], [], [], p, sec
            self.acc.append(mel)
            self.tones.append(tone)
            self.secs.append(sec)
            if len(self.acc) == SEG_SEC:
                frames = (np.concatenate([self.fz.frames.pop(s) for s in self.secs])
                          if self.gate is not None else None)
                r = self.step(window_feature(self.acc), p, self.acc_start, float(np.median(self.tones)), frames)
                if r is not None:
                    out.append(r)
                    self.results.append(r)
                self.acc, self.tones, self.secs, self.acc_start = [], [], [], sec + 1
        return out

    def _drop(self, secs):
        for s in secs:
            self.fz.frames.pop(s, None)

    def step(self, feat, phase, t_sec, tone, frames):
        """10초 조각 하나: 1) k-NN -> (가) 크기 검사 -> 2) 소음 판별 -> 3) 카운트·연속.
        정상에서 가장 조용한 소리보다도 훨씬 조용한 조각(마이크 끊김·빈 녹음)은 '무음'으로 두고 판정하지 않는다."""
        if self.judge.group(phase) in self.judge.model["phases"] and self.judge.is_silent(feat):
            self.recent.append(False)
            self.recent_size.append(False)
            self.alarm_on = False
            return {"t_sec": t_sec, "phase": self.judge.group(phase), "dist": None, "ratio": None, "shape_ratio": None,
                    "exceed": False, "size_only": False, "noise_prob": None, "held": False, "counted": False,
                    "stage": "무음", "alarm": False, "alarm_start": False, "size_alarm": False,
                    "tone_db": round(float(tone), 2), "tone_flag": False,
                    "level_db": round(float(np.mean(feat[:128])), 1)}
        s = self.judge.score(feat, phase)
        if s is None:
            return None
        phase, dist, ratio, shape_ratio = s
        exceed = ratio > 1                                                  # 1) 이상 후보
        size_only = bool(exceed and shape_ratio is not None and shape_ratio <= 1)   # (가)
        noise_prob, held = None, False
        if exceed and not size_only and self.gate is not None:             # 2) 생활 소음?
            held, noise_prob = self.gate.is_noise(frames)
        counted = bool(exceed and not size_only and not held)               # 3) 카운트
        self.recent.append(counted)
        self.recent_size.append(size_only)
        alarm = sum(self.recent) >= self.rule_m
        started = alarm and not self.alarm_on
        self.alarm_on = alarm
        thr_t = self.judge.model.get("tone_thr")
        stage = ("정상" if not exceed else "크기만 변함" if size_only else
                 "생활 소음 보류" if held else "이상 카운트")
        return {"t_sec": t_sec, "phase": phase, "dist": round(dist, 4), "ratio": round(ratio, 3),
                "shape_ratio": None if shape_ratio is None else round(shape_ratio, 3),
                "exceed": bool(exceed), "size_only": size_only,
                "noise_prob": None if noise_prob is None else round(float(noise_prob), 3),
                "held": bool(held), "counted": counted, "stage": stage,
                "alarm": bool(alarm), "alarm_start": bool(started),
                "size_alarm": bool(sum(self.recent_size) >= self.rule_m),
                "tone_db": round(float(tone), 2),
                "tone_flag": bool(thr_t is not None and tone > thr_t),
                "level_db": round(float(np.mean(feat[:128])), 1)}

    def end_wash(self, wash_id=None):
        """세탁 1회 요약 + 4) 반복 알림. history 가 있으면 기록을 남긴다."""
        summ = summarize_pipeline(self.results, self.history)
        if self.history is not None:
            self.history.add({"wash_id": wash_id or time.strftime("%Y%m%d_%H%M%S"),
                              "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                              "alarm_phases": summ["alarm_phases"], "level": summ["level"]})
        return summ


def summarize_pipeline(results, history=None):
    df = pd.DataFrame(results)
    if df.empty:
        return {"level": "판정 없음", "windows": 0, "alarm_phases": []}
    alarm_phases = sorted(df[df.alarm_start].phase.unique().tolist())
    repeat = history.repeat_phases(alarm_phases) if history is not None else []
    tone_rate = float(df.tone_flag.mean())
    beep = tone_rate >= TONE_RATE_WARN
    if repeat:
        level = "고장 의심 (반복)" + (" · 861Hz 반복" if beep else "")
    elif alarm_phases:
        level = "평소와 다름 (이번 세탁)"
    elif df.size_alarm.any():
        level = "센서 점검"
    elif beep:
        level = "주의"
    elif (df.stage == "무음").all():
        level = "판정 없음 (소리 없음)"
    else:
        level = "정상 범위"
    ex = df[df.exceed]
    return {
        "level": level,
        "alarm_phases": alarm_phases,                         # 3) 카운트 조각이 2번 연속인 단계 (이번 세탁)
        "repeat_phases": repeat,                              # 4) 최근 3번 중 2번 이상 경보가 난 단계
        "alarms": [{"phase": r.phase, "start_sec": int(r.t_sec), "ratio": float(r.ratio)}
                   for r in df[df.alarm_start].itertuples()],
        "windows": int(len(df)),
        "stage_counts": df.stage.value_counts().to_dict(),    # 정상 / 이상 카운트 / 생활 소음 보류 / 크기만 변함 / 무음
        "noise_held_rate": round(float(df.held.mean()), 3),
        "exceed_rate_by_phase": df.groupby("phase").exceed.mean().round(3).to_dict(),
        "counted_rate_by_phase": df.groupby("phase").counted.mean().round(3).to_dict(),
        "tone_861hz_rate": round(tone_rate, 3),
        "max_noise_prob": None if ex.empty or ex.noise_prob.isna().all() else round(float(ex.noise_prob.max()), 3),
    }
