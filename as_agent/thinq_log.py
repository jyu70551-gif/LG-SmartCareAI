"""ThinQ 더미 로그 + 고장 시나리오 생성기.

뼈대: 공개 세탁기 오디오 데이터셋(r9984s6rxd)을 4단계(불림·급수·세탁·탈수)로 라벨링한 실제 세탁 1회의
단계 전환 시각(data/sound/transitions.csv). 그 시간축 위에 10초 간격 ThinQ 로그를 만들고
시나리오별 고장을 주입한다. 로그 시각이 10초 오디오 클립(labels_10s.csv clip_name)과 1:1로 맞는다.

모든 수치는 시연용 더미 값이다 (LG 내부 데이터 아님).
"""
import os
import random

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
SOUND = os.path.join(BASE, "data", "sound")
STEP = 10  # 초 (오디오 클립 길이와 같음)
DRAIN_S = 90  # 탈수 단계 앞부분 배수 구간 (데이터셋 라벨에는 배수 단계가 따로 없음)
DECEL_S = 30  # 탈수 구간 끝 감속
DEFAULT_FILE = "180227_1821.mp3"  # 신뢰도 높음(71분 표준 20구간)
# 고장이 나는 구간: (단계, 몇 번째 구간(0부터), 에러까지 버티는 최소 길이 초). 기계는 그 단계를 계속 시도하므로 구간을 늘린다.
FAULT_AT = {"OE_drain": ("탈수", 0, 620), "UE_unbalance": ("탈수", 0, 400),
            "IE_intake": ("급수", 1, 500), "LE_motor": ("세탁", 2, 200),
            "FE_overflow": ("세탁", 1, 240), "PE_sensor": ("급수", 0, 200)}

SCENARIOS = {
    "normal": "정상 세탁",
    "OE_drain": "배수 불량 (OE): 배수 경로 막힘",
    "UE_unbalance": "탈수 불량 (UE): 반복 탈수 실패, 진동 과다",
    "IE_intake": "급수 불량 (IE): 급수 시간 초과",
    "LE_motor": "회전 이상 (LE): 세탁 중 모터 정지",
    "bearing_noise": "에러코드 없는 탈수 소음: 베어링 마모 진행",
    "FE_overflow": "과급수 (FE): 세탁 중 급수밸브가 닫히지 않아 수위 계속 상승",
    "PE_sensor": "수위센서 이상 (PE): 급수 중 수위 값이 튐",
}


def timeline(file=DEFAULT_FILE):
    """[(stage, start_s, end_s)] — 실제 녹음 1회의 단계 구간."""
    t = pd.read_csv(os.path.join(SOUND, "transitions.csv"))
    s = pd.read_csv(os.path.join(SOUND, "file_summary.csv"))
    t = t[t.file == file].sort_values("time_s")
    dur = float(s.loc[s.file == file, "duration_s"].iloc[0])
    starts = [0.0] + t.time_s.tolist()
    stages = [t.from_state.iloc[0]] + t.to_state.tolist()
    ends = starts[1:] + [dur]
    return [(st, a, b) for st, a, b in zip(stages, starts, ends)]


def clip_name(file, ts):
    return f"{os.path.splitext(file)[0]}_{int(ts // STEP):04d}.mp3"


def _row(ts, stage, rnd, max_rpm, seg_start, seg_end, water):
    pos = ts - seg_start
    r = {"t": int(ts), "stage": stage, "phase": "", "rpm": 0, "water_level": water,
         "vibration_g": round(abs(rnd.gauss(0.03, 0.01)), 3), "error_code": "", "event": ""}
    if stage == "급수":
        r["water_level"] = min(60, water + 6)
        r["phase"] = "급수밸브 열림"
    elif stage == "세탁":
        r["rpm"] = rnd.choice([40, 45, 50]) * (1 if (pos // 20) % 2 == 0 else -1)
        r["vibration_g"] = round(abs(rnd.gauss(0.18, 0.04)), 3)
    elif stage == "탈수":
        if pos < DRAIN_S:
            r["phase"] = "배수"
            r["water_level"] = max(0, water - 8)
        else:
            r["phase"] = "회전"
            r["water_level"] = 0
            # 가속 60초, 구간 끝 30초는 감속 (실제 녹음도 탈수 끝에 감속하며 조용해짐)
            ramp = min(1.0, (pos - DRAIN_S) / 60, max(0.0, (seg_end - ts) / DECEL_S))
            r["rpm"] = int(max_rpm * ramp * (0.97 + rnd.random() * 0.03))
            r["vibration_g"] = round(abs(rnd.gauss(0.25 + 0.25 * ramp, 0.05)), 3)
    return r


def generate(scenario="normal", file=DEFAULT_FILE, model="F21WDSPR", seed=0):
    """ThinQ 로그(DataFrame)를 돌려준다. 고장 시나리오는 에러 발생 시점에서 코스가 멈춘다."""
    if scenario not in SCENARIOS:
        raise ValueError(f"시나리오: {list(SCENARIOS)}")
    rnd = random.Random(seed)
    max_rpm = 1200 if model.upper().startswith("F") else 700  # 드럼 F*, 통돌이 T*
    segs = timeline(file)
    rows, water, stop = [], 0, None
    spin_seen = intake_seen = wash_seen = 0
    for stage, a, b in segs:
        orig_b = b
        if stop is not None:
            break
        stage_idx = {"탈수": spin_seen, "급수": intake_seen, "세탁": wash_seen}.get(stage, 0)
        f = FAULT_AT.get(scenario)
        if f and f[0] == stage and f[1] == stage_idx:
            b = max(b, a + f[2])
        ts = a - a % STEP
        while ts < b:
            r = _row(ts, stage, rnd, max_rpm, a, b, water)
            pos = ts - a
            # ---- 고장 주입 -------------------------------------------------
            if scenario == "OE_drain" and stage == "탈수" and stage_idx == 0:
                r["phase"] = "배수"
                r["rpm"] = 0
                r["water_level"] = max(42, water - 1)  # 물이 거의 안 빠짐
                if pos >= 600:
                    r["error_code"], r["event"] = "OE", "배수 시간 초과 (10분)"
                    stop = ts
            if scenario == "UE_unbalance" and stage == "탈수" and stage_idx == 0 and pos >= DRAIN_S:
                k = int((pos - DRAIN_S) // 60)  # 1분마다 재시도
                p = (pos - DRAIN_S) % 60
                r["rpm"] = int(min(320, p * 9)) if p < 40 else 60
                r["vibration_g"] = round(abs(rnd.gauss(1.4, 0.2)) if p > 25 else abs(rnd.gauss(0.4, 0.1)), 3)
                if 40 <= p < 40 + STEP:
                    r["event"] = f"불균형 감지, 탈수 재시도 {k + 1}회"
                if k >= 4:
                    r["error_code"], r["event"] = "UE", "탈수 5회 시도 모두 실패"
                    stop = ts
            if scenario == "IE_intake" and stage == "급수" and stage_idx == 1:
                r["water_level"] = min(60, water + 1)  # 물이 약하게 들어옴
                if pos >= 480:
                    r["error_code"], r["event"] = "IE", "급수 시간 초과 (8분)"
                    stop = ts
            if scenario == "LE_motor" and stage == "세탁" and stage_idx == 2 and pos >= 120:
                r["rpm"], r["phase"] = 0, "모터 구동 명령 중"
                r["vibration_g"] = round(abs(rnd.gauss(0.02, 0.005)), 3)
                if pos >= 180:
                    r["error_code"], r["event"] = "LE", "회전 감지 안 됨"
                    stop = ts
            if scenario == "FE_overflow" and stage == "세탁" and stage_idx == 1 and pos >= 60:
                r["water_level"] = min(90, water + 3)  # 급수 명령 없이 수위 상승
                if pos == 60:
                    r["event"] = "급수밸브 닫힘 상태에서 수위 상승"
                if r["water_level"] >= 85:
                    r["error_code"], r["event"] = "FE", "수위 상한 초과 (과급수)"
                    stop = ts
            if scenario == "PE_sensor" and stage == "급수" and stage_idx == 0 and pos >= 40:
                r["water_level"] = [5, 58, 12, 60, 0, 47][int(pos // STEP) % 6]  # 실제 물과 무관하게 값이 튐
                if pos >= 150:
                    r["error_code"], r["event"] = "PE", "수위 신호 이상"
                    stop = ts
            if scenario == "bearing_noise" and stage == "탈수" and r["rpm"] > max_rpm * 0.6:
                r["vibration_g"] = round(r["vibration_g"] * 1.45, 3)  # 진동 소폭 증가, 에러코드는 없음
            # ---------------------------------------------------------------
            water = r["water_level"]
            # 고장으로 늘어난 구간은 원래 구간의 오디오를 반복 사용 (같은 단계의 실제 소리)
            # 배수가 길어지면 배수 구간(탈수 앞 90초) 소리를, 그 밖은 원래 구간 소리를 반복
            win = DRAIN_S if r["phase"] == "배수" else orig_b - a
            r["clip"] = clip_name(file, ts if ts < orig_b and (r["phase"] != "배수" or ts - a < DRAIN_S)
                                  else a + (ts - a) % win)
            rows.append(r)
            if stop is not None:
                break
            ts += STEP
        spin_seen += stage == "탈수"
        intake_seen += stage == "급수"
        wash_seen += stage == "세탁"
    log = pd.DataFrame(rows)
    log.attrs.update(scenario=scenario, file=file, model=model, max_rpm=max_rpm)
    return log


def history(scenario, model="F21WDSPR", weeks=6, seed=0):
    """최근 주간 탈수 구간 진동 평균 — 베어링처럼 서서히 나빠지는 고장의 추세 근거."""
    rnd = random.Random(seed + 7)
    out = []
    for w in range(weeks, 0, -1):
        base = 0.48 + rnd.gauss(0, 0.015)
        if scenario == "bearing_noise":
            base *= 1 + 0.09 * (weeks - w)  # 주마다 약 9%씩 증가
        out.append({"weeks_ago": w, "spin_vibration_g": round(base, 3)})
    return pd.DataFrame(out)


if __name__ == "__main__":
    for sc in SCENARIOS:
        lg = generate(sc)
        last = lg.iloc[-1]
        print(f"{sc:14s} 행 {len(lg):4d}, 마지막 {last.t:5d}s {last.stage}/{last.phase} "
              f"에러={last.error_code or '-'} 이벤트={last.event or '-'}")
