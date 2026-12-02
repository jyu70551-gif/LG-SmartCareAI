"""STEP 3. 센서 기반 구간 라벨 → 오디오 시간축 구간표.

1초 프레임 라벨 (우선순위 높은 순):
  탈수  centrifuge_label == 1
  급수  water_inlet > 0           (3초 이하 틈 메움)
  배수  water_outlet > 0          (30초 이하 틈 메움, 배수펌프 유량은 끊겨서 측정됨)
  세탁  모터 동작(power>10W) 또는 히터 — 30초 이하 휴지는 세탁에 포함 (헹굼·가열 포함)
  정지  나머지 (학습에서 제외)

정렬(step02) lag로 오디오 시간으로 옮긴 뒤, 정렬오차 대비 경계를 TRIM초씩 깎는다.
출력:
  outputs/segments.csv       구간표 (cycle, machine, state, program, stage, start, end[오디오 초])
  outputs/frame_labels/<cycle>.npz  오디오 초 단위 stage 코드 + motor_on 마스크
"""
import _paths  # noqa: F401  experiments 하위 폴더를 import 경로에 추가
import numpy as np, pandas as pd
from common import cycle_files, OUT, AUDIO_META
from step02_align_audio_sensor import load_sensor

STAGES = ["정지", "급수", "세탁", "배수", "탈수"]  # 코드 0..4
CODE = {s: i for i, s in enumerate(STAGES)}
MOTOR_W = 10
TRIM = 3
MIN_LEN = {"급수": 5, "세탁": 30, "배수": 5, "탈수": 20}


def fill_gaps(mask, max_gap):
    """True 사이의 max_gap 이하 False 구간을 True로."""
    m = mask.copy()
    idx = np.flatnonzero(m)
    if len(idx) < 2:
        return m
    gaps = np.diff(idx)
    for i in np.flatnonzero((gaps > 1) & (gaps <= max_gap + 1)):
        m[idx[i] : idx[i + 1]] = True
    return m


def runs(code):
    idx = np.flatnonzero(np.diff(code) != 0) + 1
    s, e = np.r_[0, idx], np.r_[idx, len(code)]
    return [(int(a), int(b), int(code[a])) for a, b in zip(s, e)]


def sensor_frame_labels(S):
    p, h = S.power.values, S.heating_label.values
    motor = p > MOTOR_W
    spin = S.centrifuge_label.values == 1
    inlet = fill_gaps(S.water_inlet.values > 0, 3)
    outlet = fill_gaps(S.water_outlet.values > 0, 30)
    wash = fill_gaps(motor | (h == 1), 30)
    code = np.zeros(len(S), int)
    for name, m in [("세탁", wash), ("배수", outlet), ("급수", inlet), ("탈수", spin)]:
        code[m] = CODE[name]  # 뒤에 쓴 것이 우선
    return code, motor


def to_audio(arr, lag, n_audio, fill=0):
    """sensor 초 i → audio 초 i+lag."""
    out = np.full(n_audio, fill, arr.dtype)
    s0, s1 = max(0, -lag), min(len(arr), n_audio - lag)
    if s1 > s0:
        out[s0 + lag : s1 + lag] = arr[s0:s1]
    return out


if __name__ == "__main__":
    al = pd.read_csv(OUT / "alignment.csv").set_index("cycle")
    meta = pd.read_csv(AUDIO_META)
    meta["cycle"] = meta.file_name.str.replace(".wav", "", regex=False)
    meta = meta.set_index("cycle")
    (OUT / "frame_labels").mkdir(parents=True, exist_ok=True)
    rows = []
    for cid, (flac, sens) in cycle_files().items():
        a = al.loc[cid]
        if not a.ok:
            continue
        lag = int(a.lag)
        S = load_sensor(sens)
        code_s, motor_s = sensor_frame_labels(S)
        code = to_audio(code_s, lag, int(a.audio_sec))
        motor = to_audio(motor_s, lag, int(a.audio_sec), False)
        np.savez_compressed(OUT / "frame_labels" / f"{cid}.npz", code=code.astype(np.int8), motor=motor)
        m = meta.loc[cid]
        for s, e, c in runs(code):
            st = STAGES[c]
            if st == "정지":
                continue
            s2, e2 = s + TRIM, e - TRIM
            if e2 - s2 < MIN_LEN[st]:
                continue
            rows.append(dict(cycle=cid, machine=m.machine, state=m.state, program=m.program_name,
                             heat=m.program_heat, load=m.target_load, stage=st, start=s2, end=e2,
                             dur=e2 - s2, motor_frac=round(float(motor[s2:e2].mean()), 3)))
    seg = pd.DataFrame(rows)
    seg.to_csv(OUT / "segments.csv", index=False, encoding="utf-8-sig")
    print("구간 수:", len(seg), " 사이클:", seg.cycle.nunique())
    print(seg.pivot_table(index="machine", columns="stage", values="dur", aggfunc="count").fillna(0).astype(int))
    print("\n총 길이(분):")
    print((seg.pivot_table(index="machine", columns="stage", values="dur", aggfunc="sum") / 60).round(0))
