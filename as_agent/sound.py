"""트리거 기반 녹음 + 소리 분석 결과.

녹음은 항상 켜두지 않는다. 아래 경우에만, 고객이 녹음에 동의한 상태에서 10초 클립을 남긴다.
  1) ThinQ 로그에 에러코드가 뜬 시점 (그 직전 클립 포함)
  2) 진동이 임계값을 넘은 시점
  3) 고객이 소음을 호소한 경우, 해당 단계(기본: 탈수 고속 구간)의 진동 상위 시점

세탁 단계 판별: sound_model.py 로 학습한 분류기(data/sound/stage_model.joblib)가 실제 클립 오디오를 듣고 판별.
  클립 원본은 data/sound/clips/ (데모 녹음 1회분). 없으면 file_summary.zip (기본: ~/Downloads, 환경변수 SMARTCARE_SOUND_ZIP),
  그것도 없으면 데이터셋 라벨로 대신한다.
  분석한 클립은 out/clips/ 에 복사해 리포트에서 바로 재생할 수 있게 한다.
이상음 특징(dB 변화, 주파수 대역, 패턴, 점수): 데이터셋에 고장음이 없어서 시나리오별 가정값(더미).
실제 이상음 모델이 생기면 analyze()만 교체하면 된다.
"""
import os
import zipfile
from functools import lru_cache

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
LABELS = os.path.join(BASE, "data", "sound", "labels_10s.csv")
MODEL = os.path.join(BASE, "data", "sound", "stage_model.joblib")
ZIP = os.environ.get("SMARTCARE_SOUND_ZIP") or os.path.join(os.path.expanduser("~"), "Downloads", "file_summary.zip")
CLIP_DIR = os.path.join(BASE, "data", "sound", "clips")  # 데모 녹음 1회분(180227_1821) 10초 클립
CLIPS = os.path.join(BASE, "out", "clips")
VIB_TRIGGER = 1.0  # g
MIN_PROB = 0.6  # 분류기 확률이 이보다 낮으면 단계 판정 보류

# 시나리오별 이상음 특징 (가정값). db_delta는 같은 기기·같은 단계의 평소 소리 대비.
PROFILE = {
    "normal": dict(db_delta=1, band="-", pattern="평소 범위의 소리", score=0.12),
    "OE_drain": dict(db_delta=4, band="100~300Hz", pattern="배수펌프 구동음이 계속되나 물 빠지는 소리 없음", score=0.55),
    "UE_unbalance": dict(db_delta=9, band="50~150Hz", pattern="탈수 가속 중 둔탁한 충격음 반복", score=0.80),
    "IE_intake": dict(db_delta=-6, band="2~4kHz", pattern="급수 소리가 평소보다 약함", score=0.50),
    "LE_motor": dict(db_delta=-12, band="50~60Hz", pattern="회전음 없이 모터 '웅' 소리만 남", score=0.70),
    "bearing_noise": dict(db_delta=8, band="1~4kHz", pattern="고속 탈수에서만 금속성 '우웅·갈리는' 소리", score=0.85),
    "FE_overflow": dict(db_delta=3, band="2~4kHz", pattern="세탁 중에도 급수 소리가 계속 들림", score=0.60),
    "PE_sensor": dict(db_delta=0, band="-", pattern="소리 특이점 없음 (센서 신호 문제)", score=0.20),
}


@lru_cache(maxsize=1)
def _classifier():
    """(모델, zip 인덱스) — 둘 중 하나라도 없으면 None."""
    if not os.path.exists(MODEL):
        return None
    import joblib
    if os.path.isdir(CLIP_DIR) and os.listdir(CLIP_DIR):
        idx = {f: os.path.join(CLIP_DIR, f) for f in os.listdir(CLIP_DIR) if f.endswith(".mp3")}
        return joblib.load(MODEL), None, idx
    if not os.path.exists(ZIP):
        return None
    z = zipfile.ZipFile(ZIP)
    idx = {os.path.basename(i.filename): i for i in z.infolist()
           if i.filename.endswith(".mp3") and "/tmp" not in i.filename}
    return joblib.load(MODEL), z, idx


def classify_clip(name):
    """클립 1개 → (단계, 확률, 출처). 원본 클립을 out/clips 에 복사."""
    c = _classifier()
    if c is None or name not in c[2]:
        return None
    from sound_model import clip_feature
    model, z, idx = c
    if z is None:
        with open(idx[name], "rb") as f:
            data = f.read()
    else:
        data = z.read(idx[name])
    os.makedirs(CLIPS, exist_ok=True)
    with open(os.path.join(CLIPS, name), "wb") as f:
        f.write(data)
    prob = model.predict_proba([clip_feature(data)])[0]
    k = prob.argmax()
    return str(model.classes_[k]), float(prob[k])


@lru_cache(maxsize=1)
def _labels():
    lab = pd.read_csv(LABELS)
    return lab.set_index("clip_name").state


def triggers(log, complaint=None, consent=True, top=3):
    """녹음할 시점(로그 행 인덱스)과 이유."""
    if not consent:
        return []
    out = {}
    err = log.index[log.error_code != ""]
    for i in err:
        out.setdefault(i, "에러코드 발생")
        if i - 1 in log.index:
            out.setdefault(i - 1, "에러 직전")
    for i in log.index[log.vibration_g > VIB_TRIGGER]:
        out.setdefault(i, "진동 임계 초과")
    if complaint:
        stage = complaint.get("stage", "탈수")
        if stage == "탈수":  # 소음 호소는 대부분 고속 탈수 — 최고 회전의 80% 이상 구간
            cand = log[(log.stage == stage) & (log.rpm > log.attrs.get("max_rpm", 1200) * 0.8)]
        else:
            cand = log[(log.stage == stage) & (log.rpm.abs() > 0)] if stage != "급수" else log[log.stage == stage]
        for i in cand.vibration_g.nlargest(top).index:
            out.setdefault(i, f"고객 소음 호소 ({stage})")
    # 같은 이유가 너무 많으면 앞뒤 대표만
    items = sorted(out.items())
    if len(items) > 6:
        items = items[:3] + items[-3:]
    return items


def analyze(log, picks):
    """녹음 클립별 분석 결과."""
    lab = _labels()
    scen = log.attrs.get("scenario", "normal")
    prof = PROFILE[scen]
    rows = []
    for i, reason in picks:
        r = log.loc[i]
        res = classify_clip(r["clip"])
        if res:
            s_stage, s_prob, src = res[0], round(res[1], 2), "분류기"
        else:
            s_stage = lab.get(r["clip"])
            s_stage, s_prob, src = (s_stage if isinstance(s_stage, str) else "전환 구간"), None, "데이터셋 라벨"
        if scen == "LE_motor" and r.rpm == 0 and r.stage == "세탁":
            # 데이터셋에 '모터 정지' 소리가 없어서 가정값
            s_stage, s_prob, src = "정지(회전음 없음)", None, "가정 (해당 소리 데이터 없음)"
        anomalous = r.error_code != "" or r.vibration_g > VIB_TRIGGER or (
            scen == "bearing_noise" and r.stage == "탈수" and r.rpm > 0)
        p = prof if anomalous or scen != "normal" else PROFILE["normal"]
        rows.append({
            "t": int(r.t), "mmss": f"{int(r.t) // 60:02d}:{int(r.t) % 60:02d}", "clip": r["clip"], "reason": reason,
            "log_stage": r.stage + (f"/{r.phase}" if r.phase else ""), "sound_stage": s_stage,
            "sound_prob": s_prob, "stage_source": src,
            "stage_match": None if (s_prob is not None and s_prob < MIN_PROB) else s_stage == r.stage, "rpm": int(r.rpm), "vibration_g": float(r.vibration_g),
            **p,
        })
    return pd.DataFrame(rows)
