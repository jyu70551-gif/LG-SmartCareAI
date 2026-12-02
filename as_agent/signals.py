"""진단 규칙이 읽는 신호(사실)를 한곳에서 뽑는다.

입력: 상담(case), ThinQ 로그(log), 녹음 분석(sound), 주간 진동 추세(hist).
규칙(rules.py)은 이 dict만 보고 판단한다. 새 신호가 필요하면 여기에 추가한다.
수치 기준(정상 배수 약 1.5분 등)은 시연용 가정값이다.
"""
from datetime import date
from difflib import SequenceMatcher

FAILED = ("unresolved", "tried_failed")


def _months_since(purchase, today=None):
    if not purchase:
        return None
    today = today or date.today()
    try:
        y, m, d = map(int, purchase.split("-"))
    except ValueError:
        return None
    return (today.year - y) * 12 + today.month - m - (today.day < d)


def _norm(text):
    return " ".join((text or "").split())


def same_step(a, b):
    """같은 조치인지: 한쪽이 다른 쪽에 들어 있거나, 띄어쓰기를 뺀 문장이 75% 이상 같다 ("내리세요"/"내려주세요")."""
    a, b = "".join((a or "").split()), "".join((b or "").split())
    if not a or not b:
        return False
    return a in b or b in a or SequenceMatcher(None, a, b).ratio() >= 0.75


def tried(case, *words):
    """고객이 해봤지만 해결 안 된 자가조치 중 words를 포함하는 것."""
    return [a["instruction"] for a in case.get("actions", [])
            if a.get("result") in FAILED and any(w in a.get("instruction", "") for w in words)]


def official_items(case):
    """공식 매뉴얼 점검 항목 + 고객이 실제로 해봤는지.

    case["official"]["items"]: [{"question", "instruction", "ref"}] — 상담 앱이 모델 매뉴얼에서 꺼낸 것.
    상태: tried_failed(해봤지만 안 됨) / resolved / not_done(안내했지만 안 함) / not_offered(안내 안 됨).
    """
    official = case.get("official") or {}
    actions = case.get("actions", [])
    out = []
    for item in official.get("items", []):
        ins = _norm(item.get("instruction"))
        state = "not_offered"
        for a in actions:
            if same_step(a.get("instruction"), ins) or same_step(a.get("instruction"), item.get("question")):
                state = ("tried_failed" if a.get("result") in FAILED else
                         "resolved" if a.get("result") == "resolved" else "not_done")
                break
        out.append({**item, "state": state})
    return out


def previous_visits(case):
    """같은 기기의 이전 방문 결과 (기사가 기록한 것)."""
    out = []
    for h in case.get("device_history") or []:
        v = h.get("visit")
        if v:
            out.append({**v, "date": (h.get("created_at") or "")[:10]})
    return out


def extract(case, log, sound, hist):
    code = (case.get("error_code") or "").upper()
    log_codes = [c for c in log.error_code.unique() if c] if not log.empty else []
    lc = log_codes[-1] if log_codes else ""
    model = case.get("model") or ""
    max_rpm = log.attrs.get("max_rpm", 1200)
    s = {
        "code": lc or code, "customer_code": code, "log_code": lc,
        "drum": model.upper().startswith("F"), "max_rpm": max_rpm,
        "symptom": " ".join(case.get("symptoms", [])),
        "purchase_months": _months_since(case.get("purchase_date")),
        "has_sound": not sound.empty,
        "winter": (case.get("_today") or date.today()).month in (12, 1, 2),
    }
    # 배수 (OE)
    dr = log[(log.stage == "탈수") & (log.phase == "배수")]
    s["drain_min"] = len(dr) * 10 / 60
    s["drain_wl"] = (int(dr.water_level.iloc[0]), int(dr.water_level.iloc[-1])) if len(dr) else (0, 0)
    s["pump_hum"] = not sound.empty and sound.band.eq("100~300Hz").any()
    # 탈수 불균형 (UE)
    s["ue_retries"] = int(log.event.str.contains("불균형 감지").sum()) + 1
    s["peak_vib"] = float(log.vibration_g.max()) if not log.empty else 0.0
    s["spin_rpm_max"] = int(log[log.stage == "탈수"].rpm.max()) if (log.stage == "탈수").any() else 0
    # 급수 (IE)
    it = log[log.stage == "급수"]
    s["intake_min"] = (it.groupby((it.t.diff() != 10).cumsum()).size().max() * 10 / 60) if len(it) else 0
    s["weak_intake_sound"] = not sound.empty and (sound.db_delta < 0).any() and sound.log_stage.str.startswith("급수").any()
    # 회전 (LE)
    stuck = log[(log.stage == "세탁") & (log.rpm == 0) & (log.phase == "모터 구동 명령 중")]
    s["motor_stuck_s"] = len(stuck) * 10
    s["motor_hum"] = not sound.empty and sound.sound_stage.astype(str).str.startswith("정지").any()
    # 수위 (FE·PE)
    wash = log[log.stage == "세탁"]
    s["overfill"] = bool(len(wash)) and int(wash.water_level.max()) > 60
    s["overfill_max"] = int(wash.water_level.max()) if len(wash) else 0
    jumps = log.water_level.diff().abs()
    s["level_jumps"] = int((jumps > 25).sum())
    # 소음·진동 추세 (코드 없음)
    spin = log[(log.stage == "탈수") & (log.rpm > max_rpm * 0.6)]
    s["spin_vib_mean"] = float(spin.vibration_g.mean()) if len(spin) else 0.0
    s["noisy"] = not sound.empty and (sound.score >= 0.7).any()
    s["loud_clip"] = sound[sound.score >= 0.7].iloc[0].to_dict() if s["noisy"] else None
    trend = hist.spin_vibration_g if len(hist) else None
    s["trend"] = (float(trend.iloc[0]), float(trend.iloc[-1]), len(trend)) if trend is not None else (0, 0, 0)
    s["growth"] = (trend.iloc[-1] / trend.iloc[0] - 1) if trend is not None and trend.iloc[0] else 0.0
    # 상담·이력
    s["tried_hose"] = tried(case, "호스")
    s["tried_balance"] = tried(case, "세탁물", "균형", "고르게")
    s["tried_tap"] = tried(case, "수도", "꼭지", "급수", "밸브")
    s["tried_load"] = tried(case, "세탁물을 조금", "양")
    s["official"] = official_items(case)
    s["visits"] = previous_visits(case)
    s["replaced_before"] = {p for v in s["visits"] for p in v.get("parts_replaced", [])}
    return s
