"""이전 방문 이력, 보증, 예상 비용 — 기사가 방문 전에 알아야 할 '이 고객의 사정'.

- 이력: 팀 저장소 Case.device_history (같은 기기의 이전 상담). 기사 시스템이 생기면
  visit_result(방문 결과)를 거기에 남긴다고 가정한다.
- 보증·비용: 시연용 가정값. 실제 보증 약관·부품가·기술료로 바꿔야 한다.
  DCX 분석에서 비용 신호가 22.9%로 가장 많았고(P3 비용 계산형) 방문 현장에서 비용 설명이 갈등 지점이라
  기사가 미리 범위를 알고 가게 한다.
"""
from datetime import date

PRICE = {  # 부품 코드: 원 (가정값)
    "DRAIN_FILTER": 8000, "DRAIN_PUMP": 45000, "DRAIN_HOSE": 12000, "DAMPER": 18000, "SPRING": 9000,
    "INLET_VALVE": 25000, "INLET_HOSE": 10000, "HALL_SENSOR": 15000, "MOTOR_STATOR": 160000,
    "CLUTCH": 70000, "BEARING_KIT": 60000, "OIL_SEAL": 15000,
    "PRESSURE_SENSOR": 20000, "AIR_HOSE": 5000, "MAIN_PCB": 90000,
}
LABOR = {  # 원인별 기술료 (가정값)
    "청소": 15000, "교체_간단": 25000, "교체_분해": 60000,
}
VISIT_FEE = 20000
CORE_PARTS = {"MOTOR_STATOR"}  # 핵심부품 장기 보증 (가정: 10년)
NOT_FOUND = ("이상 없음", "재현 안", "정상")


def warranty(purchase_date, today=None):
    if not purchase_date:
        return {"status": "확인 필요", "months": None, "note": "구매일 정보 없음 — 현장에서 제품 라벨·영수증 확인"}
    today = today or date.today()
    y, m, d = map(int, purchase_date.split("-"))
    months = (today.year - y) * 12 + today.month - m - (today.day < d)
    if months < 12:
        return {"status": "무상", "months": months, "note": "제품 보증 12개월 이내 (가정)"}
    if months < 120:
        return {"status": "유상 (핵심부품만 무상)", "months": months, "note": "핵심부품(모터) 10년 보증 가정"}
    return {"status": "유상", "months": months, "note": "보증 기간 경과"}


def _labor(cause, parts):
    if not parts:
        return LABOR["청소"]
    if any(p["code"] in ("BEARING_KIT", "MOTOR_STATOR", "CLUTCH") for p in parts):
        return LABOR["교체_분해"]
    return LABOR["교체_간단"]


def estimate(hypotheses, w):
    """원인 후보(신뢰도 낮음 제외)별 예상 비용. 고객 사전 안내용."""
    free = w["status"] == "무상"
    rows = []
    for h in hypotheses:
        if h["confidence"] == "낮음" and rows:
            continue
        parts = h["parts"]
        p_cost = sum(0 if (free or p["code"] in CORE_PARTS and w["status"].startswith("유상 (")) else PRICE[p["code"]] * p["qty"]
                     for p in parts)
        labor = 0 if free else _labor(h["cause"], parts)
        visit = 0 if free else VISIT_FEE
        rows.append({"cause": h["cause"], "parts": p_cost, "labor": labor, "visit": visit, "total": p_cost + labor + visit})
    if not rows:
        return {"rows": [], "range": None}
    tot = [r["total"] for r in rows]
    return {"rows": rows, "range": (min(tot), max(tot)), "free": free}


OUTCOME = {"fixed": "수리 완료", "parts_pending": "부품 대기 (재방문 예정)", "not_fixed": "수리 못 함",
           "no_fault": "이상 없음"}


def visit_text(v):
    """기사가 기록한 방문 결과(dict)를 한 줄로."""
    if not v:
        return None
    text = OUTCOME.get(v.get("outcome"), v.get("outcome") or "")
    if v.get("reproduced") == "no":
        text += " (현장 재현 안 됨)"
    if v.get("cause"):
        text += f" · 원인 {v['cause']}"
    if v.get("parts_replaced_names"):
        text += " · 교체 " + ", ".join(v["parts_replaced_names"])
    return text


def revisit(case):
    """같은 기기 이전 상담 요약과 경고. visit(기사 기록)가 있으면 그것을, 없으면 visit_result 문자열을 쓴다."""
    hist = case.get("device_history") or []
    flags, rows = [], []
    for h in hist:
        v = h.get("visit")
        rows.append({"date": (h.get("created_at") or "")[:10], "code": h.get("error_code"),
                     "symptoms": h.get("symptoms", []), "status": h.get("status"),
                     "visit_result": visit_text(v) or h.get("visit_result"), "visit": v})
    not_found = [r for r in rows if r["visit_result"] and any(w in r["visit_result"] for w in NOT_FOUND)]
    if not_found:
        flags.append(f"이전 방문 {len(not_found)}회에서 '{not_found[-1]['visit_result']}' 판정 → 이번에도 현장 재현이 안 될 수 있음. "
                     "녹음 클립과 로그 추세로 판단하고, 같은 판정을 반복하지 않도록 주의")
    fixed = [r for r in rows if r["visit"] and r["visit"].get("outcome") == "fixed"]
    if fixed:
        last = fixed[-1]
        names = ", ".join(last["visit"].get("parts_replaced_names") or []) or "부품 교체 없음"
        flags.append(f"{last['date']} 방문에서 수리 완료({names}) 후 재발 → 같은 부품을 다시 의심하기 전에 다른 원인부터 확인")
    pending = [r for r in rows if r["visit"] and r["visit"].get("outcome") == "parts_pending"]
    if pending:
        flags.append(f"{pending[-1]['date']} 방문에서 부품 대기로 끝남 → 이번 방문에 해당 부품 지참 확인")
    if len(rows) >= 1:
        flags.append(f"같은 기기 상담 {len(rows) + 1}번째 (재발)")
    return {"history": rows, "flags": flags}
