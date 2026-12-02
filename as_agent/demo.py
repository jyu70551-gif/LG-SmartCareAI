"""시나리오별 데모: 접수된 상담 JSON → 기사 방문 전 리포트 (out/*.json, out/*.html).

상담 JSON 형식은 팀 저장소 lgsmartcareai 의 Case (case_store.py) 필드를 따른다.
_demo_scenario, _noise_complaint, recording_consent 는 데모용 추가 필드.

실행: ../crawling/.venv/Scripts/python.exe demo.py [--no-cases] [시나리오 ...]
"""
import os
import sys

from agent import run, save

BACKEND = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend")


def official(model, code):
    """매뉴얼(데이터/세탁기 매뉴얼/manuals.zip)이 있으면 상담 앱 함수로 공식 매뉴얼 항목을 가져온다. 없으면 None."""
    try:
        sys.path.insert(0, BACKEND)
        from tech_report import official_for
        return official_for(model, code)
    except Exception:  # 매뉴얼·패키지가 없으면 공식 근거 없이 만든다
        return None

CASES = {
    "OE_drain": {
        "case_id": "demo-oe-0001", "purchase_date": "2026-06-01", "model": "F21WDU", "category": "washer", "error_code": "OE",
        "symptoms": ["헹굼 끝나고 탈수로 안 넘어가고 OE가 떠요", "통에 물이 그대로 차 있어요"],
        "actions": [{"instruction": "배수 호스를 내리세요.", "result": "unresolved"},
                    {"instruction": "배수 호스가 꺾이지 않게 바르게 놓으세요.", "result": "unresolved"}],
        "status": "service_submitted", "service_request": {"preferred_visit_at": "2026-11-26 14:00"},
    },
    "UE_unbalance": {
        "case_id": "demo-ue-0002", "purchase_date": "2024-01-15", "model": "F21WDU", "category": "washer", "error_code": "UE",
        "symptoms": ["탈수할 때 쿵쿵거리다가 UE가 떠요", "이불 빨래 아닌데도 그래요"],
        "actions": [{"instruction": "세탁물을 고르게 펴서 다시 탈수하세요.", "result": "unresolved"}],
        "status": "service_submitted", "service_request": {"preferred_visit_at": "2026-11-27 10:00"},
    },
    "IE_intake": {
        "case_id": "demo-ie-0003", "model": "T25OZ0", "category": "washer", "error_code": "IE",
        "symptoms": ["헹굼 때 물이 졸졸 들어오다 IE"],
        "actions": [{"instruction": "세탁기와 연결된 수도꼭지를 여세요.", "result": "unresolved"}],
        "status": "service_submitted", "service_request": {"preferred_visit_at": "2026-11-26 18:00"},
    },
    "LE_motor": {
        "case_id": "demo-le-0004", "purchase_date": "2019-05-20", "model": "F21WDU", "category": "washer", "error_code": "LE",
        "symptoms": ["빨래 중간에 통이 안 돌고 웅 소리만 나요"], "actions": [],
        "status": "service_submitted", "service_request": {"preferred_visit_at": "2026-11-26 09:00"},
    },
    "bearing_noise": {
        "case_id": "demo-brg-0005", "purchase_date": "2022-03-10", "model": "F21WDU", "category": "washer", "error_code": None,
        "symptoms": ["탈수할 때 비행기 소리처럼 우웅 하는 소리가 점점 커져요",
                     "작년에 기사님 왔을 땐 정상이라고 했어요"],
        "actions": [], "_noise_complaint": {"stage": "탈수"},
        "device_history": [{"case_id": "demo-brg-prev", "created_at": "2025-12-04T10:12:00+09:00", "error_code": None,
                            "symptoms": ["탈수할 때 우웅 소리가 나요"], "status": "service_submitted",
                            "visit_result": "이상 없음 (현장 재현 안 됨)"}],
        "status": "service_submitted", "service_request": {"preferred_visit_at": "2026-11-28 13:00"},
    },
    "FE_overflow": {
        "case_id": "demo-fe-0007", "purchase_date": "2023-04-11", "model": "F21WDU", "category": "washer", "error_code": "FE",
        "symptoms": ["세탁 중에 물이 계속 차오르다가 FE가 떠요"], "actions": [],
        "status": "service_submitted", "service_request": {"preferred_visit_at": "2026-12-03 10:00"},
    },
    "PE_sensor": {
        "case_id": "demo-pe-0008", "purchase_date": "2021-09-30", "model": "F21WDU", "category": "washer", "error_code": "PE",
        "symptoms": ["물 받다가 바로 PE가 떠요"], "actions": [],
        "device_history": [{"case_id": "demo-pe-prev", "created_at": "2026-10-02T15:20:00+09:00", "error_code": "PE",
                            "symptoms": ["물 받다가 PE"], "status": "service_submitted",
                            "visit": {"outcome": "fixed", "cause": "수위센서(압력센서) 불량", "cause_id": "level_sensor",
                                      "parts_replaced": ["PRESSURE_SENSOR"], "parts_replaced_names": ["수위센서(압력센서)"],
                                      "reproduced": "yes", "recorded_at": "2026-10-02T16:40:00+09:00"}}],
        "status": "service_submitted", "service_request": {"preferred_visit_at": "2026-12-03 15:00"},
    },
    "normal": {
        "case_id": "demo-nrm-0006", "purchase_date": "2025-08-02", "model": "F21WDU", "category": "washer", "error_code": None,
        "symptoms": ["탈수할 때 소리가 좀 큰 것 같아요"], "actions": [], "_noise_complaint": {"stage": "탈수"},
        "status": "service_submitted", "service_request": {"preferred_visit_at": "2026-11-29 11:00"},
    },
}

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    with_cases = "--no-cases" not in sys.argv
    for sc in args or CASES:
        case = {**CASES[sc], "_demo_scenario": sc, "recording_consent": True}
        case["official"] = official(case["model"], case.get("error_code"))
        rep = run(case, with_cases=with_cases)
        save(rep, f"report_{sc}")
        s = rep["summary"]
        parts = ", ".join(p["name"] + ("" if p["stock_ok"] else "(재고부족)") for p in rep["parts_to_bring"]) or "-"
        print(f"[{sc}] 긴급도 {s['urgency']} | 1순위 {s['top_cause']} ({s['top_confidence']}) | "
              f"부품 {parts} | 클립 {len(rep['sound_clips'])}개")
