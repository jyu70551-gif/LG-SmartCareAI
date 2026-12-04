"""소리 알림 챗봇의 방문 예약 요청 → 상담 앱 A/S 접수 (시안).

소리 감지 알림을 누르고 들어온 고객이 챗봇에서 방문 예약을 요청하면, 상담 앱과 같은 상담 기록(Case)을
"A/S 접수 완료(service_submitted)" 상태로 만든다. 희망 일정 형식(service_request)은 상담 앱의
희망 일정 제출(web_app.submit_schedule)과 같다. 그래서 기사는 같은 주소(/tech/<상담번호>)에서 리포트를 본다.

- 소리 기록은 Case.sound_alert 에 둔다: sound_alert 세션 ID, ThinQ 기기 ID, 교차 확인 판정.
  시연에서는 as_agent 시나리오 이름(demo_scenario)으로 소리 기록을 다시 읽는다. 시뮬레이터 실시간 진단은
  시나리오에 없으므로 소리 기록(sessions)을 함께 남긴다.
  실서비스라면 smartcare_server API(GET /api/sessions/{id})로 읽는다.
- 상담 앱 화면에서 고객이 이 상담을 이어서 보는 기능은 아직 없다(browser_id 없음).
"""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from case_store import Case, JsonCaseStore, now

KST = timezone(timedelta(hours=9), name="KST")
LEVELS = {"corroborated", "persists", "thinq_error", "sound_only"}


def create_case(store: JsonCaseStore, ctx: dict, request: dict, scenario: str, sessions: list | None = None) -> Case:
    """ctx: as_agent sound_chat.chat_context() 결과. request: sound_chat.booking_request() 결과(검증 끝난 값).
    sessions: 시뮬레이터 실시간 진단처럼 시나리오로 다시 읽을 수 없는 소리 기록(세션 응답 형식). 있으면 함께 남긴다."""
    if ctx.get("entry") != "sound_alert" or ctx.get("triage", {}).get("level") not in LEVELS:
        raise ValueError("소리 감지 상담 정보가 올바르지 않아요.")
    preferred = datetime.fromisoformat(request["preferred_visit_at"]).replace(tzinfo=KST)
    if preferred <= datetime.now(KST):
        raise ValueError("현재 시각 이후의 방문 일정을 선택해 주세요.")
    tri = ctx["triage"]
    stamp = now()
    case = Case(
        model=ctx.get("model"), category="washer",
        symptoms=list(ctx["symptoms"]),
        report_details=dict(ctx["report_details"]),
        service_detail=" / ".join(ctx["symptoms"]),
        service_reason="sound_alert_" + tri["level"],
        service_consent_at=stamp,
        status="service_submitted",
        sound_alert={"session_ids": list(ctx["sound_session_ids"]), "device_id": ctx.get("device_id"),
                     "level": tri["level"], "reason": tri["reason"], "thinq": list(tri.get("thinq") or []),
                     "demo_scenario": scenario, **({"sessions": sessions} if sessions else {})},
    )
    case.service_request = {
        "request_id": str(uuid4()), "preferred_visit_at": preferred.isoformat(timespec="minutes"),
        "callback_phone": request.get("callback_phone"), "submitted_at": stamp,
        "dispatch_status": "pending_integration", "channel": "sound_alert_chat",
    }
    case.add_message("assistant", ctx["opening"])
    case.add_message("user", "기사 방문 예약 요청")
    case.add_message("assistant", "방문 예약 요청을 접수했어요. 센터에서 일정을 확인해 연락드려요.")
    store.save(case)
    return case
