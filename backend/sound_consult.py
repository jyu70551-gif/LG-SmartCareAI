"""UC2 소리 알림 상담을 상담 앱(UC1) 챗봇 안에서 이어가기 (하나의 챗봇).

흐름: 시뮬레이터/알림 → 상담 앱 `/?sound=<알림 ID>` → POST /api/cases/sound → 상담 상태 "sound_consult".
- 소리 진단 결과(상담 문맥 ctx, 소리 기록 sessions)는 소리 진단 서버(as_agent/sound_chat.py --serve, 8770)에서 받아
  Case.sound_alert 에 저장한다. 그다음 대화는 이 상담 앱이 처리하므로 진단 서버가 꺼져도 이어진다.
- 질문 답변은 as_agent/sound_chat.answer (OpenAI 8초 제한, 실패 시 규칙 답변)를 그대로 쓴다.
- "기사 방문 신청" → 상담 앱의 기존 A/S 흐름(service_requested → 희망 일정 → service_submitted)으로 넘어간다.
  기사 리포트(/tech/<상담번호>)는 tech_report 가 sound_alert.sessions 로 만든다.
- 고객 리포트는 UC2 쉬운 말 리포트(sound_chat.customer_report_html)를 쓴다.
"""

import json
import os
import re
import sys
from functools import lru_cache
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import urlopen

import tech_report
from agent import HAZARD
from case_store import now

SOUND_SERVER = os.environ.get("SMARTCARE_SOUND_URL", "http://127.0.0.1:8770")
ALERT_ID = re.compile(r"[A-Za-z0-9_-]{1,60}")
STATUS = "sound_consult"
MAX_TURNS = 3
CHECK_RESULT = {"persists": "계속됨", "resolved": "해결됨", "notified": "알림으로 안내함"}


@lru_cache(maxsize=1)
def sound_chat():
    """as_agent/sound_chat.py. tech_report._uc2 처럼 불러오는 동안만 `agent` 이름을 as_agent 쪽으로 돌려 둔다."""
    agent = tech_report._agent()
    saved = sys.modules.get("agent")
    sys.modules["agent"] = agent
    try:
        import sound_chat as module
    finally:
        if saved is not None:
            sys.modules["agent"] = saved
        else:
            sys.modules.pop("agent", None)
    return module


def fetch_alert(alert_id: str, timeout: float = 5) -> dict:
    """진단 서버에서 알림 1건의 상담 문맥을 받는다. {"ctx", "sessions", "device"}"""
    if not isinstance(alert_id, str) or not ALERT_ID.fullmatch(alert_id):
        raise ValueError("소리 알림 정보가 올바르지 않아요.")
    try:
        with urlopen(f"{SOUND_SERVER}/api/sound-context?id={quote(alert_id)}", timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (URLError, OSError, ValueError):
        raise ValueError("소리 알림 정보를 가져오지 못했어요. 소리 진단 서버(8770)가 켜져 있는지 확인해 주세요.") from None
    if not isinstance(data, dict) or not isinstance(data.get("ctx"), dict) or data["ctx"].get("entry") != "sound_alert":
        raise ValueError("소리 알림 정보가 올바르지 않아요.")
    return data


def start(agent, alert_id: str, alert: dict) -> str:
    """새 상담을 소리 알림 상담으로 시작한다. 첫 메시지(감지 내용)를 돌려준다."""
    ctx, case = alert["ctx"], agent.case
    tri = ctx["triage"]
    case.model = ctx.get("model")
    case.category = "washer"
    case.symptoms = list(ctx["symptoms"])
    case.report_details = dict(ctx["report_details"])
    for word, plain in CHECK_RESULT.items():  # 고객 확인 결과의 내부 값(persists 등)은 고객 화면에 쉬운 말로
        case.report_details["prior_actions"] = case.report_details.get("prior_actions", "").replace(f"→ {word}", f"→ {plain}")
    case.service_detail = " / ".join(ctx["symptoms"])
    case.status = STATUS
    case.sound_alert = {"alert_id": alert_id, "session_ids": list(ctx["sound_session_ids"]),
                        "device_id": ctx.get("device_id"), "level": tri["level"], "reason": tri["reason"],
                        "thinq": list(tri.get("thinq") or []), "demo_scenario": alert_id,
                        "sessions": alert.get("sessions") or [], "ctx": ctx}
    return agent.reply(ctx["opening"])


def choices(case) -> list[str]:
    return [q["q"] for q in case.sound_alert["ctx"]["suggested_questions"]]


def _history(case) -> list[dict]:
    """상담 기록의 고객 질문·답변 쌍 (최근 MAX_TURNS 개). sound_chat.answer 의 history 형식."""
    pairs, question = [], None
    for m in case.messages[1:]:
        if m.get("role") == "customer":
            question = m.get("text")
        elif question:
            pairs.append({"q": question, "a": m.get("text", "")})
            question = None
    return pairs[-MAX_TURNS:]


def handle(agent, text: str) -> str:
    """소리 알림 상담 중 고객 메시지 1개 처리."""
    case = agent.case
    ctx = case.sound_alert["ctx"]
    past = _history(case)
    case.add_message("customer", text)
    picked = next((q for q in ctx["suggested_questions"] if q["q"] == text), None)
    if picked and picked["intent"] == "service":
        case.status = "service_requested"
        case.service_consent_at = now()
        case.service_reason = "sound_alert_" + ctx["triage"]["level"]
        return agent.reply(picked["answer"] + "\n기사 방문을 희망하는 날짜와 시간을 선택해 주세요.")
    if not picked and HAZARD.search(text):
        # 타는 냄새·연기 같은 위험 신호는 상담 앱과 같이 사용 중지 안내 후 A/S 의사를 묻는다.
        case.symptoms.append(text)
        return agent.reply(agent.offer_service("safety_concern", "안전 점검이 필요한 증상입니다. 사용을 중지해 주세요."))
    if picked and picked["intent"] == "persists":
        case.sound_alert["persists_reported_at"] = now()
        if "확인했는데도 소리가 계속 남" not in case.symptoms:
            case.symptoms.append("확인했는데도 소리가 계속 남")
        return agent.reply(picked["answer"])
    return agent.reply(sound_chat().answer(ctx, text, past)["answer"])


def customer_page(case, origin: str) -> str:
    """고객 리포트 (UC2 쉬운 말 리포트). origin: 상담 앱 주소(http://127.0.0.1:8765).
    화면이 리포트를 blob 주소 새 탭으로 열기 때문에 녹음은 상담 앱 /tech/clips/ 의 전체 주소로 바꾼다(이 PC에서만 들림)."""
    ctx = dict(case.sound_alert["ctx"])
    if ctx.get("clip"):
        ctx["clip"] = origin + "/tech/clips/" + ctx["clip"].rsplit("/", 1)[-1]
    req = case.service_request
    res = None
    if req:
        res = {"booking_id": case.case_id[:8], "preferred_visit_at": req["preferred_visit_at"],
               "callback_phone": req.get("callback_phone") or ""}
    return sound_chat().customer_report_html(ctx, res)
