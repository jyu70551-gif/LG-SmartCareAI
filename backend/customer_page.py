"""UC1 고객 리포트 페이지: 상담이 끝난 고객이 한 번에 이해하도록 쉬운 말로 정리한 독립 페이지.

reports.customer_report(case) 의 값을 그대로 쓰되, 고객에게 필요 없는 것은 빼고 말을 바꾼다.
- 넣지 않는 것: 설명서 문서 번호·쪽, 긴 상담 번호(UUID), 내부 상태 이름(미시도·건너뜀·증상 수정으로 중단),
  부품·재고·비용, 기사용 원인 점수.
- UC2 소리 감지 고객 리포트(as_agent/sound_chat.py customer_report_html)와 같은 모양이다.
"""

import html
from datetime import datetime, timedelta, timezone

from manual_search import ALERT_SUMMARIES

KST = timezone(timedelta(hours=9))
WEEKDAY = "월화수목금토일"
HEADLINES = {
    "resolved": ("lo", "직접 해결하셨어요", "안내에 따라 해 본 방법으로 문제가 해결됐어요."),
    "service_submitted": ("hi", "기사 방문을 요청하셨어요", "직접 해 본 방법으로 해결되지 않아 기사님 방문을 요청했어요."),
    "service_declined": ("mid", "상담을 마쳤어요", "방문 요청 없이 상담을 마쳤어요. 증상이 계속되면 언제든 다시 상담해 주세요."),
}
ACTION_RESULT = {"resolved": "해결됐어요", "unresolved": "해결되지 않았어요", "pending": "결과를 아직 확인하지 않았어요",
                 "not_attempted": "해 보지 않았어요"}  # skipped·superseded(증상을 고치기 전 조치)는 고객 리포트에서 뺀다


def _when(value):
    if not value:
        return None
    try:
        t = datetime.fromisoformat(value)
    except ValueError:
        return None
    if t.tzinfo:
        t = t.astimezone(KST)
    ampm = "오전" if t.hour < 12 else "오후"
    return f"{t.month}월 {t.day}일({WEEKDAY[t.weekday()]}) {ampm} {t.hour % 12 or 12}:{t.minute:02d}"


def _code_meaning(code):
    """에러코드 → 쉬운 뜻 (상담 앱 매뉴얼 요약). '~코드입니다/~표시됩니다' 말투를 고객 말투로."""
    text = ALERT_SUMMARIES.get((code or "").upper(), (None,))[0]
    if not text or "서비스센터" in text:
        return None
    return (text.replace("확인하는 코드입니다.", "나타나는 표시예요.").replace("표시됩니다.", "나타나요.")
            .replace("오류입니다.", "문제예요.").replace("알림입니다.", "알림이에요.").replace("표시입니다.", "표시예요.")
            .replace("수 있습니다.", "수 있어요.").replace("합니다.", "해요."))


def render(report: dict) -> str:
    """report: reports.customer_report(case) 결과."""
    e = lambda x: html.escape(str(x))
    tone, head, sub = HEADLINES.get(report.get("status"), ("mid", "상담 내용", ""))
    sec = []
    problem = []
    code = report.get("display_label") or report.get("error_code")
    if code:
        meaning = _code_meaning(report.get("error_code"))
        problem.append(f"세탁기 화면에 '{code}' 표시가 나왔어요." + (f" {meaning}" if meaning else ""))
    if report.get("symptom"):
        problem.append(f"알려 주신 증상: {report['symptom']}")
    when = " · ".join(x for x in (report.get("cycle_stage") and f"{report['cycle_stage']} 중", report.get("frequency"),
                                  report.get("first_observed") and f"처음 생긴 때 {report['first_observed']}") if x)
    if when:
        problem.append(when)
    sec.append("<section><h2>어떤 문제였나요</h2>" + "".join(f"<p>{e(x)}</p>" for x in problem or ["기록된 증상이 없어요."]) + "</section>")
    a = report.get("assessment") or {}
    if a.get("title"):
        sec.append(f"<section><h2>이런 이유일 수 있어요</h2><p><b>{e(a['title'])}</b></p><p>{e(a.get('explanation', ''))}</p>"
                   + (f"<p class='soft'><a href='{e(a['source_url'])}' target='_blank' rel='noopener noreferrer'>LG전자 공식 안내 보기</a></p>"
                      if a.get("source_url") else "")
                   + "<p class='soft'>참고용 안내예요. 정확한 원인은 직접 확인하거나 기사님이 점검해야 알 수 있어요.</p></section>")
    checks = report.get("confirmed_checks") or []
    actions = [x for x in report.get("actions") or [] if not x.get("previous") and x.get("result") in ACTION_RESULT]
    if checks or actions:
        sec.append("<section><h2>함께 확인하고 해 본 것</h2><ul>"
                   + "".join(f"<li>{e(q.rstrip('?') + '?')} → 네</li>" for q in checks)
                   + "".join(f"<li>{e(x['description'])} <span class='res {e(x['result'])}'>{e(ACTION_RESULT[x['result']])}</span></li>"
                             for x in actions) + "</ul></section>")
    if report.get("status") == "service_submitted":
        rows = [("접수 번호", (report.get("case_id") or "")[:8]), ("방문 희망", _when(report.get("preferred_visit_at")) or "센터와 통화로 정해요"),
                ("접수한 때", _when(report.get("submitted_at")))]
        sec.append("<section class='booked'><h2>방문 요청이 접수됐어요</h2><table>"
                   + "".join(f"<tr><th>{e(k)}</th><td>{e(v)}</td></tr>" for k, v in rows if v) + "</table>"
                   "<p>담당 기사님이 배정되면 전화로 방문 일정을 확인해 드려요. 기사님은 이번 상담 내용을 미리 보고 방문해서, "
                   "같은 설명을 다시 하지 않으셔도 돼요.</p></section>")
    elif report.get("status") == "resolved":
        sec.append("<section><h2>다음에 같은 문제가 생기면</h2><p>오늘 해 본 방법을 먼저 해 보세요. 그래도 같은 표시나 증상이 다시 나오면 "
                   "상담을 다시 열어 주세요. 오늘 기록을 이어서 볼 수 있어요.</p></section>")
    else:
        sec.append("<section><h2>증상이 계속되면</h2><p>상담을 다시 열어 기사 방문을 요청할 수 있어요. 오늘 기록을 이어서 볼 수 있어요.</p></section>")
    product = report.get("model") or report.get("washer_type")
    return ("<!doctype html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>세탁기 상담 리포트</title><style>"
            "body{margin:0;background:#eef1f5;font-family:Pretendard,'Malgun Gothic',system-ui,sans-serif;color:#111827}"
            ".card{max-width:520px;margin:28px auto;background:#fff;border-radius:20px;padding:24px 26px 18px;box-shadow:0 6px 24px rgba(0,0,0,.07)}"
            ".brand{color:#a50034;font-weight:800;font-size:13px}h1{font-size:21px;margin:4px 0 4px}"
            ".verdict{border-radius:14px;padding:14px 16px;margin:12px 0 6px}.verdict b{display:block;font-size:17px;margin-bottom:3px}"
            ".verdict.hi{background:#fdecef;color:#7a0026}.verdict.mid{background:#fff6e5;color:#7a4a00}.verdict.lo{background:#eaf6ee;color:#14532d}"
            "section{border-top:1px solid #f0f1f4;padding:14px 0 4px}section h2{font-size:15px;margin:0 0 8px}"
            "p,li{font-size:14.5px;line-height:1.65;margin:0 0 6px}ul{padding-left:20px;margin:0 0 6px}.soft{color:#6b7280;font-size:13px}"
            ".soft a{color:#a50034;font-weight:700}.res{font-size:12.5px;font-weight:700;color:#6b7280;margin-left:4px}"
            ".res.resolved{color:#15803d}.res.unresolved{color:#b42318}"
            "table{border-collapse:collapse;font-size:14.5px;margin-bottom:8px}th{text-align:left;color:#6b7280;font-weight:600;padding:4px 18px 4px 0}"
            ".booked{background:#f6f8ff;border-radius:14px;padding:14px 16px;border:0;margin-top:8px}"
            "footer{color:#9ca3af;font-size:12px;line-height:1.6;margin-top:12px}</style></head><body><div class='card'>"
            "<div class='brand'>LG ThinQ</div><h1>우리 집 세탁기 상담 리포트</h1>"
            + (f"<p class='soft'>제품 {e(product)}</p>" if product else "")
            + f"<div class='verdict {tone}'><b>{e(head)}</b>{e(sub)}</div>" + "".join(sec)
            + "<footer>이 리포트는 상담 내용을 AI가 정리한 거예요. 고장 여부는 기사님이 직접 보고 확인해요.</footer></div></body></html>")
