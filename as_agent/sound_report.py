"""UC2 기사 리포트 (시안): 소리 감지 기록(smartcare_server) → 기사 방문 전 리포트.

입력은 smartcare_server(조용민·박소형 님) 의 `GET /api/sessions/{id}` 응답(JSON)과 기기 정보(모델·구매일)다.
smartcare_server 는 "무슨 소리가, 언제, 몇 번 났는지"(이벤트음 CRNN)와 "평소 정상 범위를 벗어났는지"
(정상 범위 이탈 판정, becken k-NN)를 기록한다. 여기서는 그 기록을
원인 후보·지참 부품·현장 점검 순서로 바꿔 UC1 과 같은 형식(technician_previsit_report/3)으로 낸다.
화면은 UC1 의 agent.to_html 을 그대로 쓴다. 나중에 오케스트레이터가 두 리포트를 합친다.

- 기기 연결 키(device_id)가 아직 없어서 기기 정보는 따로 받는다 (docs/geonwoong-lee/04_device_key.md).
- 이름 없는 이상(k-NN 경보만 있고 이벤트음 없음)은 "평소와 다른 세탁기 소리"(knn_anomaly) 묶음으로 다룬다.
  서버의 반복 판정(최근 세탁 3번 중 2번, notifications.kind = repeat)은 "계속됨"으로 본다.
- 원인 후보·가중치·부품 대응은 시연용 가정값이다. 고객 안내 문구의 근거는 smartcare_server 의
  docs/lg_noise_guidance.json (LG 일반세탁기 소음 안내)이다.

실행: python sound_report.py [시나리오 ...]  → out/report_uc2_<시나리오>.html
"""
import json
import os
import shutil
import sys

import service_info
from agent import OUT, _timeline, save
from diagnose import _part

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "uc2")
# smartcare_server 의 녹음 구간 파일(data/event_audio/<clip_id>.wav)이 있으면 리포트에서 재생한다.
# 환경변수 → 저장소 smartcare_server/data/event_audio → 예전 ZIP 실행 폴더 순서로 찾는다.
AUDIO_DIR = os.environ.get("SMARTCARE_SOUND_AUDIO") or next(
    (d for d in (os.path.join(os.path.dirname(HERE), "smartcare_server", "data", "event_audio"),
                 os.path.expanduser("~/Downloads/LG_SmartCareAI/LG_SmartCareAI/data/event_audio")) if os.path.isdir(d)),
    os.path.join(os.path.dirname(HERE), "smartcare_server", "data", "event_audio"))

NAMES = {"coin_hits": "금속 충돌음", "unbalance_knock": "쏠림 충격음", "rattle_buzz": "덜덜 떨림음",
         "snag_squeal": "끽끽 마찰음", "inlet_hiss": "급수 물소리", "bearing_wear": "평소와 다른 회전음",
         "knn_anomaly": "평소와 다른 세탁기 소리"}
KNN = "knn_anomaly"  # 정상 범위 이탈 판정(k-NN): 소리 이름 없이 "평소 정상 소리와 다름"
STAGES = {"unknown": "미확인", "soak": "불림", "inlet": "급수", "wash": "세탁", "spin": "탈수", "ended": "종료"}
GUIDE_URL = "https://www.lge.co.kr/support/solutions-20153555369746"


def H(id, cause, prior, parts=(), evidence=(), visit=True):
    """원인 후보. evidence: (조건, 가중치, 문장). visit=False 면 출장 없이 고객 조치로 끝날 수 있는 원인."""
    return {"id": id, "cause": cause, "prior": prior, "parts": parts, "evidence": evidence, "visit": visit}


def T(check, found, then, other, hyp=None):
    return {"check": check, "found": found, "then": then, "else": other, "hyp": hyp}


REPEAT = lambda g: g["repeat_count"] >= 3
SPIN = lambda g: "spin" in g["stage_keys"]
MANY_WASH = lambda g: g["sessions"] >= 2
NEW = lambda g: g["purchase_months"] is not None and g["purchase_months"] <= 3
PERSISTS = lambda g: g["persists"]
PERSIST_TEXT = lambda g: ("최근 세탁 3번 중 2번 이상 반복 감지 (서버 반복 판정)" if g["persists_by"] == "repeat"
                          else "고객이 확인했는데도 계속됨")

# 소리 종류별 규칙 표 (가정값). 점수 = prior + 맞는 근거의 가중치 합.
RULES = {
    "coin_hits": {
        "hypotheses": [
            H("foreign_metal", "드럼과 세탁통 사이에 동전이나 금속 조각이 낀 경우", 0.45, parts=[("DRAIN_FILTER", "이물질로 필터가 손상됐으면 교체", 1)],
              evidence=[(REPEAT, 0.15, lambda g: f"한 세탁에서 {g['repeat_count']}회 반복 — 회전마다 부딪히는 패턴"),
                        (MANY_WASH, 0.2, lambda g: f"세탁 {g['sessions']}회에 걸쳐 감지 — 세탁물을 바꿔도 남아 있는 이물 가능성"),
                        (PERSISTS, 0.2, "고객이 세탁물을 확인했는데도 계속됨")]),
            H("laundry_metal", "세탁물의 지퍼·단추가 드럼에 닿음 (정상 범위)", 0.4, visit=False,
              evidence=[(lambda g: g["sessions"] == 1, 0.1, "이번 세탁 1회에서만 감지"),
                        (PERSISTS, -0.3, "고객이 세탁물을 정리했는데도 계속됨"),
                        (MANY_WASH, -0.2, "여러 세탁에 걸쳐 감지됨")]),
            H("drum_damage", "드럼 리프터·드럼 손상", 0.1, parts=[]),
        ],
        "tree": [T("배수 필터에 동전이나 금속 조각이 있는지 확인", "이물질이 있음", "꺼낸 뒤 시운전", "다음 점검으로", "foreign_metal"),
                 T("빈 드럼을 손으로 돌려 긁히거나 걸리는 소리가 나는지 확인", "긁히거나 걸리는 소리가 남", "드럼과 세탁통 사이를 확인하고 이물질 제거", "다음 점검으로", "foreign_metal"),
                 T("드럼 리프터와 드럼 표면에 깨지거나 찍힌 곳이 있는지 확인", "리프터가 깨지거나 찍힘", "리프터 교체", "지퍼나 단추가 달린 옷의 세탁 방법을 고객에게 안내", "drum_damage")],
    },
    "unbalance_knock": {
        "hypotheses": [
            H("load_unbalance", "이불이나 빨랫감이 한쪽으로 몰린 경우", 0.5, visit=False,
              evidence=[(lambda g: g["sessions"] == 1, 0.1, "이번 세탁 1회에서만 감지"),
                        (PERSISTS, -0.3, "고객이 세탁물을 고르게 정리했는데도 계속됨")]),
            H("level", "설치 수평 불량", 0.25, evidence=[(NEW, 0.2, "구매 3개월 이내 — 설치 상태 확인 필요")]),
            H("damper", "댐퍼·서스펜션 스프링 마모", 0.2, parts=[("DAMPER", "흔들림이 크면 교체", 2), ("SPRING", "늘어났으면 교체", 1)],
              evidence=[(SPIN, 0.1, "탈수 단계에서 감지"), (MANY_WASH, 0.2, lambda g: f"세탁 {g['sessions']}회에 걸쳐 반복"),
                        (PERSISTS, 0.2, "세탁물을 정리해도 계속됨")]),
        ],
        "tree": [T("세탁물 2kg 넣고 탈수 단독 코스로 흔들림 확인", "통이 크게 흔들리며 부딪힘", "다음 단계에서 원인 확인", "고객에게 세탁물 정리 안내 후 종료", "load_unbalance"),
                 T("수평계로 본체 수평·다리 고정 확인", "기울어짐·다리 풀림", "수평 조정", "다음 단계", "level"),
                 T("통을 눌러 댐퍼·스프링 복원 확인", "힘없이 내려가거나 소리 남", "댐퍼·스프링 교체", "종료 판단", "damper")],
    },
    "rattle_buzz": {
        "hypotheses": [
            H("contact", "호스·전원선·주변 물건이 본체에 닿음", 0.45, visit=False),
            H("level", "설치 수평 불량", 0.3, evidence=[(PERSISTS, 0.15, "주변을 정리했는데도 계속됨")]),
            H("transit_bolt", "운송용 고정볼트 미제거", 0.1, evidence=[(NEW, 0.35, "구매 3개월 이내")]),
        ],
        "tree": [T("본체 뒤·옆 호스·전원선·주변 물건 확인", "본체에 닿음", "정리 후 시운전", "다음 단계", "contact"),
                 T("뒷면 운송용 볼트 확인", "볼트 남아 있음", "제거 후 시운전", "다음 단계", "transit_bolt"),
                 T("수평계로 본체 수평 확인", "기울어짐", "수평 조정", "종료 판단", "level")],
    },
    "snag_squeal": {
        "hypotheses": [
            H("snag", "드럼 구멍·세탁판에 이물(와이어 등) 걸림", 0.55, evidence=[(PERSISTS, 0.15, "세탁물을 꺼내 확인했는데도 계속됨")]),
            H("gasket", "도어 고무패킹 마찰", 0.2),
        ],
        "tree": [T("드럼 구멍·리프터 사이 이물 확인", "와이어·핀 걸림", "제거", "다음 단계", "snag"),
                 T("도어 고무패킹 접촉·손상 확인", "마찰 자국·찢어짐", "패킹 교체", "종료 판단", "gasket")],
    },
    "inlet_hiss": {
        "hypotheses": [
            H("pressure", "급수 수압이 높음", 0.4, visit=False),
            H("inlet_filter", "급수필터 이물·호스 굽힘", 0.35, parts=[("INLET_HOSE", "손상 시 교체", 1)]),
            H("inlet_valve", "급수밸브 이상", 0.15, parts=[("INLET_VALVE", "소리가 계속되면 교체", 1)],
              evidence=[(PERSISTS, 0.25, "수압을 낮추고 필터를 확인해도 계속됨")]),
        ],
        "tree": [T("수도꼭지를 조금 잠가 수압 낮춘 뒤 급수", "소리 줄어듦", "수압 조절 안내 후 종료", "다음 단계", "pressure"),
                 T("급수호스 굽힘·급수필터 이물 확인", "이물·굽힘", "청소·호스 교체", "다음 단계", "inlet_filter"),
                 T("급수밸브 작동음·누수 확인", "밸브 떨림·누수", "급수밸브 교체", "종료 판단", "inlet_valve")],
    },
    "bearing_wear": {
        "hypotheses": [
            H("bearing", "드럼 베어링 마모", 0.4, parts=[("BEARING_KIT", "회전음 확인 시 교체", 1), ("OIL_SEAL", "베어링과 함께 교체", 1)],
              evidence=[(SPIN, 0.15, "탈수(고속 회전) 단계에서 감지"), (MANY_WASH, 0.2, lambda g: f"세탁 {g['sessions']}회에 걸쳐 반복")]),
            H("load_unbalance", "세탁물 편중", 0.2, visit=False, evidence=[(MANY_WASH, -0.1, "여러 세탁에서 반복됨")]),
        ],
        "tree": [T("빈 드럼을 손으로 돌려 덜컹·갈리는 소리 확인", "갈림·유격 있음", "베어링·오일씰 교체", "다음 단계", "bearing"),
                 T("세탁물 넣고 탈수 단독 코스로 재현", "고속에서 우웅 소리 커짐", "베어링 교체", "녹음 클립으로 판단, 영상 상담 병행", "bearing")],
    },
    # 이름 없는 이상: 소리 종류를 모르니 진동·회전 계통을 넓게 본다 (가정값).
    KNN: {
        "hypotheses": [
            H("load_unbalance", "세탁물 편중 (이불·한쪽 쏠림)", 0.35, visit=False,
              evidence=[(lambda g: g["sessions"] == 1 and not g["persists"], 0.1, "이번 세탁 1회에서만 평소와 다름"),
                        (PERSISTS, -0.2, PERSIST_TEXT)]),
            H("contact", "호스·전원선·주변 물건이 본체에 닿음", 0.25, visit=False, evidence=[(PERSISTS, -0.1, PERSIST_TEXT)]),
            H("damper", "댐퍼·서스펜션 스프링 마모", 0.2, parts=[("DAMPER", "흔들림이 크면 교체", 2), ("SPRING", "늘어났으면 교체", 1)],
              evidence=[(MANY_WASH, 0.15, lambda g: f"세탁 {g['sessions']}회에 걸쳐 평소와 다름"), (PERSISTS, 0.15, PERSIST_TEXT)]),
            H("bearing", "드럼 베어링 마모", 0.2, parts=[("BEARING_KIT", "회전음 확인 시 교체", 1), ("OIL_SEAL", "베어링과 함께 교체", 1)],
              evidence=[(MANY_WASH, 0.15, lambda g: f"세탁 {g['sessions']}회에 걸쳐 평소와 다름"), (PERSISTS, 0.1, PERSIST_TEXT)]),
        ],
        "tree": [T("세탁물 2kg 넣고 탈수 단독 코스로 흔들림·소리 확인", "통이 크게 흔들리며 부딪힘", "다음 단계에서 원인 확인", "고객에게 세탁물 정리 안내", "load_unbalance"),
                 T("본체 뒤·옆 호스·전원선·주변 물건 확인", "본체에 닿음", "정리 후 시운전", "다음 단계", "contact"),
                 T("통을 눌러 댐퍼·스프링 복원 확인", "힘없이 내려가거나 소리 남", "댐퍼·스프링 교체", "다음 단계", "damper"),
                 T("빈 드럼을 손으로 돌려 덜컹·갈리는 소리 확인", "갈림·유격 있음", "베어링·오일씰 교체", "종료 판단", "bearing")],
    },
}
# LG 안내(lg_noise_guidance.json)에서 고객에게 이미 안내한 조치. 같은 안내 반복을 막는 데 쓴다.
CUSTOMER_ACTION = {
    "coin_hits": "일시정지 후 세탁물을 꺼내 통 안의 이물 확인", "unbalance_knock": "세탁물을 고르게 정리, 이불은 한 장씩",
    "rattle_buzz": "본체에 닿는 호스·물건 정리, 수평 확인", "snag_squeal": "세탁물을 꺼내 걸린 이물 확인",
    "inlet_hiss": "수압을 낮추고 급수호스·필터 확인", "bearing_wear": "소리가 크면 LG전자 점검 문의",
    KNN: "세탁물 쏠림·본체에 닿은 물건 확인, 반복되면 점검",  # smartcare_server anomaly 알림 문구
}
RESULT_OF = {"resolved": "resolved", "persists": "unresolved", "not_checked": "not_done", "unknown": "unknown"}


def _val(x, g):
    return x(g) if callable(x) else x


def _anomaly(s):
    """세탁 1회의 정상 범위 이탈 판정(k-NN) → {alarm_count, first_s, repeat} 또는 None(경보 없음).
    support_summary.facts.anomaly 가 없으면 세션의 anomaly_summary, 알림 종류(anomaly·combined·repeat)를 본다."""
    a = ((s.get("support_summary") or {}).get("facts") or {}).get("anomaly")
    raw = s["session"].get("anomaly_summary")
    if a is None and raw:
        a = {"level": raw.get("level"), "alarm_count": len(raw.get("alarms") or []),
             "first_alarm_audio_s": (raw.get("alarms") or [{}])[0].get("start_sec")}
    a = a or {}
    kinds = {n.get("kind") for n in s.get("notifications") or []}
    repeat = "반복" in (a.get("level") or "") or "repeat" in kinds
    count = a.get("alarm_count") or 0
    if not (count or repeat or kinds & {"anomaly", "combined"}):
        return None
    return {"alarm_count": max(count, 1), "first_s": a.get("first_alarm_audio_s"), "repeat": repeat}


def _group(label, sound=None):
    return {"label": label, "sound": sound or NAMES.get(label, label), "repeat_count": 0, "sessions": 0,
            "stage_keys": set(), "stage_conf": [], "clips": [], "checks": [], "repeat_washes": False}


def groups(sessions, device):
    """세탁 기록 여러 개 → 소리 종류별 묶음. smartcare_server 의 support_summary.facts 를 그대로 쓰고,
    정상 범위 이탈 경보는 knn_anomaly 묶음으로 더한다. 이름 있는 소리가 앞에 온다."""
    out = {}
    for s in sessions:
        facts = (s.get("support_summary") or {}).get("facts") or {"groups": []}
        checks = s.get("customer_checks") or []
        for f in facts["groups"]:
            g = out.setdefault(f["label"], _group(f["label"], f.get("sound")))
            g["repeat_count"] += f["repeat_count"]
            g["sessions"] += 1
            for st in f["stages"]:
                g["stage_keys"].add(st["stage"])
                if st.get("confidence") is not None:
                    g["stage_conf"].append(st["confidence"])
            for c in f["representative_clips"]:
                g["clips"].append({**c, "session_id": s["session"]["id"], "label": f["label"], "stage": f["stages"][0]["stage"] if f["stages"] else "unknown",
                                   "confidence": f["stages"][0].get("confidence") if f["stages"] else None})
        an = _anomaly(s)
        if an:
            g = out.setdefault(KNN, _group(KNN))
            g["repeat_count"] += an["alarm_count"]
            g["sessions"] += 1
            g["repeat_washes"] = g["repeat_washes"] or an["repeat"]
        for c in checks:
            for g in out.values():
                g["checks"].append(c)
    months = service_info.warranty(device.get("purchase_date"))["months"]
    for g in out.values():
        g["purchase_months"] = months
        checked = any(c.get("result") == "persists" for c in g["checks"])
        g["persists"] = checked or g["repeat_washes"]
        g["persists_by"] = "check" if checked else "repeat" if g["repeat_washes"] else None
    return sorted(out.values(), key=lambda g: (g["label"] == KNN, -g["repeat_count"] * g["sessions"]))


def heard(g):
    """근거 문장: 무슨 소리가 몇 번, 어느 단계에서."""
    if g["label"] == KNN:
        return f"{g['sound']} — 정상 범위 이탈 경보 {g['repeat_count']}회 (단계 구분 없이 판정, 세탁 {g['sessions']}회)"
    stage = ", ".join(STAGES.get(k, k) for k in sorted(g["stage_keys"])) or "미확인"
    return f"{g['sound']} {g['repeat_count']}회 감지 ({stage} 단계, 세탁 {g['sessions']}회)"


def _hypotheses(gs, boost=None):
    """boost: {hyp_id: [(가중치, 근거 문장)]} — 같은 세탁의 ThinQ 신호 (crosscheck.supports)."""
    boost = boost or {}
    hyps = {}
    for g in gs:
        for rule in RULES.get(g["label"], {"hypotheses": []})["hypotheses"]:
            score, ev, against = rule["prior"], [], []
            ev.append({"src": "소리", "text": heard(g), "w": 0})
            for cond, w, text in rule["evidence"]:
                if cond(g):
                    (against if w < 0 else ev).append({"src": "소리" if "감지" in _val(text, g) else "상담", "text": _val(text, g), "w": w})
                    score += w
            for w, text in boost.get(rule["id"], []):
                (against if w < 0 else ev).append({"src": "로그", "text": text if w >= 0 else f"{text} — 이 원인과 맞지 않음", "w": w})
                score += w
            score = round(min(max(score, 0.02), 0.95), 2)
            key = rule["id"]
            if key in hyps and hyps[key]["score"] >= score:
                continue
            hyps[key] = {"id": key, "cause": rule["cause"], "score": score, "basis": "정비 지식(가정)", "official_refs": [],
                         "evidence": [e["text"] for e in ev] + [f"반대 근거: {e['text']}" for e in against],
                         "evidence_detail": ev, "against": against, "parts": [_part(*p) for p in rule["parts"]],
                         "visit_needed": rule["visit"], "label": g["label"]}
    out = sorted(hyps.values(), key=lambda h: -h["score"])
    for h in out:
        h["confidence"] = "높음" if h["score"] >= 0.65 else "중간" if h["score"] >= 0.4 else "낮음"
    return out


def _tree(gs, hyps):
    rank = {h["id"]: i for i, h in enumerate(hyps)}
    steps = [{"check": "녹음 클립을 먼저 들어 고객이 말한 소리인지 확인", "found": "같은 소리", "then": "아래 순서로 점검",
              "else": "고객에게 소리가 나는 단계·상황을 다시 확인", "hyp": None, "rank": None}]
    seen = set()
    for g in gs:
        for t in RULES.get(g["label"], {"tree": []})["tree"]:
            if t["check"] in seen:
                continue
            seen.add(t["check"])
            steps.append({**t, "rank": rank.get(t["hyp"])})
    return steps


def _clip(c, name):
    t = c["start_audio_s"]
    conf = c.get("confidence")
    stage = STAGES.get(c["stage"], c["stage"])
    return {"t": t, "mmss": f"{int(t) // 60:02d}:{int(t) % 60:02d}", "clip": name,
            "reason": NAMES.get(c["label"], c["label"]),
            "pattern": f"녹음 {c['start_audio_s']:.1f}~{c['end_audio_s']:.1f}초 · 세션 {c['session_id'][:8]}",
            "stage_match": None, "stage_text": f"{stage} 단계" + (f" (소리 추정 {conf:.0%})" if conf is not None else "")}


def _thinq(cross):
    """교차 확인 결과 → 리포트의 ThinQ 칸. 근거가 된 코스(없으면 마지막 코스) 1개를 보여 준다."""
    empty = {"course_stages": [], "stopped_at": None, "events": [], "max_vibration_g": None, "max_rpm": None,
             "spin_vibration_trend": [], "note": "기기 연결 키(device_id) 연결 후 표시"}
    if not cross or not cross["matched"]:
        if cross:
            empty["note"] = "같은 세탁의 ThinQ 기록 없음"
        return empty, None
    m = next((m for m in cross["matched"] if m["supports"]), cross["matched"][-1])
    c = m["course"]
    log, last = c["log"], c["log"].iloc[-1]
    return {
        "course_id": c["course_id"], "started_at": c["started_at"],
        "course_stages": _timeline(log),
        "stopped_at": f"{int(last.t) // 60:02d}:{int(last.t) % 60:02d} {last.stage}/{last.phase}" if last.error_code else None,
        "events": log[log.event != ""][["t", "stage", "event"]].to_dict("records")[-6:],
        "max_vibration_g": float(log.vibration_g.max()), "max_rpm": int(log.rpm.max()),
        "spin_vibration_trend": c["hist"].to_dict("records"),
        "signals": [x["text"] for x in m["signals"]],
    }, m


def build(sessions, device, request=None, cross=None):
    """sessions: smartcare_server GET /api/sessions/{id} 응답 목록 (같은 기기). device: device_id, model, purchase_date.
    cross: crosscheck.check() 결과 (같은 세탁의 ThinQ 로그). 없으면 소리만으로 만든다."""
    request = request or {}
    gs = groups(sessions, device)
    if not gs:
        raise ValueError("이상음이 감지된 세탁 기록이 없습니다.")
    boost = {}
    if cross:
        from crosscheck import supports
        boost = supports(cross)
    hyps = _hypotheses(gs, boost)
    top = hyps[0]
    thinq, shown = _thinq(cross)
    if cross and cross["level"] == "corroborated":
        urgency, why = "보통", "소리와 같은 세탁의 ThinQ 기록이 같은 문제를 가리킴 — 방문 점검 권장"
    elif top["label"] == "coin_hits" and top["id"] == "foreign_metal":
        urgency, why = "보통", "금속 이물이 계속 부딪히면 드럼·통 손상 우려 — 사용 자제 안내"
    elif not top["visit_needed"]:
        urgency, why = "낮음", "고객 조치로 끝날 수 있는 소리 — 방문 전 영상 상담 먼저"
    else:
        urgency, why = "보통", "사용은 가능하나 같은 소리가 반복됨"
    parts = {}
    for h in hyps:
        if h["confidence"] != "낮음":
            for p in h["parts"]:
                parts.setdefault(p["code"], {**p, "for": h["cause"], "basis": h["basis"]})
    w = service_info.warranty(device.get("purchase_date"))
    clips = []
    for g in gs:
        for c in g["clips"]:
            name = f"uc2_{c['clip_id']}.wav"
            src = os.path.join(AUDIO_DIR, c["clip_id"] + ".wav")
            if os.path.exists(src):
                os.makedirs(os.path.join(OUT, "clips"), exist_ok=True)
                shutil.copyfile(src, os.path.join(OUT, "clips", name))
            clip = _clip(c, name)
            if shown and shown["session_id"] == c["session_id"]:
                s0 = next(s for s in sessions if s["session"]["id"] == c["session_id"])["session"]
                from crosscheck import _utc
                at = (_utc(s0.get("capture_started_at") or s0["created_at"]) - shown["course"]["start"]).total_seconds() + c["start_audio_s"]
                clip.update(t=at, mmss=f"{int(at) // 60:02d}:{int(at) % 60:02d}")
            clips.append(clip)
    tried = []
    for s in sessions:
        for n in s.get("notifications") or []:
            label = next((e["label"] for e in s.get("events") or [] if e["id"] == n.get("event_id")), None)
            if label is None and n.get("kind") in ("anomaly", "repeat"):
                label = KNN
            todo = "서비스센터 점검 권장" if n.get("kind") == "repeat" else CUSTOMER_ACTION.get(label, "조치 안내")
            tried.append({"instruction": f"앱 알림({n.get('title') or '소리 감지'}): {todo}", "result": "notified"})
        for c in s.get("customer_checks") or []:
            tried.append({"instruction": c.get("action_taken") or c["observation"], "result": RESULT_OF.get(c.get("result"), c.get("result"))})
    tried = [dict(x, instruction=x["instruction"] + (f" ({n}회)" if n > 1 else "")) for x, n in
             ((x, sum(y == x for y in tried)) for i, x in enumerate(tried) if x not in tried[:i])]
    observed = [c["observation"] for s in sessions for c in (s.get("customer_checks") or []) if c.get("observation")]
    sids = [s["session"]["id"] for s in sessions]
    first = sessions[0]["session"]["created_at"][:16].replace("T", " ")
    sound_line = ", ".join(f"{g['sound']} {g['repeat_count']}회" for g in gs)
    return {
        "schema": "technician_previsit_report/3",
        "source": "uc2_sound",
        "case_id": f"소리 {sids[0][:8]}" + (f" 외 {len(sids) - 1}건" if len(sids) > 1 else ""),
        "sound_session_ids": sids,
        "device_id": device.get("device_id"),
        "brief": [f"[{urgency}] {device.get('model') or '모델 미확인'} 소리 감지: {sound_line}",
                  f"1순위 {top['cause']} ({top['confidence']})"
                  + (f" · ThinQ 교차 확인: {cross['reason'].split(': ', 1)[-1]}" if cross and cross["level"] == "corroborated" else ""),
                  "지참: " + (", ".join(p["name"] for p in parts.values()) or "없음 (현장 점검 우선)")],
        "triage": {k: v for k, v in cross.items() if k in ("level", "action", "reason", "basis")} if cross else None,
        "revisit": {"history": [], "flags": []},
        "service": {"warranty": w, "estimate": service_info.estimate(hyps, w)},
        "summary": {
            "model": device.get("model"), "error_code_customer": None,
            "error_code_thinq": next((x["code"] for x in (shown or {}).get("signals", []) if x.get("code")), None),
            "symptom_customer": observed, "urgency": urgency, "urgency_reason": why,
            "top_cause": top["cause"], "top_confidence": top["confidence"],
            "preferred_visit_at": request.get("preferred_visit_at"), "callback_phone": request.get("callback_phone"),
            "purchase_date": device.get("purchase_date"),
        },
        "self_fix_tried": tried,
        "thinq": thinq,
        "sound_analysis": next((s["sound_analysis"] for s in reversed(sessions) if s.get("sound_analysis")), None),
        "sound_clips": clips,
        "sound_groups": [{k: (sorted(v) if isinstance(v, set) else v) for k, v in g.items() if k not in ("clips", "checks")} for g in gs],
        "rule": "SOUND", "rule_title": "소리 감지",
        "hypotheses": hyps,
        "parts_to_bring": list(parts.values()),
        "onsite_checks": [t["check"] for t in _tree(gs, hyps)],
        "tree": _tree(gs, hyps),
        "official": {"items": []},
        "reproduce": [(f"녹음에 나온 작동 단계({', '.join(stages)})에서 같은 소리가 나는지 확인") if (stages := sorted({STAGES.get(k, k) for g in gs for k in g["stage_keys"]}))
                      else "작동 단계가 확인되지 않으면 고객이 사용한 코스로 시운전",
                      "같은 소리가 나지 않으면 고객 녹음을 들어 보고 점검"],
        "visit_form": None,
        "similar_cases": [],
        "data_note": f"소리 감지 기록 {len(sids)}건(첫 기록 {first} UTC)은 "
                     + ("합성 시연 데이터(smartcare_server 응답 형식). " if any(x.get("_synthetic") for x in sessions)
                        else "smartcare_server(통합 전 sound_alert) 실행 결과. ")
                     + ("정상 범위 이탈 판정기는 LARCO becken 한 기종의 정상 소리로 만든 것. " if any(g["label"] == KNN for g in gs) else "")
                     + ("ThinQ 로그는 시연용 더미(data/uc2/thinq_courses.json). " if shown else "")
                     + "소리 모델은 합성 음원으로 학습했고, "
                     "원인 후보·가중치·부품 대응은 시연용 가정값. 고객 안내 근거는 LG 일반세탁기 소음 안내.",
    }


# ---------------------------------------------------------------- 데모
def _load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def _synthetic_knn(sid, created, alarms, repeat=False):
    """합성 세탁 기록: 이벤트음 없이 정상 범위 이탈 경보만 (smartcare_server 응답 형식)."""
    level = "고장 의심 (반복)" if repeat else "평소와 다름 (이번 세탁)"
    notes = [{"kind": "anomaly", "title": "평소와 다른 세탁기 소리"}] + ([{"kind": "repeat", "title": "세탁기 점검 권장 (반복)"}] if repeat else [])
    return {"_synthetic": True, "session": {"id": sid, "created_at": created,
                                            "anomaly_summary": {"level": level, "alarms": [{"phase": "all", "start_sec": 300 + 60 * i, "ratio": 1.4}
                                                                                           for i in range(alarms)]}},
            "events": [], "notifications": notes, "customer_checks": [],
            "support_summary": {"facts": {"groups": [], "anomaly": {"level": level, "alarm_count": alarms, "first_alarm_audio_s": 300}}}}


def _synthetic(sid, created, label, stage, repeat, conf=0.8, checks=()):
    """합성 세탁 기록 (가정값): smartcare_server 응답 형식을 흉내 낸다."""
    clip = f"{sid}-clip"
    return {"_synthetic": True, "session": {"id": sid, "created_at": created},
            "events": [{"id": f"{sid}-e0", "label": label}],
            "notifications": [{"event_id": f"{sid}-e0", "title": f"{NAMES[label]} 감지"}],
            "customer_checks": list(checks),
            "support_summary": {"facts": {"groups": [{
                "label": label, "sound": NAMES[label], "repeat_count": repeat,
                "stages": [{"stage": stage, "confidence": conf}],
                "representative_clips": [{"clip_id": clip, "start_audio_s": 312.0, "end_audio_s": 322.0}]}]}}}


def _device(device_id):
    """TBL-01 더미 기기 목록(data/uc2/devices.json)에서 기기 정보를 찾는다."""
    return next(dict(d) for d in _load("devices.json")["devices"] if d["device_id"] == device_id)


DEVICE = _device("thinq-wm-0001")
# 시나리오마다 기기가 다르다. 같은 세탁의 ThinQ 코스는 data/uc2/thinq_courses.json (crosscheck.py 가 붙인다).
SCENARIOS = {
    # 실제 sound_alert(지금 smartcare_server) 실행 결과 1건 (금속 충돌음 6회, 세탁 단계). ThinQ 코스는 정상 → 소리만 감지
    "coin": lambda: ([_load("session_coin_demo.json")], DEVICE),
    # 합성: 탈수 때 회전음이 세탁 3회에 걸쳐 반복 + ThinQ 주간 탈수 진동 증가 → 교차 확인
    "bearing": lambda: ([_synthetic(f"0000000{i}-bear", f"2026-11-{24 + i}T01:00:00+00:00", "bearing_wear", "spin", 4 + i, 0.9) for i in range(1, 4)],
                        _device("thinq-wm-0002")),
    # 합성: 쏠림 충격음, 고객이 세탁물 정리했는데도 계속 + 다음 세탁에서 ThinQ UE 에러 → 교차 확인
    "unbalance": lambda: ([_synthetic("00000001-unb", "2026-12-01T11:00:00+00:00", "unbalance_knock", "spin", 5, 0.85,
                                      [{"observation": "이불 빼고 돌렸는데도 탈수할 때 쿵쿵 소리가 나요", "action_taken": "세탁물 고르게 정리",
                                        "result": "persists"}]),
                           _synthetic("00000002-unb", "2026-12-02T11:00:00+00:00", "unbalance_knock", "spin", 4, 0.82)],
                          _device("thinq-wm-0003")),
    # 합성: 급수 물소리 + 같은 세탁에서 ThinQ IE 에러(급수 시간 초과) → 교차 확인
    "inlet": lambda: ([_synthetic("00000001-inl", "2026-12-02T05:00:00+00:00", "inlet_hiss", "inlet", 3, 0.8)], _device("thinq-wm-0004")),
    # 합성: 쏠림 충격음 1회, 같은 세탁의 ThinQ 로그는 정상 → 소리만 감지 (오탐 가능성)
    "unbalance_once": lambda: ([_synthetic("00000001-one", "2026-12-02T01:00:00+00:00", "unbalance_knock", "spin", 2, 0.7)], _device("thinq-wm-0005")),
    # 합성: 소리 이름 없이 정상 범위 이탈 경보만, 두 번째 세탁에서 서버가 반복 판정 + ThinQ 로그는 정상 → 계속됨(예약 제안)
    "anomaly_repeat": lambda: ([_synthetic_knn("00000001-knn", "2026-12-01T02:00:00+00:00", 2),
                                _synthetic_knn("00000002-knn", "2026-12-03T02:00:00+00:00", 3, repeat=True)],
                               _device("thinq-wm-0006")),
}

if __name__ == "__main__":
    for sc in sys.argv[1:] or SCENARIOS:
        import crosscheck
        sessions, device = SCENARIOS[sc]()
        cross = crosscheck.check(sessions, device)
        rep = build(sessions, device, cross=cross)
        save(rep, f"report_uc2_{sc}")
        s = rep["summary"]
        print(f"[uc2_{sc}] {cross['level']} | 긴급도 {s['urgency']} | 1순위 {s['top_cause']} ({s['top_confidence']}) | "
              f"부품 {', '.join(p['name'] for p in rep['parts_to_bring']) or '-'} | 클립 {len(rep['sound_clips'])}개")
