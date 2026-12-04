"""UC2 교차 확인 (시안): 소리 감지 기록 + 같은 세탁의 ThinQ 로그 → 고객 안내 단계.

소리만으로는 오탐이 많을 수 있다. 같은 기기(device_id)의 같은 세탁 코스에서 ThinQ 로그도
같은 문제를 가리키면 근거가 강해진다. 판정은 세 단계다.

| 단계 | 조건 | 챗봇·알림 |
| --- | --- | --- |
| corroborated | 소리 + 같은 세탁의 ThinQ 로그가 같은 문제를 가리킴 | 알림 문구를 "점검 권장"으로, 챗봇은 방문 예약을 먼저 제안 |
| persists / thinq_error | 고객이 확인했는데도 계속됨, 또는 같은 세탁에 다른 에러코드 | 셀프 점검 질문 뒤에 방문 예약 제안 |
| sound_only | 소리만 감지 (ThinQ 로그는 정상이거나 없음) | 지금처럼 셀프 점검 안내 |

- 예약은 고객이 직접 확정한다. 판정이 강해도 자동으로 예약하지 않는다.
- 같은 세탁 찾기: 녹음 시작 시각(capture_started_at)이 있으면 그것을, 없으면 세탁 기록 생성 시각을
  ThinQ 코스 시작~끝(앞뒤 10분 여유) 안에 있는지로 본다.
- 기준값·대응표는 data/uc2/crosscheck_rules.json 에 있다. 각 항목에 근거(basis)를 적었다:
  manual = 사용설명서 에러코드 표(UE·IE·OE), assumption = 시연용 가정값.

데이터: data/uc2/devices.json (TBL-01 더미 기기), data/uc2/thinq_courses.json (TBL-02 더미 코스).
"""
import json
import os
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import thinq_log
from sound_report import NAMES, groups

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "uc2")
RULES_PATH = os.path.join(DATA, "crosscheck_rules.json")


def _rules():
    with open(RULES_PATH, encoding="utf-8") as f:
        return json.load(f)


RULES = _rules()
BASIS_KO = {"manual": "매뉴얼 에러코드 표", "assumption": "시연용 가정값"}
_T = RULES["thresholds"]
MARGIN = timedelta(minutes=_T["same_wash_margin_min"]["value"])
VIB_LIMIT = _T["spin_vibration_g"]["value"]  # g, 탈수 진동 상한
TREND_LIMIT = _T["weekly_vibration_trend_pct"]["value"]  # %, 주간 탈수 진동 증가
# 소리 종류 → {같은 문제로 볼 ThinQ 신호: 근거}. 비어 있으면 ThinQ로 확인할 수 없는 소리.
CORROBORATE = {snd: {} for snd in RULES["no_thinq_check"]["sounds"]}
for r in RULES["corroborate"]:
    CORROBORATE.setdefault(r["sound"], {})[r["tag"]] = r["basis"]
# ThinQ 신호 → 원인 후보 점수 보정. sound_report._hypotheses 가 쓴다.
SUPPORT = {k: v for k, v in RULES["support"].items() if not k.startswith("_")}
ERROR_TAG = {code: r["tag"] for code, r in RULES["error_tags"].items()}


def josa(word, pair):
    """받침에 맞는 조사: josa('물소리', '과와') → '물소리와'."""
    ch = word[-1] if word else ""
    has = "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 != 0
    return word + (pair[0] if has else pair[1])


def _load(name, key):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)[key]


def device(device_id):
    """TBL-01: device_id(PK) → 기기 정보."""
    for d in _load("devices.json", "devices"):
        if d["device_id"] == device_id:
            return dict(d)
    raise KeyError(f"등록되지 않은 기기예요: {device_id}")


def _utc(iso):
    t = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


@lru_cache(maxsize=32)
def _log(scenario, model):
    return thinq_log.generate(scenario, model=model), thinq_log.history(scenario, model=model)


def courses(device_id, model="F21WDU"):
    """TBL-02: device_id(FK)로 ThinQ 세탁 코스 목록을 찾는다. 각 코스에 로그(DataFrame)와 주간 진동 추세를 붙인다."""
    out = []
    for c in _load("thinq_courses.json", "courses"):
        if c["device_id"] != device_id:
            continue
        log, hist = _log(c["scenario"], model)
        start = _utc(c["started_at"])
        out.append({**c, "start": start, "end": start + timedelta(seconds=int(log.t.iloc[-1]) + 10), "log": log, "hist": hist})
    return sorted(out, key=lambda c: c["start"])


def signals(course):
    """ThinQ 코스 1개 → 신호 목록 [{tag, text}]."""
    log, hist, out = course["log"], course["hist"], []
    errs = log[log.error_code != ""]
    if len(errs):
        row = errs.iloc[-1]
        out.append({"tag": ERROR_TAG.get(row.error_code, "error"), "code": row.error_code,
                    "short": f"{row.error_code} 에러", "text": f"{row.error_code} 에러 · {row.event}"})
    retries = log[log.event.str.contains("불균형")]
    if len(retries) and not any(s["tag"] == "unbalance" for s in out):
        out.append({"tag": "unbalance", "short": "탈수 불균형", "text": f"탈수 중 불균형 감지 {len(retries)}회"})
    spin = log[log.stage == "탈수"]
    if len(spin) and spin.vibration_g.max() >= VIB_LIMIT:
        out.append({"tag": "vibration", "short": "탈수 진동 과다", "text": f"탈수 진동 최대 {spin.vibration_g.max():.2f}g (기준 {VIB_LIMIT:.1f}g)"})
    vals = hist.spin_vibration_g.tolist()
    if len(vals) >= 2 and vals[0]:
        change = (vals[-1] - vals[0]) / vals[0] * 100
        if change >= TREND_LIMIT:
            out.append({"tag": "vib_trend", "short": "탈수 진동 증가", "text": f"최근 {len(vals)}주 탈수 진동 {change:+.0f}% ({vals[0]:.2f}g → {vals[-1]:.2f}g)"})
    return out


def _same_wash(session, cs):
    s = session["session"]
    at = _utc(s.get("capture_started_at") or s["created_at"])
    return next((c for c in cs if c["start"] - MARGIN <= at <= c["end"] + MARGIN), None)


def check(sessions, dev):
    """소리 기록 목록 + 기기 → 단계 판정. 기기에 device_id 가 없으면 ThinQ 없이 판정한다."""
    gs = groups(sessions, dev)
    if not gs:
        raise ValueError("이상음이 감지된 세탁 기록이 없습니다.")
    g = gs[0]
    label, sound = g["label"], g["sound"]
    want = CORROBORATE.get(label, {})
    cs = courses(dev["device_id"], dev.get("model") or "F21WDU") if dev.get("device_id") else []
    matched = []
    for s in sessions:
        c = _same_wash(s, cs)
        if c is None:
            continue
        sig = signals(c)
        matched.append({"session_id": s["session"]["id"], "course_id": c["course_id"], "course": c, "signals": sig,
                        "supports": [x | {"basis": want[x["tag"]]} for x in sig if x["tag"] in want]})
    support = [x for m in matched for x in m["supports"]]
    errors = [x for m in matched for x in m["signals"] if x.get("code") and x["tag"] not in want]
    # 계속됨: 어느 묶음이든 고객 확인 후에도 계속(check)이거나 서버 반복 판정(repeat)
    pg = next((x for x in gs if x["persists_by"] == "check"), None) or next((x for x in gs if x["persists"]), None)
    persists, persists_by = bool(pg), pg["persists_by"] if pg else None
    if support:
        level, action = "corroborated", "booking_first"
        why = f"{josa(sound, '과와')} 같은 세탁의 ThinQ 기록이 같은 문제를 가리킴: " + ", ".join(dict.fromkeys(x["text"] for x in support))
    elif persists:
        level, action = "persists", "booking_suggest"
        why = ("최근 세탁 3번 중 2번 이상 평소와 다른 소리 (smartcare_server 반복 판정)" if persists_by == "repeat"
               else "고객이 확인했는데도 소리가 계속됨")
    elif errors:
        level, action = "thinq_error", "booking_suggest"
        why = "같은 세탁에 다른 에러코드: " + ", ".join(x["text"] for x in errors)
    else:
        level, action = "sound_only", "self_check"
        if not cs:
            why = "ThinQ 기록이 연결되지 않아 소리만으로 판단"
        elif not matched:
            why = "같은 세탁의 ThinQ 기록을 찾지 못해 소리만으로 판단"
        elif not want:
            why = f"{josa(sound, '은는')} ThinQ 기록으로 확인할 수 없는 소리 — 소리만으로 판단"
        else:
            why = "같은 세탁의 ThinQ 기록은 정상 범위 — 소리만 감지"
    basis = ("manual" if any(x["basis"] == "manual" for x in support) else "assumption") if support else None
    hint = support[0]["short"] if support else ""
    notify = ({"title": "세탁기 점검을 권해요",
               "message": f"{josa(sound, '이가')} 감지됐고, 같은 세탁의 세탁기 기록에도 이상이 남았어요({hint}). 눌러서 방문 예약을 확인해 주세요."}
              if action == "booking_first" else None)
    return {"level": level, "action": action, "label": label, "reason": why, "basis": basis, "persists": persists, "persists_by": persists_by,
            "matched": matched, "support": support, "notify": notify}


def public(cross):
    """JSON 저장·화면용 (로그 DataFrame 제외)."""
    return {k: v for k, v in cross.items() if k != "matched"} | {
        "matched": [{k: v for k, v in m.items() if k != "course"} for m in cross["matched"]]}


def supports(cross):
    """원인 후보 점수 보정: {hyp_id: [(가중치, 근거 문장)]}."""
    out = {}
    for x in {(y["tag"], y["text"]): y for y in cross["support"]}.values():
        for hid, w in SUPPORT.get(x["tag"], {}).items():
            out.setdefault(hid, []).append((w, f"ThinQ: {x['text']}"))
    return out


if __name__ == "__main__":
    import sound_report as sr
    for sc in sr.SCENARIOS:
        ss, dv = sr.SCENARIOS[sc]()
        r = check(ss, dv)
        print(f"{sc:15s} {r['level']:13s} {r['action']:16s} {r['reason']}")
