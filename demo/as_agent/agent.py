"""A/S 에이전트 핵심: 접수된 상담 1건 → 기사 방문 전 리포트.

입력: 팀 저장소(lgsmartcareai) SelfCareAgent가 저장하는 상담 JSON (Case, schema_version 1)
      — 모델명, 코드, 고객 증상, 자가조치 결과(actions), 첨부, A/S 신청 정보.
처리: ① ThinQ 로그 조회 ② 트리거 녹음 클립 분석 ③ 로그·소리·상담 대조 진단
      ④ 유사 고객 사례 검색 ⑤ 지참 부품·재고·긴급도 ⑥ 리포트
ThinQ 로그·이상음 특징·재고는 더미 (thinq_log.py, sound.py, diagnose.py 참고).
"""
import html
import json
import os

import service_info
import thinq_log
import sound
from diagnose import diagnose

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out")


def fetch_thinq(case):
    """실서비스라면 ThinQ API로 기기 최근 코스 로그를 조회. 지금은 시나리오 더미."""
    sc = case.get("_demo_scenario", "normal")
    log = thinq_log.generate(sc, model=case.get("model") or "F21WDSPR")
    return log, thinq_log.history(sc, model=case.get("model") or "F21WDSPR")


def run(case, with_cases=True):
    log, hist = fetch_thinq(case)
    complaint = case.get("_noise_complaint")
    picks = sound.triggers(log, complaint=complaint, consent=case.get("recording_consent", True))
    snd = sound.analyze(log, picks)
    dx = diagnose(case, log, snd, hist)
    sim = []
    if with_cases and os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dcx", "washer_docs.csv")):
        from cases import similar
        q = " ".join(filter(None, [dx["code_used"] and f"{dx['code_used']} 에러", *case.get("symptoms", [])]))
        sim = similar(q or "세탁기 고장", k=3)
    rep = build_report(case, log, snd, dx, sim, hist)
    return rep


def brief(case, dx, svc, rv):
    """기사가 배정 알림에서 바로 읽는 3줄."""
    h = dx["hypotheses"][0]
    code = dx["code_used"] or "코드 없음"
    key = h["evidence"][0] if h["evidence"] else ""
    lines = [f"[{dx['urgency']}] {case.get('model') or '모델 미확인'} · {code} · 1순위 {h['cause']}({h['confidence']}) — {key}"]
    parts = dx["parts_to_bring"]
    if parts:
        lack = [p["name"] for p in parts if not p["stock_ok"]]
        lines.append("지참: " + ", ".join(p["name"] for p in parts) + (f" / 재고 부족: {', '.join(lack)} → 사전 발주" if lack else ""))
    else:
        lines.append("지참 부품 없음 — " + (dx["onsite_checks"][0] if dx["onsite_checks"] else "현장 점검"))
    notes = []
    tried = [a for a in case.get("actions", []) if a.get("result") == "unresolved"]
    if tried:
        notes.append(f"고객이 자가조치 {len(tried)}건 이미 시도(해결 안 됨)")
    notes += [f.split(" → ")[0] for f in rv["flags"]]
    est = svc["estimate"]
    if est["range"]:
        lo, hi = est["range"]
        notes.append("예상 비용 무상" if est.get("free") else (f"예상 비용 {lo:,}원" if lo == hi else f"예상 비용 {lo:,}~{hi:,}원"))
    lines.append("주의: " + " / ".join(notes) if notes else "주의: 없음")
    return lines


def _timeline(log):
    seg = (log.stage != log.stage.shift()).cumsum()
    g = log.groupby(seg).agg(stage=("stage", "first"), start=("t", "first"), end=("t", "last"))
    return [f"{r.stage} {r.start // 60:02d}:{r.start % 60:02d}~{(r.end + 10) // 60:02d}:{(r.end + 10) % 60:02d}"
            for r in g.itertuples()]


def build_report(case, log, snd, dx, sim, hist):
    req = case.get("service_request") or {}
    last = log.iloc[-1]
    errs = log[log.error_code != ""]
    tried = [{"instruction": a["instruction"], "result": a["result"]} for a in case.get("actions", [])]
    w = service_info.warranty(case.get("purchase_date"))
    svc = {"warranty": w, "estimate": service_info.estimate(dx["hypotheses"], w)}
    rv = service_info.revisit(case)
    if any("재현" in f for f in rv["flags"]):
        dx["reproduce"] = dx["reproduce"] or ["이전 방문에서 재현 실패 — 고객이 소리를 들은 단계·시각(녹음 클립)을 먼저 재생해 확인"]
    return {
        "schema": "technician_previsit_report/2",
        "case_id": case.get("case_id"),
        "brief": brief(case, dx, svc, rv),
        "revisit": rv,
        "service": svc,
        "summary": {
            "model": case.get("model"), "error_code_customer": case.get("error_code"),
            "error_code_thinq": errs.error_code.iloc[-1] if len(errs) else None,
            "symptom_customer": case.get("symptoms", []),
            "urgency": dx["urgency"], "urgency_reason": dx["urgency_reason"],
            "top_cause": dx["hypotheses"][0]["cause"], "top_confidence": dx["hypotheses"][0]["confidence"],
            "preferred_visit_at": req.get("preferred_visit_at"),
        },
        "self_fix_tried": tried,
        "thinq": {
            "course_stages": _timeline(log),
            "stopped_at": f"{int(last.t) // 60:02d}:{int(last.t) % 60:02d} {last.stage}/{last.phase}" if last.error_code else None,
            "events": log[log.event != ""][["t", "stage", "event"]].to_dict("records")[-6:],
            "max_vibration_g": float(log.vibration_g.max()),
            "max_rpm": int(log.rpm.max()),
            "spin_vibration_trend": hist.to_dict("records"),
        },
        "sound_clips": snd.to_dict("records"),
        "hypotheses": dx["hypotheses"],
        "parts_to_bring": dx["parts_to_bring"],
        "onsite_checks": dx["onsite_checks"],
        "reproduce": dx["reproduce"],
        "similar_cases": sim,
        "data_note": "ThinQ 로그·이상음 특징·부품 재고는 시연용 더미. 세탁 단계 소리 라벨은 공개 세탁기 오디오 데이터셋 기반.",
    }


# ---------------------------------------------------------------- HTML
CSS = """
:root{--ink:#1d1d1f;--sub:#5f6368;--line:#e3e3e6;--bg:#fff;--card:#f7f7f9;--accent:#a50034;
--hi:#c62828;--mid:#ef6c00;--lo:#2e7d32}
@media (prefers-color-scheme:dark){:root{--ink:#ececef;--sub:#a0a3a8;--line:#34363b;--bg:#16171a;--card:#1f2125}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,'Malgun Gothic','Apple SD Gothic Neo',sans-serif}
main{max-width:880px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.sub{color:var(--sub);font-size:13px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin-top:14px}
.kv{background:var(--card);border-radius:10px;padding:10px 12px}.kv b{display:block;font-size:12px;color:var(--sub);font-weight:500}
.badge{display:inline-block;padding:2px 8px;border-radius:99px;font-size:12px;font-weight:600;color:#fff}
.긴급,.높음{background:var(--hi)}.보통,.중간{background:var(--mid)}.낮음{background:var(--lo)}
table{width:100%;border-collapse:collapse;font-size:13.5px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--sub);font-weight:500}.hyp{background:var(--card);border-radius:10px;padding:12px 14px;margin:8px 0}
.hyp h3{margin:0 0 6px;font-size:15px}ul{margin:4px 0;padding-left:20px}.no{color:var(--hi);font-weight:600}
.note{margin-top:28px;font-size:12px;color:var(--sub)}.wrap{overflow-x:auto}
.brief{margin-top:14px;border-left:4px solid var(--accent);background:var(--card);padding:10px 14px;border-radius:6px}
.brief b{display:block;font-size:12px;color:var(--sub);font-weight:500;margin-bottom:2px}
.warn{margin-top:10px;background:rgba(239,108,0,.12);border-radius:6px;padding:8px 14px;font-size:14px}
audio{width:210px;height:32px}
"""


LOW = " <span class='no'>부족 → 사전 발주</span>"
MISMATCH = " <span class='no'>불일치</span>"
UNSURE = " <span class='sub'>(판정 보류)</span>"


def prob(c):
    return f" {c['sound_prob']:.0%}" if c.get("sound_prob") is not None else ""


def player(name):
    """out/clips 에 원본 클립이 있으면 재생 버튼, 없으면 파일명."""
    if os.path.exists(os.path.join(OUT, "clips", name)):
        src = html.escape("clips/" + name, quote=True)
        return f"<audio controls preload='none' src='{src}'></audio><div class='sub'>{html.escape(name)}</div>"
    return html.escape(name)


def to_html(r):
    e = lambda x: html.escape(str(x if x is not None else "-"))
    s = r["summary"]
    rows = []
    rows.append(f"<h1>기사 방문 전 리포트</h1><div class='sub'>상담 {e(r['case_id'])}</div>")
    rows.append("<div class='grid'>"
                f"<div class='kv'><b>모델</b>{e(s['model'])}</div>"
                f"<div class='kv'><b>에러코드 (고객 / ThinQ)</b>{e(s['error_code_customer'])} / {e(s['error_code_thinq'])}</div>"
                f"<div class='kv'><b>긴급도</b><span class='badge {e(s['urgency'])}'>{e(s['urgency'])}</span> {e(s['urgency_reason'])}</div>"
                f"<div class='kv'><b>1순위 원인</b>{e(s['top_cause'])} <span class='badge {e(s['top_confidence'])}'>{e(s['top_confidence'])}</span></div>"
                f"<div class='kv'><b>희망 방문</b>{e(s['preferred_visit_at'])}</div></div>")
    rows.append("<div class='brief'><b>한 줄 브리핑</b>" + "".join(f"<div>{e(x)}</div>" for x in r["brief"]) + "</div>")
    if r["revisit"]["flags"]:
        rows.append("<div class='warn'>" + "".join(f"<div>⚠ {e(x)}</div>" for x in r["revisit"]["flags"]) + "</div>")
    rows.append("<h2>고객 증상 (고객 표현 그대로)</h2><ul>" + "".join(f"<li>{e(x)}</li>" for x in s["symptom_customer"]) + "</ul>")
    rows.append("<h2>고객이 이미 해본 조치</h2>")
    if r["self_fix_tried"]:
        lab = {"unresolved": "해결 안 됨", "tried_failed": "해결 안 됨", "resolved": "해결", "skipped": "건너뜀", "not_done": "안 함"}
        rows.append("<table><tr><th>조치</th><th>결과</th></tr>" + "".join(
            f"<tr><td>{e(a['instruction'])}</td><td>{e(lab.get(a['result'], a['result']))}</td></tr>" for a in r["self_fix_tried"]) + "</table>")
        rows.append("<div class='sub'>같은 안내를 반복하지 말 것</div>")
    else:
        rows.append("<div class='sub'>기록 없음</div>")
    rows.append("<h2>추정 원인</h2>")
    for h in r["hypotheses"]:
        parts = ", ".join(p["name"] for p in h["parts"]) or "부품 없음"
        rows.append(f"<div class='hyp'><h3>{e(h['cause'])} <span class='badge {e(h['confidence'])}'>{e(h['confidence'])}</span></h3>"
                    "<ul>" + "".join(f"<li>{e(x)}</li>" for x in h["evidence"]) + f"</ul><div class='sub'>관련 부품: {e(parts)}</div></div>")
    rows.append("<h2>지참 부품</h2>")
    if r["parts_to_bring"]:
        rows.append("<table><tr><th>부품</th><th>수량</th><th>이유</th><th>센터 재고</th></tr>" + "".join(
            f"<tr><td>{e(p['name'])}</td><td>{p['qty']}</td><td>{e(p['why'])}</td>"
            f"<td>{p['stock']}{'' if p['stock_ok'] else LOW}</td></tr>"
            for p in r["parts_to_bring"]) + "</table>")
    else:
        rows.append("<div class='sub'>없음</div>")
    sv = r["service"]
    w, est = sv["warranty"], sv["estimate"]
    rows.append("<h2>보증·예상 비용 (고객 사전 안내용)</h2>"
                f"<div class='sub'>보증: <b>{e(w['status'])}</b>"
                + (f" · 구매 후 {w['months']}개월" if w["months"] is not None else "") + f" · {e(w['note'])}</div>")
    if est["rows"]:
        rows.append("<table><tr><th>원인</th><th>부품</th><th>기술료</th><th>출장비</th><th>합계</th></tr>" + "".join(
            f"<tr><td>{e(x['cause'])}</td><td>{x['parts']:,}</td><td>{x['labor']:,}</td><td>{x['visit']:,}</td><td><b>{x['total']:,}원</b></td></tr>"
            for x in est["rows"]) + "</table>")
    if r["revisit"]["history"]:
        rows.append("<h2>같은 기기 이전 상담</h2><table><tr><th>날짜</th><th>코드</th><th>증상</th><th>방문 결과</th></tr>" + "".join(
            f"<tr><td>{e(x['date'])}</td><td>{e(x['code'])}</td><td>{e(' / '.join(x['symptoms']))}</td><td>{e(x['visit_result'])}</td></tr>"
            for x in r["revisit"]["history"]) + "</table>")
    rows.append("<h2>현장 점검 순서</h2><ol>" + "".join(f"<li>{e(x)}</li>" for x in r["onsite_checks"]) + "</ol>")
    if r["reproduce"]:
        rows.append("<h2>재현 방법</h2><ul>" + "".join(f"<li>{e(x)}</li>" for x in r["reproduce"]) + "</ul>")
    t = r["thinq"]
    rows.append("<h2>ThinQ 로그</h2>")
    rows.append(f"<div class='sub'>최대 회전 {t['max_rpm']}rpm · 최대 진동 {t['max_vibration_g']:.2f}g"
                + (f" · <b>정지 {e(t['stopped_at'])}</b>" if t["stopped_at"] else "") + "</div>")
    rows.append("<p>" + " → ".join(e(x) for x in t["course_stages"][-8:]) + "</p>")
    if t["events"]:
        rows.append("<table><tr><th>시각</th><th>단계</th><th>이벤트</th></tr>" + "".join(
            f"<tr><td>{x['t'] // 60:02d}:{x['t'] % 60:02d}</td><td>{e(x['stage'])}</td><td>{e(x['event'])}</td></tr>" for x in t["events"]) + "</table>")
    tr = t["spin_vibration_trend"]
    rows.append("<div class='sub'>주간 탈수 진동 추세: " + " → ".join(f"{x['spin_vibration_g']:.2f}g" for x in tr) + "</div>")
    rows.append("<h2>녹음 클립 (트리거 기반)</h2>")
    if r["sound_clips"]:
        rows.append("<div class='wrap'><table><tr><th>시각</th><th>트리거</th><th>로그 단계</th><th>소리 단계</th><th>특징</th><th>이상 점수</th><th>파일</th></tr>" + "".join(
            f"<tr><td>{e(c['mmss'])}</td><td>{e(c['reason'])}</td><td>{e(c['log_stage'])}</td>"
            f"<td>{e(c['sound_stage'])}{prob(c)}{UNSURE if c['stage_match'] is None else '' if c['stage_match'] else MISMATCH}"
            f"<div class='sub'>{e(c['stage_source'])}</div></td>"
            f"<td>{e(c['pattern'])} ({e(c['band'])}, {c['db_delta']:+d}dB)</td><td>{c['score']:.2f}</td>"
            f"<td>{player(c['clip'])}</td></tr>"
            for c in r["sound_clips"]) + "</table></div>"
                    "<div class='sub'>소리 단계는 실제 클립을 분류기로 판별. 이상음 특징·점수는 가정값 (고장음 데이터 없음).</div>")
    else:
        rows.append("<div class='sub'>녹음 없음 (트리거 없음 또는 미동의)</div>")
    if r["similar_cases"]:
        rows.append("<h2>비슷한 고객 사례 (팀 DCX 분석 · 세탁기 글)</h2><table><tr><th>유사도</th><th>고객 유형 (Actor)</th><th>출처</th><th>내용</th></tr>" + "".join(
            f"<tr><td>{c['similarity']:.2f}</td><td>{e(c['persona'])}</td><td>{e(c.get('platform', ''))}</td>"
            f"<td>{e(c['snippet'])}…</td></tr>" for c in r["similar_cases"]) + "</table>")
    rows.append(f"<div class='note'>{e(r['data_note'])}</div>")
    return ("<!doctype html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>기사 방문 전 리포트</title><style>{CSS}</style></head><body><main>" + "".join(rows) + "</main></body></html>")


def save(rep, name):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2, default=str)
    with open(os.path.join(OUT, f"{name}.html"), "w", encoding="utf-8") as f:
        f.write(to_html(rep))
