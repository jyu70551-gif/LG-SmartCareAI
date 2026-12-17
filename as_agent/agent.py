"""A/S 에이전트 핵심: 접수된 상담 1건 → 기사 방문 전 리포트.

입력: 팀 저장소(lgsmartcareai) SelfCareAgent가 저장하는 상담 JSON (Case, schema_version 1)
      — 모델명, 코드, 고객 증상, 자가조치 결과(actions), 첨부, A/S 신청 정보.
처리: ① ThinQ 로그 조회 ② 트리거 녹음 클립 분석 ③ 로그·소리·상담 대조 진단
      ④ 유사 고객 사례 검색 ⑤ 지참 부품·재고·긴급도 ⑥ 리포트
ThinQ 로그·이상음 특징·재고는 더미 (thinq_log.py, sound.py, diagnose.py 참고).
"""
import html
import re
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
        "schema": "technician_previsit_report/3",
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
            "callback_phone": req.get("callback_phone"), "purchase_date": case.get("purchase_date"),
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
        "rule": dx["rule"], "rule_title": dx["rule_title"],
        "hypotheses": dx["hypotheses"],
        "parts_to_bring": dx["parts_to_bring"],
        "onsite_checks": dx["onsite_checks"],
        "tree": dx["tree"],
        "official": {**{k: v for k, v in (case.get("official") or {}).items() if k != "items"}, "items": dx["official"]},
        "reproduce": dx["reproduce"],
        "visit_form": case.get("_visit_form"),
        "similar_cases": sim,
        "data_note": "ThinQ 로그·이상음 특징·부품 재고는 시연용 더미. 세탁 단계 소리 라벨은 공개 세탁기 오디오 데이터셋 기반.",
    }


# ---------------------------------------------------------------- HTML
# 작업지시서형: 상단 띠에 결론(원인·긴급도·부품·비용), 왼쪽은 할 일(현장 순서·원인·로그·비용), 오른쪽은 참고(경고·고객·녹음·이력).
# 색은 긴급도·경고에만 쓴다. 매뉴얼 출처·가정 표시는 화면에서 빼고 JSON과 맨 아래 한 줄에만 남긴다.
CSS = """
:root{--ink:#111827;--ink2:#374151;--sub:#6b7280;--line:#e5e7eb;--line2:#d1d5db;--page:#eef1f5;--card:#fff;--soft:#f5f7fa;
--navy:#0f2742;--navy2:#1b3a5c;--on-navy:#e8eef6;--on-navy2:#9fb3c8;--accent:#2f6fed;
--hi:#d92d20;--hi-bg:#fef3f2;--hi-line:#fecdca;--mid:#b54708;--mid-bg:#fffaeb;--mid-line:#fedf89;--lo:#067647;--lo-bg:#ecfdf3;--lo-line:#abefc6;
--shadow:0 1px 2px rgba(16,24,40,.06),0 1px 3px rgba(16,24,40,.08);
--s-fill:#bfd3ea;--s-wash:#8eaed3;--s-soak:#dbe3ec;--s-rinse:#a8cbb8;--s-drain:#d4c09f;--s-spin:#34557a;--s-etc:#e3e7ec}
@media (prefers-color-scheme:dark){:root{--ink:#f3f4f6;--ink2:#d1d5db;--sub:#9ca3af;--line:#2a3039;--line2:#3b4350;--page:#0b0e12;--card:#151a21;--soft:#1b2129;
--navy:#0c1e33;--navy2:#16304d;--accent:#7aa7ff;--hi:#ff7b72;--hi-bg:#2d1615;--hi-line:#5c2421;--mid:#f5b54a;--mid-bg:#2b2112;--mid-line:#5a4318;
--lo:#5fd38d;--lo-bg:#10261a;--lo-line:#1e4a31;--shadow:none;
--s-fill:#2f4a68;--s-wash:#456a92;--s-soak:#26303b;--s-rinse:#355a47;--s-drain:#5b4b33;--s-spin:#9db8d6;--s-etc:#222831}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.55 'Pretendard','Apple SD Gothic Neo','Malgun Gothic',-apple-system,sans-serif;
-webkit-font-smoothing:antialiased;font-variant-numeric:tabular-nums;word-break:keep-all}
main{max-width:1180px;margin:0 auto;padding:0 16px 48px}
/* 상단 띠 */
.hero{background:linear-gradient(135deg,var(--navy) 0%,#13314f 100%);color:var(--on-navy);margin:16px 0 0;border-radius:18px;overflow:hidden;
box-shadow:0 8px 24px rgba(15,39,66,.18)}
.hero-top{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;padding:14px 28px;font-size:12px;color:var(--on-navy2);
border-bottom:1px solid rgba(255,255,255,.07)}
.hero-top .eb{font-weight:800;letter-spacing:.06em;color:#fff}
.hero-top .dot{width:3px;height:3px;border-radius:50%;background:var(--on-navy2)}
.hero-top .visit{margin-left:auto;display:flex;align-items:center;gap:8px;padding:4px 12px;border-radius:999px;background:rgba(255,255,255,.08);font-size:12px}
.hero-top .visit b{color:#fff;font-size:14px}
.hero-main{display:grid;grid-template-columns:minmax(0,1fr) 260px;gap:28px;align-items:center;padding:22px 28px 24px}
.model{display:flex;align-items:center;gap:8px;font-size:14px;color:var(--on-navy2)}
.model b{color:#fff;font-size:15px;font-weight:700;letter-spacing:.02em}
.code{display:inline-flex;align-items:center;height:22px;padding:0 9px;border-radius:6px;background:#fff;color:var(--navy);font-weight:900;font-size:13px}
.cl{margin-top:16px;font-size:12px;font-weight:600;letter-spacing:.04em;color:var(--on-navy2)}
.cause{font-size:30px;line-height:1.22;font-weight:900;color:#fff;margin-top:4px;letter-spacing:-.01em}
.conf{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:12px;font-size:12px;color:var(--on-navy2)}
.conf .cp{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;background:rgba(255,255,255,.1);color:#fff;font-weight:700;font-size:12px}
.conf .cp i{display:inline-block;width:56px;height:5px;border-radius:3px;background:rgba(255,255,255,.18);overflow:hidden}
.conf .cp i s{display:block;height:100%;background:#7fb0ff;border-radius:3px}
.urg{border-radius:14px;padding:16px 18px;background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.12)}
.urg span{display:flex;align-items:center;gap:7px;font-size:12px;font-weight:600;color:var(--on-navy2)}
.urg span::before{content:'';width:8px;height:8px;border-radius:50%;background:currentColor}
.urg b{display:block;font-size:28px;line-height:1.2;font-weight:900;margin:6px 0 4px;color:#fff}
.urg small{display:block;font-size:12px;line-height:1.5;color:var(--on-navy2)}
.urg.u-hi{background:rgba(240,68,56,.16);border-color:rgba(253,162,155,.45)}.urg.u-hi span,.urg.u-hi b{color:#ffb4ab}
.urg.u-mid{background:rgba(247,144,9,.14);border-color:rgba(254,200,75,.4)}.urg.u-mid span,.urg.u-mid b{color:#fec84b}
.urg.u-lo{background:rgba(23,178,106,.14);border-color:rgba(117,224,167,.4)}.urg.u-lo span,.urg.u-lo b{color:#75e0a7}
.facts{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));background:rgba(0,0,0,.18)}
.facts>div{padding:14px 28px 16px}.facts>div+div{border-left:1px solid rgba(255,255,255,.07)}
.facts span{display:block;font-size:11px;font-weight:600;letter-spacing:.04em;color:var(--on-navy2)}
.facts b{display:block;color:#fff;font-size:15px;font-weight:700;margin-top:4px;line-height:1.4}
.facts small{display:block;font-size:12px;color:var(--on-navy2);margin-top:2px}.facts .warn-t{color:#ffb4ab;font-weight:600}
/* 본문 2단 */
.layout{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:16px;margin-top:18px;align-items:start}
.col{display:grid;gap:16px;min-width:0}
.panel{background:var(--card);border-radius:14px;box-shadow:var(--shadow);padding:18px 20px;min-width:0;border:1px solid var(--line)}
.ph{display:flex;align-items:center;gap:8px;margin:0 0 14px}
.ph h2{margin:0;font-size:15px;font-weight:800}
.ph .n{font-size:12px;font-weight:700;color:var(--accent);background:var(--soft);border-radius:999px;padding:1px 8px}
.ph .aside{margin-left:auto;font-size:12px;color:var(--sub)}
.notice{border-radius:14px;padding:14px 16px;border:1px solid}
.notice h3{margin:0 0 6px;font-size:13px;font-weight:800}
.notice ul{margin:0;padding-left:18px}.notice li{margin:4px 0;font-size:13px}
.n-hi{background:var(--hi-bg);border-color:var(--hi-line)}.n-hi h3{color:var(--hi)}
.n-mid{background:var(--mid-bg);border-color:var(--mid-line)}.n-mid h3{color:var(--mid)}
/* 현장 점검: 선으로 이은 단계 */
.steps{list-style:none;margin:0;padding:0;counter-reset:s}
.steps>li{counter-increment:s;position:relative;display:grid;grid-template-columns:1fr 22px;gap:12px;padding:0 0 18px 44px}
.steps>li:last-child{padding-bottom:0}
.steps>li::before{content:counter(s);position:absolute;left:0;top:-1px;width:28px;height:28px;border-radius:50%;background:var(--navy);color:#fff;
display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:800}
.steps>li::after{content:'';position:absolute;left:13px;top:30px;bottom:2px;width:2px;background:var(--line)}
.steps>li:last-child::after{display:none}
.steps>li.basic::before{background:var(--accent)}
.steps b.q{font-size:15px;font-weight:700}
.steps>li>input{width:20px;height:20px;margin:3px 0 0;accent-color:var(--navy)}
.br{display:grid;grid-template-columns:52px 1fr;gap:8px;align-items:baseline;margin-top:6px;font-size:14px;color:var(--ink2);line-height:1.5}
.br .k{font-size:11px;font-weight:800;padding:2px 0;border-radius:5px;text-align:center}
.br.y .k{background:var(--lo-bg);color:var(--lo)}.br.n .k{background:var(--soft);color:var(--sub)}
.br.y b{color:var(--ink);font-weight:700}.br .to{color:var(--sub);margin:0 4px}
.steps details{margin-top:6px}.steps details summary{cursor:pointer;font-size:13px;color:var(--accent);font-weight:600}
.evlog{margin:12px 0 0;padding:0;list-style:none;font-size:13px}.evlog li{display:flex;gap:10px;padding:5px 0;border-top:1px solid var(--line)}
.evlog .tm{font-weight:800;min-width:44px;font-variant-numeric:tabular-nums}.evlog .st{color:var(--sub);min-width:36px}
.hyp.low h3{font-size:14px;font-weight:600;color:var(--ink2)}.hyp.low{padding:8px 0}
.chip{display:inline-block;font-size:11px;font-weight:700;padding:1px 7px;border-radius:999px;background:var(--soft);color:var(--sub);margin-left:6px;vertical-align:2px}
.sub{margin:6px 0 0;padding:10px 12px 10px 28px;background:var(--soft);border-radius:10px;font-size:13px;color:var(--ink2)}.sub li{margin:2px 0}
.repro{margin-top:16px;padding:12px 14px;border-radius:10px;background:var(--soft);font-size:13px}
.repro b{display:block;margin-bottom:2px}.repro ul{margin:0;padding-left:18px}
/* 원인 순위 */
.hyp{display:grid;grid-template-columns:32px 1fr auto;gap:2px 12px;align-items:center;padding:12px 0;border-top:1px solid var(--line)}
.ph+.hyp{border-top:0;padding-top:0}
.rk{grid-row:1/span 3;align-self:start;width:32px;height:32px;border-radius:10px;background:var(--soft);color:var(--sub);font-weight:800;
display:flex;align-items:center;justify-content:center}
.hyp.first .rk{background:var(--navy);color:#fff}
.hyp h3{margin:0;font-size:15px}.hyp.first h3{font-size:16px}
.meter{grid-column:2/4;display:flex;align-items:center;gap:10px}
.bar{flex:1;height:8px;background:var(--soft);border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;background:var(--line2);border-radius:4px}
.hyp.first .bar i{background:var(--accent)}
.meter em{font-style:normal;font-size:12px;color:var(--sub);min-width:30px;text-align:right}
.ev{grid-column:2/4;margin:6px 0 0;padding:0;list-style:none;font-size:13px;color:var(--ink2)}.ev li{margin:2px 0;padding-left:12px;position:relative}
.ev li::before{content:'';position:absolute;left:0;top:.65em;width:5px;height:5px;border-radius:50%;background:var(--line2)}
.ev li.con{color:var(--sub)}.ev li.con::before{background:transparent;border:1px solid var(--sub)}
.hp{grid-column:2/4;font-size:12px;color:var(--sub);margin-top:4px}
details.more{grid-column:2/4;margin-top:2px}details.more summary{cursor:pointer;font-size:12px;color:var(--accent);font-weight:600}details.more .ev{margin-top:2px}
.pill{display:inline-block;font-size:12px;font-weight:800;padding:2px 9px;border-radius:999px;white-space:nowrap;background:var(--soft);color:var(--ink2)}
.p-hi{background:var(--hi-bg);color:var(--hi)}.p-mid{background:var(--mid-bg);color:var(--mid)}.p-lo{background:var(--lo-bg);color:var(--lo)}
.t-hi{color:var(--hi)}.t-mid{color:var(--mid)}.t-lo{color:var(--lo)}
/* 오른쪽 칸 */
.quote{margin:0;padding:0;list-style:none}.quote li{background:var(--soft);border-radius:12px 12px 12px 4px;padding:9px 12px;margin:0 0 8px;font-size:14px}
.clip{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;padding:10px 0;border-top:1px solid var(--line)}
.ph+.clip{border-top:0;padding-top:0}
.clip .tm{font-weight:900;font-size:16px;color:var(--navy)}@media (prefers-color-scheme:dark){.clip .tm{color:var(--accent)}}
.clip .why{font-weight:700;font-size:13px;align-self:center}
.clip .meta,.clip audio,.clip .file{grid-column:1/-1}
.clip .meta{font-size:12px;color:var(--sub)}
audio{width:100%;height:32px;display:block;margin-top:4px}
.file{font-size:11px;color:var(--sub)}
.hist{margin:0;padding:0;list-style:none}.hist li{padding:8px 0;border-top:1px solid var(--line);font-size:13px}.hist li:first-child{border-top:0;padding-top:0}
.hist .d{font-weight:700}.hist .r{display:block;font-weight:600;color:var(--ink)}
.ok{color:var(--lo);font-weight:700}.bad{color:var(--hi);font-weight:800}.hold{color:var(--sub)}
.muted{color:var(--sub);font-size:13px}.small{font-size:13px;color:var(--ink2)}
/* ThinQ 로그 */
.stats{display:flex;flex-wrap:wrap;gap:6px 28px;margin:0 0 4px}
.stats div{font-size:12px;color:var(--sub)}.stats b{display:block;font-size:18px;color:var(--ink);font-weight:800}.stats .t-hi b{color:var(--hi)}
.tl{position:relative;margin:54px 0 4px}
.track{position:relative;height:28px;background:var(--s-etc);border-radius:6px;overflow:visible}
.seg{position:absolute;top:0;bottom:0;border-right:2px solid var(--card);font-size:11px;font-weight:600;color:var(--ink);
display:flex;align-items:center;justify-content:center;overflow:hidden;white-space:nowrap}
.st-spin{color:#fff}@media (prefers-color-scheme:dark){.st-spin{color:#0b0e12}}
.st-fill{background:var(--s-fill)}.st-wash{background:var(--s-wash)}.st-soak{background:var(--s-soak)}
.st-rinse{background:var(--s-rinse)}.st-drain{background:var(--s-drain)}.st-spin{background:var(--s-spin)}
.mk{position:absolute;top:-24px;bottom:-4px;width:0;border-left:2px dashed var(--ink2)}
.mk span{position:absolute;top:0;left:4px;font-size:11px;white-space:nowrap;color:var(--ink2);font-weight:700}
.mk.stop{border-left:2px solid var(--hi)}.mk.stop span{color:var(--hi)}.mk.end span{left:auto;right:4px}
.axis{display:flex;justify-content:space-between;font-size:11px;color:var(--sub);margin-top:4px}
.legend{display:flex;flex-wrap:wrap;gap:2px 12px;font-size:11px;color:var(--sub);margin-top:6px}
.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.trend{display:flex;align-items:center;gap:14px;margin-top:14px;padding-top:12px;border-top:1px solid var(--line)}
.trend svg{flex:0 0 auto;color:var(--accent)}.trend .val{font-size:13px;color:var(--ink2)}.trend .lbl{display:block;font-size:12px;color:var(--sub)}
.audio-strip{display:flex;height:30px;overflow:hidden;border-radius:5px;background:var(--s-etc);margin-top:12px}
.audio-strip span{flex:1;min-width:0;border-right:2px solid var(--card);display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;white-space:nowrap}
.audio-chart{margin-top:14px;padding-top:12px;border-top:1px solid var(--line)}
.audio-chart svg{width:100%;height:auto;display:block;color:var(--accent)}.audio-chart .guide{stroke:var(--line2);stroke-width:1}.audio-chart .line{fill:none;stroke:currentColor;stroke-width:2}.audio-chart circle{fill:currentColor}.audio-chart text{fill:var(--sub);font-size:10px}
.audio-chart .caption{font-size:12px;color:var(--sub);margin:0 0 6px}.audio-details{margin-top:12px}
/* 표 */
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:8px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;font-weight:700;color:var(--sub);white-space:nowrap}
td.num,th.num{text-align:right}td.nw{white-space:nowrap}tr.total td{font-weight:800}
.wrap{overflow-x:auto}
.kv{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:13px;margin:0 0 10px;color:var(--sub)}.kv b{color:var(--ink)}
/* 방문 결과 */
.full{margin-top:16px}
.vform fieldset{border:0;border-bottom:1px solid var(--line);margin:0;padding:10px 0}
.vform legend{font-size:12px;color:var(--sub);font-weight:700;padding:0;margin-bottom:6px;float:left;width:100%}
.opt{display:inline-flex;align-items:center;gap:6px;margin:3px 8px 3px 0;font-size:14px;padding:5px 10px;border:1px solid var(--line2);border-radius:8px;cursor:pointer}
.opt:has(input:checked){border-color:var(--navy);background:var(--soft);font-weight:700}
.opt input{accent-color:var(--navy);margin:0}
.vform input[type=text],.vform textarea{width:100%;margin-top:6px;padding:8px 10px;border:1px solid var(--line2);border-radius:8px;background:var(--card);color:var(--ink);font:inherit;font-size:14px}
.vbar{display:flex;align-items:center;gap:14px;padding-top:14px}
.vbar button{font:inherit;font-weight:800;padding:10px 20px;background:var(--navy);color:#fff;border:0;border-radius:10px;cursor:pointer}
.vmsg{font-size:13px;color:var(--sub)}.vmsg.ok{color:var(--lo)}.vmsg.bad{color:var(--hi)}
.foot{margin-top:16px;font-size:12px;color:var(--sub)}.foot summary{cursor:pointer}.foot div{margin-top:3px}
/* KPI 페이지 등 다른 페이지가 쓰는 기본 요소 */
.top{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;font-size:13px;color:var(--sub);padding:20px 0 8px;border-bottom:2px solid var(--ink)}
.top strong{color:var(--ink)}h1{font-size:22px;margin:14px 0 0}
@media (max-width:960px){.layout{grid-template-columns:1fr}.facts{grid-template-columns:repeat(2,minmax(0,1fr))}
.facts>div:nth-child(3){border-left:0}.facts>div:nth-child(n+3){border-top:1px solid rgba(255,255,255,.07)}}
@media (max-width:640px){.hero-top,.hero-main{padding-left:18px;padding-right:18px}.facts>div{padding-left:18px;padding-right:18px}
.hero-main{grid-template-columns:1fr;gap:16px}.cause{font-size:24px}.hero-top .visit{margin-left:0}}
@media (max-width:480px){
  :root{--ink:#142f45;--ink2:#294859;--sub:#3a5c70;--line:#d5e9f0;--line2:#bbdce7;--card:#fff;--soft:#edf8fb;
  --navy:#124f70;--navy2:#176786;--on-navy:#f0fcff;--on-navy2:#e4f7fb;--accent:#14668d}
  body{background:linear-gradient(155deg,#bceaf8,#e2f9f1 42%,#f1f6fb 65%);overflow-wrap:anywhere;font-size:15px;line-height:1.65}
  main{padding:0 10px 24px}.hero{margin-top:10px;background:linear-gradient(140deg,#124668,#116780 70%,#17766e);box-shadow:0 10px 22px #154a641f}
  .hero-top,.hero-main,.facts>div{padding-left:12px;padding-right:12px}
  .hero-main{padding-block:16px}.cause{font-size:22px;line-height:1.35}
  .hero-top{font-size:13px}.conf,.urg small,.facts small{font-size:13px;line-height:1.5}
  .facts span{font-size:12px}.facts b{font-size:15px}
  .layout>*{min-width:0}.layout,.col{gap:12px}.panel{overflow:auto;padding:15px 13px;border-radius:18px;box-shadow:0 6px 18px #194d6910}audio{max-width:100%}
  .ph{flex-wrap:wrap;gap:4px 8px;margin-bottom:12px}.ph h2{font-size:17px}.ph .aside{flex-basis:100%;margin-left:0}
  .steps>li{grid-template-columns:minmax(0,1fr) 24px;gap:8px;padding:10px 8px 10px 38px;background:var(--soft);border-radius:12px}
  .steps>li+li{margin-top:9px}.steps>li:last-child{padding-bottom:10px}
  .steps>li::before{left:8px;top:11px;width:23px;height:23px}.steps>li::after{display:none}
  .steps b.q{font-size:15px;line-height:1.45}.steps>li>input{width:22px;height:22px}
  .br{grid-template-columns:minmax(0,1fr);gap:2px;line-height:1.55;margin-top:8px}.br .k{justify-self:start;padding-inline:6px}
  .notice h3{font-size:15px}.notice li,.repro,.sub{font-size:14px}
}
@media print{:root{--page:#fff;--shadow:none}body{font-size:12px}main{max-width:none;padding:0}.hero{margin:0;border-radius:0}
audio,.vbar,.foot details{display:none}.layout{grid-template-columns:1fr 300px}.panel,.notice{break-inside:avoid}
.hero,.urg,.notice,.pill,.steps>li::before,.rk,.bar i{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""

STAGE_CLASS = {"급수": "fill", "세탁": "wash", "불림": "soak", "헹굼": "rinse", "배수": "drain", "탈수": "spin"}
LEVEL = {"긴급": "hi", "높음": "hi", "보통": "mid", "중간": "mid", "낮음": "lo"}
RESULT = {"unresolved": "해결 안 됨", "tried_failed": "해결 안 됨", "resolved": "해결", "skipped": "건너뜀", "not_done": "안 함",
          "notified": "알림으로 안내함 · 결과 미확인", "unknown": "결과 미확인"}


def prob(c):
    return f" {c['sound_prob']:.0%}" if c.get("sound_prob") is not None else ""


def player(name):
    """out/clips 에 원본 클립이 있으면 재생 버튼, 없으면 파일명."""
    if os.path.exists(os.path.join(OUT, "clips", name)):
        src = html.escape("clips/" + name, quote=True)
        return f"<audio controls preload='none' src='{src}' title='{html.escape(name, quote=True)}'></audio>"
    return "<div class='file'>재생 파일 없음</div>"


def _sec(mmss):
    m, s = mmss.split(":")
    return int(m) * 60 + int(s)


def _segments(stages):
    """'급수 00:00~03:40' → (단계, 시작초, 끝초)."""
    out = []
    for x in stages:
        name, _, span = x.partition(" ")
        a, _, b = span.partition("~")
        try:
            out.append((name, _sec(a), _sec(b)))
        except ValueError:
            continue
    return out


def _source(text):
    """근거 문장의 출처: 소리 분석 / 고객 상담 / ThinQ 로그."""
    if text.startswith("소리"):
        return "소리", text.split(":", 1)[-1].strip()
    if any(k in text for k in ("고객", "상담", "자가조치")):
        return "상담", text
    return "로그", text


def _plain(text):
    """화면용: 매뉴얼 문서번호·쪽수 표기를 뺀다 (JSON에는 그대로 남는다)."""
    return re.sub(r"\s*\([^()]*PDF[^()]*\)", "", text).strip()


def _timeline_html(t, clips, e):
    segs = _segments(t["course_stages"])
    if not segs:
        return ""
    end = max(b for _, _, b in segs) or 1
    pct = lambda x: f"{min(max(x / end * 100, 0), 100):.2f}%"
    bars = []
    for name, a, b in segs:
        w = (b - a) / end * 100
        label = e(name) if w >= 6 else ""
        bars.append(f"<div class='seg st-{STAGE_CLASS.get(name, 'etc')}' style='left:{pct(a)};width:{w:.2f}%' title='{e(name)} {a // 60:02d}:{a % 60:02d}~{b // 60:02d}:{b % 60:02d}'>{label}</div>")
    pins = [(c["t"], f"녹음 {c['mmss']}", "") for c in clips]
    if t["stopped_at"]:
        stop = t["stopped_at"].split(" ")[0]
        try:
            pins.append((_sec(stop), f"정지 {stop}", " stop"))
        except ValueError:
            pass
    # 가까운 표시끼리는 라벨을 한 줄씩 위로 올려 겹치지 않게 한다.
    marks, last, tier = [], None, 0
    for at, label, cls in sorted(pins, key=lambda p: (p[0], p[2] == " stop")):
        tier = tier + 1 if last is not None and at - last < end * 0.12 else 0
        edge = " end" if at / end > 0.88 else ""
        marks.append(f"<div class='mk{cls}{edge}' style='left:{pct(at)};top:{-24 - tier * 15}px'><span>{e(label)}</span></div>")
        last = at
    used = []
    for name, _, _ in segs:
        if name not in used:
            used.append(name)
    legend = "".join(f"<span><i class='st-{STAGE_CLASS.get(n, 'etc')}'></i>{e(n)}</span>" for n in used)
    return (f"<div class='tl'><div class='track'>{''.join(bars)}{''.join(marks)}</div></div>"
            f"<div class='axis'><span>00:00</span><span>{end // 60:02d}:{end % 60:02d}</span></div>"
            f"<div class='legend'>{legend}</div>")


def _sparkline(trend):
    vals = [x["spin_vibration_g"] for x in trend]
    if len(vals) < 2:
        return ""
    w, h, pad = 220, 48, 4
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, hi * 0.5) or 1  # 작은 흔들림이 큰 변화처럼 보이지 않도록 세로 폭에 하한을 둔다
    lo = min(lo, hi - span)
    pts = [(pad + i * (w - 2 * pad) / (len(vals) - 1), h - pad - (v - lo) / span * (h - 2 * pad)) for i, v in enumerate(vals)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    change = (vals[-1] - vals[0]) / vals[0] * 100 if vals[0] else 0
    cls = "bad" if change >= 20 else "ok" if change <= 5 else ""
    return ("<div class='trend'>"
            f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}' role='img' aria-label='주간 탈수 진동 추세'>"
            f"<polyline points='{line}' fill='none' stroke='currentColor' stroke-width='2'/>"
            f"<circle cx='{pts[-1][0]:.1f}' cy='{pts[-1][1]:.1f}' r='3.5' fill='currentColor'/></svg>"
            f"<div class='val'><span class='lbl'>주간 탈수 진동 ({len(vals)}주)</span>"
            f"{vals[0]:.2f}g → <b>{vals[-1]:.2f}g</b> <span class='{cls}'>({change:+.0f}%)</span></div></div>")


OUTCOMES = (("fixed", "수리 완료"), ("parts_pending", "부품 대기 (재방문 예정)"), ("not_fixed", "수리 못 함"), ("no_fault", "이상 없음"))
REPRO = (("yes", "재현됨"), ("no", "재현 안 됨"), ("na", "확인 안 함"))
FORM_JS = """
<script>
(function(){
  var f=document.getElementById('visit');if(!f)return;
  f.addEventListener('submit',function(ev){
    ev.preventDefault();
    var msg=document.getElementById('visit-msg'),fd=new FormData(f);
    var body={cause_id:fd.get('cause_id')||'',cause_text:(fd.get('cause_text')||'').trim(),
      parts_replaced:fd.getAll('parts'),reproduced:fd.get('reproduced')||'',outcome:fd.get('outcome')||'',
      note:(fd.get('note')||'').trim()};
    msg.className='vmsg';msg.textContent='저장 중…';
    fetch(f.getAttribute('data-endpoint'),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
      .then(function(r){return r.json().then(function(j){return [r.ok,j];});})
      .then(function(x){if(x[0]){msg.className='vmsg ok';msg.textContent='저장했습니다 · '+x[1].visit.recorded_at.slice(0,16).replace('T',' ');}
        else{msg.className='vmsg bad';msg.textContent=x[1].error||'저장하지 못했습니다.';}})
      .catch(function(){msg.className='vmsg bad';msg.textContent='서버에 연결하지 못했습니다. 잠시 후 다시 저장해 주세요.';});
  });
})();
</script>"""


def _visit_form(r, e):
    """방문 결과 기록: 확인한 원인, 교체 부품, 재현 여부, 결과. 같은 기기 다음 상담의 리포트에 반영된다."""
    vf = r["visit_form"]
    saved = vf.get("saved") or {}
    chk = lambda cond: " checked" if cond else ""
    causes = [(h["id"], h["cause"]) for h in r["hypotheses"]] + [("other", "기타 (직접 입력)")]
    parts, seen = [], set()
    for h in r["hypotheses"]:
        for p in h["parts"]:
            if p["code"] not in seen:
                seen.add(p["code"])
                parts.append((p["code"], p["name"]))
    radio = lambda name, opts, cur: "".join(
        f"<label class='opt'><input type='radio' name='{name}' value='{e(v)}'{chk(cur == v)} required> {e(t)}</label>" for v, t in opts)
    note = (f"<span class='vmsg ok'>저장된 기록 · {e((saved.get('recorded_at') or '')[:16].replace('T', ' '))}</span>"
            if saved else "<span class='vmsg'></span>")
    return ("<section class='panel'><div class='ph'><h2>방문 결과 기록</h2><span class='aside'>저장하면 같은 기기의 다음 리포트에 반영</span></div>"
            f"<form id='visit' class='vform' data-endpoint='{e(vf['endpoint'])}'>"
            f"<fieldset><legend>확인한 원인</legend>{radio('cause_id', causes, saved.get('cause_id'))}"
            f"<input type='text' name='cause_text' maxlength='100' placeholder='기타일 때 원인' value='{e(saved.get('cause_text') or '')}'></fieldset>"
            "<fieldset><legend>교체한 부품</legend>" + ("".join(
                f"<label class='opt'><input type='checkbox' name='parts' value='{e(c)}'{chk(c in (saved.get('parts_replaced') or []))}> {e(n)}</label>"
                for c, n in parts) or "<span class='muted'>후보 부품 없음</span>") + "</fieldset>"
            f"<fieldset><legend>현장 재현</legend>{radio('reproduced', REPRO, saved.get('reproduced'))}</fieldset>"
            f"<fieldset><legend>결과</legend>{radio('outcome', OUTCOMES, saved.get('outcome'))}</fieldset>"
            f"<fieldset><legend>메모</legend><textarea name='note' maxlength='500' rows='3' placeholder='고객 설명 내용, 다음 방문 시 참고할 점'>{e(saved.get('note') or '')}</textarea></fieldset>"
            f"<div class='vbar'><button type='submit'>방문 결과 저장</button><span id='visit-msg'>{note}</span></div></form></section>" + FORM_JS)


def to_html(r):
    """작업지시서형: 상단 띠(결론) → 왼쪽(현장 순서·원인·로그·비용) / 오른쪽(경고·고객·녹음·이력) → 방문 결과."""
    e = lambda x: html.escape(str(x if x is not None else "-"))
    s, sv, t = r["summary"], r["service"], r["thinq"]
    w, est = sv["warranty"], sv["estimate"]
    u = LEVEL.get(s["urgency"], "mid")
    code_c, code_t = s["error_code_customer"], s["error_code_thinq"]
    code = code_t or code_c
    panel = lambda title, body, aside="", n=None: (
        "<section class='panel'><div class='ph'><h2>" + title + "</h2>" + (f"<span class='n'>{n}</span>" if n is not None else "")
        + (f"<span class='aside'>{aside}</span>" if aside else "") + "</div>" + body + "</section>")
    parts = r["parts_to_bring"]
    if est["range"]:
        lo_, hi_ = est["range"]
        cost = "무상" if est.get("free") else (f"{lo_:,}원" if lo_ == hi_ else f"{lo_:,}~{hi_:,}원")
    else:
        cost = "-"
    top = r["hypotheses"][0]
    lack = [p for p in parts if not p["stock_ok"]]

    # 상단 띠: 결론
    top_score = max(min(float(top.get("score") or 0), 1), 0)
    sound_fact = "<br>".join(f"{e(g['sound'])} {g['repeat_count']}회" for g in r.get("sound_groups") or [])
    part_lines = "<br>".join(e(p["name"]) + (f" × {p['qty']}" if p["qty"] > 1 else "") for p in parts) or "없음"
    hero = (f"<header class='hero'><div class='hero-top'><span class='eb'>기사 방문 전 리포트</span><span class='dot'></span>"
            f"<span>{'' if r.get('source') == 'uc2_sound' else '상담 '}{e(r['case_id'])}</span>"
            + (f"<span class='dot'></span><span>연락처 <b style='color:#fff'>{e(s['callback_phone'])}</b></span>" if s.get("callback_phone") else "")
            + f"<span class='visit'>희망 방문 <b>{e((s['preferred_visit_at'] or '-').replace('T', ' ')[:16])}</b></span></div>"
            "<div class='hero-main'><div>"
            f"<div class='model'><b>{e(s['model'] or '모델 미확인')}</b><span class='code'>{e(code) if code else '코드 없음'}</span></div>"
            f"<div class='cl'>먼저 확인할 원인</div><div class='cause'>{e(s['top_cause'])}</div>"
            f"<div class='conf'><span class='cp'>사전 점수 {top_score:.2f}<i><s style='width:{top_score * 100:.0f}%'></s></i></span>"
            "<span>원인은 현장 점검 후 확정합니다.</span></div></div>"
            f"<div class='urg u-{u}'><span>긴급도</span><b>{e(s['urgency'])}</b><small>{e(s['urgency_reason'])}</small></div></div>"
            "<div class='facts'>"
            f"<div><span>지참 부품</span><b>{part_lines}</b>"
            + (f"<small class='warn-t'>재고 부족 {len(lack)}건 · 사전 발주</small>" if lack else ("" if parts else "<small>현장 점검 우선</small>")) + "</div>"
            f"<div><span>예상 비용</span><b>{e(cost)}</b><small>보증 {e(w['status'])}</small></div>"
            + (f"<div><span>감지된 소리</span><b>{sound_fact}</b>"
               f"<small>세탁 {len(r.get('sound_session_ids') or [])}회 기록</small></div>" if r.get("sound_groups")
               else f"<div><span>정지 시점</span><b>{e(t['stopped_at'] or '정지 기록 없음')}</b></div>")
            + (f"<div><span>사용 기간</span><b>{w['months']}개월</b><small>구매 {e(s.get('purchase_date'))}</small></div>"
               if w["months"] is not None else "<div><span>사용 기간</span><b>구매일 미확인</b><small>현장에서 확인</small></div>")
            + "</div></header>")

    # 왼쪽: 현장 점검 순서
    todo = [i for i in (r.get("official") or {}).get("items") or [] if i.get("state") in ("not_offered", "not_done")]
    steps = []
    for st in r.get("tree") or [{"check": x, "found": None, "then": None, "else": None} for x in r["onsite_checks"]]:
        if st.get("official"):
            items = "".join(f"<li>{e(i['question'])}</li>" for i in todo[:5]) + ("<li>…</li>" if len(todo) > 5 else "")
            steps.append(f"<li class='basic'><div><b class='q'>고객이 아직 안 해본 기본 점검{(' ' + str(len(todo)) + '개') if todo else ''}</b>"
                         + (f"<details><summary>항목 보기</summary><ul class='sub'>{items}</ul></details>" if todo else "")
                         + "<div class='br y'><span class='k'>해결되면</span><span>고객에게 자가조치 안내 후 종료</span></div></div>"
                         "<input type='checkbox' aria-label='완료'></li>")
            continue
        chip = f"<span class='chip'>원인 {st['rank'] + 1}</span>" if st.get("rank") is not None else ""
        br = ""
        if st.get("found"):
            br = (f"<div class='br y'><span class='k'>해당하면</span><span><b>{e(st['found'])}</b><span class='to'>→</span>{e(st['then'])}</span></div>"
                  f"<div class='br n'><span class='k'>해당 없으면</span><span>{e(st['else'])}</span></div>")
        steps.append(f"<li><div><b class='q'>{e(st['check'])}</b>{chip}{br}</div><input type='checkbox' aria-label='완료'></li>")
    body = "<ol class='steps'>" + "".join(steps) + "</ol>"
    if r["reproduce"]:
        body += "<div class='repro'><b>현장 재현 방법</b><ul>" + "".join(f"<li>{e(x)}</li>" for x in r["reproduce"]) + "</ul></div>"
    left = [panel("현장 점검 순서", body, "위에서부터 확인해 주세요.", len(steps))]

    # 왼쪽: 추정 원인
    hyps = []
    for i, h in enumerate(r["hypotheses"]):
        detail = h["evidence_detail"] if "evidence_detail" in h else [dict(zip(("src", "text"), _source(x))) for x in h["evidence"]]
        pos = [d for d in detail if not d["text"].startswith("반대 근거")]
        texts = [_plain(d["text"]) for d in pos if d.get("src") != "매뉴얼"] or [_plain(d["text"]) for d in pos]
        con = [_plain(d["text"]) for d in h.get("against", [])]
        lv = LEVEL.get(h["confidence"], "mid")
        score = max(min(float(h.get("score") or 0), 1), 0)
        low = i > 0 and lv == "lo"
        shown = [] if low else ([(x, "") for x in texts[:2]] or [(x, " class='con'") for x in con[:1]])
        hidden = ([(x, "") for x in texts] + [(x, " class='con'") for x in con]) if low else \
            [(x, "") for x in texts[2:]] + [(x, " class='con'") for x in (con if texts else con[1:])]
        hp = ", ".join(p["name"] for p in h["parts"])
        hyps.append(f"<div class='hyp{' first' if i == 0 else ''}{' low' if low else ''}'><span class='rk'>{i + 1}</span>"
                    f"<h3>{e(h['cause'])}</h3><span class='pill p-{lv}'>{e(h['confidence'])}</span>"
                    f"<div class='meter'><div class='bar'><i style='width:{score * 100:.0f}%'></i></div><em>{score:.2f}</em></div>"
                    + ("<ul class='ev'>" + "".join(f"<li{c}>{e(x)}</li>" for x, c in shown) + "</ul>" if shown else "")
                    + (f"<details class='more'><summary>근거 {len(hidden)}개 {'보기' if low else '더 보기'}</summary><ul class='ev'>"
                       + "".join(f"<li{c}>{e(x)}</li>" for x, c in hidden) + "</ul></details>" if hidden else "")
                    + (f"<div class='hp'>관련 부품 · {e(hp)}</div>" if hp else "") + "</div>")
    left.append(panel("의심되는 원인", "".join(hyps), "먼저 확인할 항목부터", len(hyps)))

    # 왼쪽: 소리 감지 기록 (UC2)
    if r.get("sound_groups") and not r.get("sound_analysis"):
        st_ko = {"soak": "불림", "inlet": "급수", "wash": "세탁", "spin": "탈수", "unknown": "미확인"}
        left.append(panel("소리 감지 기록", "<div class='wrap'><table><tr><th>소리</th><th class='num'>감지 횟수</th><th class='num'>세탁 회차</th><th>단계</th></tr>"
                          + "".join(f"<tr><td><b>{e(g['sound'])}</b></td><td class='num'>{g['repeat_count']}회</td><td class='num'>{g['sessions']}회</td>"
                                    f"<td>{e(', '.join(st_ko.get(k, k) for k in g['stage_keys']))}</td></tr>" for g in r["sound_groups"])
                          + "</table></div>", "자동 소리 감지 · 세탁 기록 " + str(len(r.get("sound_session_ids") or [])) + "건"))

    # 왼쪽: ThinQ 로그
    if r.get("sound_analysis"):
        analysis = r["sound_analysis"]
        names = {"normal": "정상·배경", "hold": "판정 보류", "coin_hits": "금속 충돌", "unbalance_knock": "탈수 치우침", "rattle_buzz": "덜덜 진동", "snag_squeal": "끽끽 마찰", "inlet_hiss": "급수 쉬익", "bearing_wear": "베어링 마모"}
        stages = {"inlet": "급수", "wash": "세탁", "spin": "탈수", "soak": "불림", "unknown": "미확인"}
        rows = []
        for index, window in enumerate(analysis.get("window_representatives") or []):
            stage = (analysis.get("stages") or [])[index:index + 1]
            stage_label = stages.get(stage[0].get("label"), stage[0].get("label")) if stage else "미확인"
            score = window.get("score")
            score_text = f"{score:.2f}" if isinstance(score, (float, int)) else "-"
            rows.append(f"<tr><td>{e(window.get('start_s'))}~{e(window.get('end_s'))}초</td><td>{e(names.get(window.get('label'), window.get('label')))}</td><td>{e(score_text)}</td><td>{e(stage_label)}</td></tr>")
        passed = [names.get(d.get("label"), d.get("label")) + f" ({d.get('count')}개 구간)" for d in analysis.get("decisions", []) if d.get("passed")]
        windows = analysis.get("window_representatives") or []
        stage_rows = analysis.get("stages") or []
        stage_css = {"inlet": "st-fill", "wash": "st-wash", "spin": "st-spin", "soak": "st-soak"}
        strip = "".join(f"<span class='{stage_css.get(stage_rows[i].get('label'), '') if i < len(stage_rows) else ''}'>"
                        f"{e(stages.get(stage_rows[i].get('label'), '미확인') if i < len(stage_rows) else '미확인')}</span>"
                        for i in range(len(windows)))
        winning = next((d for d in analysis.get("decisions", []) if d.get("passed")), None)
        label = winning.get("label") if winning else None
        points = []
        for index, window in enumerate(windows):
            value = (window.get("probabilities") or {}).get(label) if label else None
            if value is None and label and window.get("label") == label:
                value = window.get("score")
            if isinstance(value, (int, float)) and 0 <= value <= 1:
                points.append((index, value))
        width, height = 300, 110
        x = lambda i: 30 + (i + .5) * 255 / max(len(windows), 1)
        y = lambda value: 85 - value * 70
        segments = "".join(f"<line class='line' x1='{x(a):.1f}' y1='{y(v):.1f}' x2='{x(b):.1f}' y2='{y(w):.1f}'/>"
                           for (a, v), (b, w) in zip(points, points[1:]) if b == a + 1)
        circles = "".join(f"<circle cx='{x(i):.1f}' cy='{y(v):.1f}' r='3'><title>{i * 10}~{(i + 1) * 10}초: {v:.2f}</title></circle>" for i, v in points)
        chart = (f"<div class='audio-chart'><p class='caption'>{e(names.get(label, label) if label else '최종 이상음 없음')} · 10초 구간별 모델 점수 (0~1)</p>"
                 + f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='최종 소리 유형의 10초 구간별 모델 점수 그래프'>"
                 + "<line class='guide' x1='30' y1='15' x2='285' y2='15'/><line class='guide' x1='30' y1='50' x2='285' y2='50'/><line class='guide' x1='30' y1='85' x2='285' y2='85'/>"
                 + "<text x='4' y='19'>1.0</text><text x='4' y='54'>0.5</text><text x='4' y='89'>0.0</text>"
                 + segments + circles + "<text x='30' y='105'>00:00</text><text x='260' y='105'>00:50</text></svg></div>") if points else "<p class='muted'>표시할 최종 소리 유형의 점수가 없습니다.</p>"
        body = (f"<p>최종 판정: <b>{e(', '.join(passed) or '통과한 이상음 없음')}</b></p>"
                + "<p class='small'>음원 구간별 세탁 단계 추정</p><div class='audio-strip' aria-label='10초 단위 세탁 단계 추정'>" + strip + "</div>"
                + "<div class='axis'><span>00:00</span><span>00:50</span></div>" + chart
                + "<details class='audio-details'><summary>구간별 결과 보기</summary><div class='wrap'><table><tr><th>음원 구간</th><th>대표 소리</th><th>대표 점수</th><th>단계 추정</th></tr>"
                + "".join(rows) + "</table></div></details>"
                + "<p class='muted'>50초 시연 음원을 10초씩 분석한 결과입니다. 단계는 소리 기반 참고 추정이며, 점수는 고장 확률이 아닙니다. ThinQ 회전수·진동값과 실제 고장 여부는 확인되지 않았습니다.</p>")
        left.append(panel("이상 소음 분석", body, e(analysis.get("model"))))
    elif t.get("max_rpm") is None:
        left.append(panel("ThinQ 로그", f"<p class='muted' style='margin:0'>아직 연결되지 않음 · {e(t.get('note') or '로그 없음')}</p>"))
    stats = [] if t.get("max_rpm") is None else [f"<div>최대 회전<b>{t['max_rpm']:,}rpm</b></div>", f"<div>최대 진동<b>{t['max_vibration_g']:.2f}g</b></div>"]
    if t["stopped_at"]:
        stats.append(f"<div class='t-hi'>정지 시점<b>{e(t['stopped_at'])}</b></div>")
    if stats: left.append(panel("ThinQ 로그", "<div class='stats'>" + "".join(stats) + "</div>"
                      + _timeline_html(t, r["sound_clips"], e) + _sparkline(t["spin_vibration_trend"])
                      + ("<ul class='evlog'>" + "".join(f"<li><span class='tm'>{int(x['t']) // 60:02d}:{int(x['t']) % 60:02d}</span>"
                                                       f"<span class='st'>{e(x['stage'])}</span><span>{e(x['event'])}</span></li>" for x in t["events"]) + "</ul>"
                         if t.get("events") else ""), "세탁 코스 · 정지·녹음 위치" + (f" · 소리 감지와 같은 세탁 ({e(t['course_id'])})" if t.get("course_id") else "")))

    # 왼쪽: 비용
    money = (f"<div class='kv'><span>보증 <b>{e(w['status'])}</b></span>"
             + (f"<span>구매 후 <b>{w['months']}개월</b></span>" if w["months"] is not None else "") + f"<span>{e(w['note'])}</span></div>")
    if est["rows"]:
        money += ("<div class='wrap'><table><tr><th>원인</th><th class='num'>부품</th><th class='num'>기술료</th><th class='num'>출장비</th><th class='num'>합계</th></tr>"
                  + "".join(f"<tr><td>{e(x['cause'])}</td><td class='num'>{x['parts']:,}</td><td class='num'>{x['labor']:,}</td>"
                            f"<td class='num'>{x['visit']:,}</td><td class='num'><b>{x['total']:,}원</b></td></tr>" for x in est["rows"]) + "</table></div>")
    left.append(panel("보증·예상 비용", money, "고객 사전 안내용"))

    # 오른쪽: 경고 · 고객 · 녹음 · 이력
    right = []
    alerts = []
    if code_c and code_t and code_c != code_t:
        alerts.append(f"<li><b>고객이 본 코드 {e(code_c)}와 ThinQ 기록 {e(code_t)}가 다릅니다.</b> 현장에서 표시창과 기록을 함께 확인해 주세요.</li>")
    tri = r.get("triage") or {}
    if tri.get("level") == "corroborated":
        basis = {"manual": "대응 근거: 매뉴얼 에러코드 표", "assumption": "대응 근거: 시연용 가정값"}.get(tri.get("basis"))
        alerts.append(f"<li><b>소리와 ThinQ 기록이 같은 증상을 가리킵니다.</b> {e(tri['reason'].split(': ', 1)[-1])}"
                      + (f" <small>({basis})</small>" if basis else "") + "</li>")
    elif tri.get("level") == "sound_only":
        alerts.append("<li><b>ThinQ 기록에서는 같은 증상이 확인되지 않았습니다.</b> 녹음을 먼저 듣고, 고객이 들은 소리와 같은지 확인해 주세요.</li>")
    for f in r["revisit"]["flags"]:
        head, _, tail = f.partition(" → ")
        alerts.append(f"<li><b>{e(head)}</b>" + (f" — {e(tail)}" if tail else "") + "</li>")
    for p in lack:
        alerts.append(f"<li><b>{e(p['name'])} 센터 재고 {p['stock']}개</b> — 방문 전 사전 발주</li>")
    bad = [c for c in r["sound_clips"] if c["stage_match"] is False]
    if bad:
        alerts.append(f"<li><b>로그와 소리 단계가 다른 녹음 {len(bad)}건</b> — 녹음을 먼저 들어 보세요</li>")
    if alerts:
        right.append("<section class='notice n-hi'><h3>방문 전 꼭 확인</h3><ul>" + "".join(alerts) + "</ul></section>")
    tried = r["self_fix_tried"]
    if tried:
        right.append("<section class='notice n-mid'><h3>고객에게 안내했거나 고객이 해본 조치</h3><ul>"
                     + "".join(f"<li>{e(a['instruction'])} <span class='muted'>· {e(RESULT.get(a['result'], a['result']))}</span></li>" for a in tried)
                     + "</ul></section>")
    sym = ("<ul class='quote'>" + "".join(f"<li>{e(x)}</li>" for x in s["symptom_customer"]) + "</ul>"
           if s["symptom_customer"] else "<p class='muted'>기록 없음</p>")
    if not tried:
        sym += "<p class='muted' style='margin:0'>고객이 해본 자가조치 없음</p>"
    right.append(panel("고객 증상", sym, "고객 표현 그대로"))
    if r["sound_clips"]:
        def match(c):
            if c.get("stage_text"):
                return f"<span class='hold'>{e(c['stage_text'])}</span>"
            if c["stage_match"] is None:
                return "<span class='hold'>판정 보류</span>"
            return "<span class='ok'>단계 일치</span>" if c["stage_match"] else "<span class='bad'>단계 불일치</span>"
        clips = "".join(f"<div class='clip'><span class='tm'>{e(c['mmss'])}</span><span class='why'>{e(c['reason'])} · {match(c)}</span>"
                        f"<div class='meta'>{e(c['pattern'])}</div>{player(c['clip'])}</div>" for c in r["sound_clips"])
    else:
        clips = "<p class='muted'>첨부된 녹음이 없습니다.</p>"
    right.append(panel("녹음", clips, ("소리 감지 녹음 구간" if r.get("source") == "uc2_sound" else "시연용 공개 녹음") if r["sound_clips"] else "", len(r["sound_clips"])))
    hist = r["revisit"]["history"]
    right.append(panel("같은 기기 이전 상담", "<ul class='hist'>" + "".join(
        f"<li><span class='d'>{e(x['date'])}</span> · {e(x['code']) if x.get('code') not in (None, '', '-') else '코드 없음'} · {e(' / '.join(x['symptoms']))}<span class='r'>{e(x['visit_result'])}</span></li>"
        for x in hist) + "</ul>" if hist else "<p class='muted' style='margin:0'>이전 상담 없음</p>"))
    if r["similar_cases"]:
        right.append(panel("비슷한 고객 사례", "<details class='more' style='margin:0'><summary>" + f"{len(r['similar_cases'])}건 보기</summary><ul class='hist'>"
                           + "".join(f"<li><span class='d'>{e(c.get('platform', ''))}</span> · {e(c['persona'])} · 유사도 {c['similarity']:.2f}"
                                     f"<span class='muted'>{e(c['snippet'])}…</span></li>" for c in r["similar_cases"]) + "</ul></details>"))

    out = [hero, "<div class='layout'><div class='col'>" + "".join(left) + "</div><aside class='col'>" + "".join(right) + "</aside></div>"]
    if r.get("visit_form"):
        out.append("<div class='full'>" + _visit_form(r, e) + "</div>")
    out.append("<div class='foot'><details><summary>한 줄 브리핑 (배정 알림 문구)</summary>" + "".join(f"<div>{e(x)}</div>" for x in r["brief"])
               + f"</details><div>{e(r['data_note'])} 부품 재고·비용·이상음 특징도 시연용 가정값입니다.</div></div>")
    return ("<!doctype html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>기사 방문 전 리포트 · {e(s['model'])}</title><style>{CSS}</style></head><body><main>" + "".join(out) + "</main></body></html>")

def save(rep, name):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2, default=str)
    with open(os.path.join(OUT, f"{name}.html"), "w", encoding="utf-8") as f:
        f.write(to_html(rep))
