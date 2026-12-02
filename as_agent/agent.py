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
# 정비 작업지시서처럼 읽히도록: 결론 → 주의 → 원인 근거 → 현장 순서 → 로그·소리 → 비용.
# 색은 긴급도·경고에만 쓰고, 나머지는 선과 굵기로 위계를 만든다.
CSS = """
:root{--ink:#16181b;--ink2:#3b3f45;--sub:#6b7078;--line:#e4e5e8;--line2:#c9ccd1;--bg:#fff;--soft:#f6f6f7;
--hi:#b3261e;--hi-bg:#fbeceb;--mid:#a15c00;--mid-bg:#fdf3e4;--lo:#2f6b3f;--lo-bg:#ebf4ed;
--s-fill:#b9cde0;--s-wash:#8fa9c4;--s-soak:#d5dbe2;--s-rinse:#a9c3b4;--s-drain:#c9b79b;--s-spin:#4f6378;--s-etc:#dfe1e4}
@media (prefers-color-scheme:dark){:root{--ink:#eceef1;--ink2:#c8ccd2;--sub:#9aa0a8;--line:#2e3136;--line2:#454a52;--bg:#141619;--soft:#1c1f23;
--hi:#ff8a80;--hi-bg:#3a1f1d;--mid:#f0b45c;--mid-bg:#382a14;--lo:#86c99a;--lo-bg:#1b2e21;
--s-fill:#3c5168;--s-wash:#4f6a86;--s-soak:#2c333b;--s-rinse:#3e5a4a;--s-drain:#5b4e3a;--s-spin:#9db3c9;--s-etc:#2a2d31}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 'Pretendard','Apple SD Gothic Neo','Malgun Gothic',-apple-system,sans-serif;
-webkit-font-smoothing:antialiased;font-variant-numeric:tabular-nums}
main{max-width:920px;margin:0 auto;padding:28px 20px 56px}
.top{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;font-size:13px;color:var(--sub);
border-bottom:2px solid var(--ink);padding-bottom:8px}
.top strong{color:var(--ink);font-size:14px;letter-spacing:.02em}
h1{font-size:26px;line-height:1.3;margin:18px 0 2px;letter-spacing:-.01em}
.lead{color:var(--ink2);margin:0}
.verdict{display:grid;grid-template-columns:1.4fr 1fr 1fr 1fr;margin-top:20px;border:1px solid var(--line2);border-left-width:6px}
.verdict.u-hi{border-left-color:var(--hi)}.verdict.u-mid{border-left-color:var(--mid)}.verdict.u-lo{border-left-color:var(--lo)}
.verdict>div{padding:14px 16px;border-left:1px solid var(--line)}.verdict>div:first-child{border-left:0}
.lbl{display:block;font-size:12px;color:var(--sub);margin-bottom:4px}
.big{font-size:20px;font-weight:700;line-height:1.35}.mid-t{font-size:16px;font-weight:700}
.u-text{font-weight:700}.u-hi .u-text,.t-hi{color:var(--hi)}.u-mid .u-text,.t-mid{color:var(--mid)}.u-lo .u-text,.t-lo{color:var(--lo)}
.small{font-size:13px;color:var(--ink2)}.muted{color:var(--sub);font-size:13px}
.tag{display:inline-block;font-size:11px;line-height:1;padding:3px 5px;border:1px solid var(--line2);color:var(--sub);border-radius:3px;
vertical-align:2px;margin-left:4px;font-weight:500;white-space:nowrap}
.tag.src{min-width:34px;text-align:center;margin:0 8px 0 0}
.alert{margin-top:16px;border:1px solid var(--hi);background:var(--hi-bg);padding:12px 16px}
.alert h3{margin:0 0 6px;font-size:14px;color:var(--hi)}
.alert ul{margin:0;padding-left:18px}.alert li{margin:3px 0}.alert li b{color:var(--ink)}
.dont{margin-top:16px;border:1px solid var(--mid);background:var(--mid-bg);padding:12px 16px}
.dont h3{margin:0 0 6px;font-size:14px;color:var(--mid)}
.dont ul{margin:0;padding-left:18px}
h2{display:flex;align-items:baseline;gap:10px;font-size:17px;margin:36px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--line2)}
h2 .no{font-size:13px;color:var(--sub);font-weight:600;min-width:20px}
h2 .aside{margin-left:auto;font-size:12px;font-weight:400;color:var(--sub)}
.hyp{display:grid;grid-template-columns:28px 1fr 150px;gap:4px 14px;padding:14px 0;border-bottom:1px solid var(--line)}
.hyp:last-child{border-bottom:0}
.rank{font-size:20px;font-weight:700;color:var(--sub);line-height:1.3}.hyp.first .rank{color:var(--ink)}
.hyp h3{margin:0;font-size:16px}.hyp.first h3{font-size:18px}
.hyp ul{list-style:none;margin:8px 0 6px;padding:0}.hyp li{display:flex;align-items:baseline;margin:4px 0;font-size:14px}
.score{align-self:start;text-align:right}
.bar{height:6px;background:var(--line);margin-top:6px}.bar i{display:block;height:100%;background:var(--ink2)}
.hyp.first .bar i{background:var(--ink)}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;font-weight:600;color:var(--sub);border-bottom:1px solid var(--line2);white-space:nowrap}
td.num,th.num{text-align:right}tr.total td{border-top:2px solid var(--ink);font-weight:700}
.wrap{overflow-x:auto}
.steps{list-style:none;margin:0;padding:0;counter-reset:s}
.steps li{counter-increment:s;display:flex;gap:12px;align-items:flex-start;padding:10px 0;border-bottom:1px solid var(--line)}
.steps li::before{content:counter(s);flex:0 0 26px;height:26px;border:1.5px solid var(--ink);border-radius:50%;
display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:700}
.steps input{margin:5px 0 0 auto;width:18px;height:18px;flex:0 0 auto}
.repro{margin-top:14px;padding:12px 16px;background:var(--soft);border-left:3px solid var(--ink2)}
.repro b{display:block;font-size:13px;margin-bottom:4px}.repro ul{margin:0;padding-left:18px}
.stats{display:flex;flex-wrap:wrap;gap:8px 28px;margin:4px 0 14px}
.stats div{font-size:13px;color:var(--sub)}.stats b{display:block;font-size:18px;color:var(--ink)}
.stats .t-hi b{color:var(--hi)}
.tl{position:relative;margin:58px 0 6px}
.track{position:relative;height:30px;background:var(--s-etc)}
.seg{position:absolute;top:0;bottom:0;border-right:1px solid var(--bg);font-size:11px;color:var(--ink);
display:flex;align-items:center;justify-content:center;overflow:hidden;white-space:nowrap}
.st-spin{color:#fff}@media (prefers-color-scheme:dark){.st-spin{color:#141619}}
.st-fill{background:var(--s-fill)}.st-wash{background:var(--s-wash)}.st-soak{background:var(--s-soak)}
.st-rinse{background:var(--s-rinse)}.st-drain{background:var(--s-drain)}.st-spin{background:var(--s-spin)}
.mk{position:absolute;top:-24px;bottom:-4px;width:0;border-left:2px solid var(--ink)}
.mk span{position:absolute;top:0;left:3px;font-size:11px;white-space:nowrap;color:var(--ink);font-weight:600}
.mk.stop{border-left-color:var(--hi)}.mk.stop span{color:var(--hi)}
.mk.end span{left:auto;right:3px}
td.nw{white-space:nowrap}
.tag.off{border-color:var(--lo);color:var(--lo)}
.against{margin:4px 0 6px;padding:6px 10px;border-left:2px solid var(--line2)}
.against b{font-size:12px;color:var(--sub);font-weight:600}.against ul{margin:2px 0 0}.against li{color:var(--sub)}
.stp{flex:1}.stp b{font-weight:600}.br{font-size:13px;color:var(--ink2);margin-top:3px}
.br .yes{font-weight:600;color:var(--ink)}.br .no2{color:var(--sub)}
.vform{border:1px solid var(--line2);padding:6px 16px 14px}
.vform fieldset{border:0;border-bottom:1px solid var(--line);margin:0;padding:10px 0}
.vform legend{font-size:12px;color:var(--sub);font-weight:600;padding:0;margin-bottom:6px;float:left;width:100%}
.opt{display:inline-flex;align-items:center;gap:6px;margin:3px 16px 3px 0;font-size:14px}
.vform input[type=text],.vform textarea{width:100%;margin-top:6px;padding:7px 9px;border:1px solid var(--line2);background:var(--bg);color:var(--ink);font:inherit;font-size:14px}
.vbar{display:flex;align-items:center;gap:14px;padding-top:12px}
.vbar button{font:inherit;font-weight:700;padding:9px 18px;background:var(--ink);color:var(--bg);border:0;cursor:pointer}
.vmsg{font-size:13px;color:var(--sub)}.vmsg.ok{color:var(--lo)}.vmsg.bad{color:var(--hi)}
.axis{display:flex;justify-content:space-between;font-size:11px;color:var(--sub);margin-top:4px}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:var(--sub);margin-top:8px}
.legend i{display:inline-block;width:10px;height:10px;margin-right:5px;vertical-align:-1px}
.trend{display:flex;align-items:center;gap:16px;margin-top:18px;padding-top:14px;border-top:1px solid var(--line)}
.trend svg{flex:0 0 auto}.trend .val{font-size:13px;color:var(--ink2)}
.ok{color:var(--lo);font-weight:600}.bad{color:var(--hi);font-weight:700}.hold{color:var(--sub)}
audio{width:200px;height:32px;display:block}
.file{font-size:11px;color:var(--sub);margin-top:2px}
.brief{margin-top:16px;padding:10px 14px;background:var(--soft);font-size:13px;color:var(--ink2)}
.brief summary{cursor:pointer;color:var(--sub);font-size:12px}.brief div{margin-top:4px}
.note{margin-top:40px;padding-top:12px;border-top:1px solid var(--line);font-size:12px;color:var(--sub)}
@media (max-width:720px){.verdict{grid-template-columns:1fr 1fr}.verdict>div{border-left:0;border-top:1px solid var(--line)}
.verdict>div:first-child{grid-column:1/-1;border-top:0}.hyp{grid-template-columns:24px 1fr}.score{grid-column:2;text-align:left}}
@media print{:root{--bg:#fff}body{font-size:12px}main{max-width:none;padding:0}audio{display:none}.brief{display:none}.vbar{display:none}
h2{break-after:avoid}.hyp,.steps li,tr{break-inside:avoid}.alert,.dont,.verdict{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""

STAGE_CLASS = {"급수": "fill", "세탁": "wash", "불림": "soak", "헹굼": "rinse", "배수": "drain", "탈수": "spin"}
LEVEL = {"긴급": "hi", "높음": "hi", "보통": "mid", "중간": "mid", "낮음": "lo"}
RESULT = {"unresolved": "해결 안 됨", "tried_failed": "해결 안 됨", "resolved": "해결", "skipped": "건너뜀", "not_done": "안 함"}


def prob(c):
    return f" {c['sound_prob']:.0%}" if c.get("sound_prob") is not None else ""


def player(name):
    """out/clips 에 원본 클립이 있으면 재생 버튼, 없으면 파일명."""
    if os.path.exists(os.path.join(OUT, "clips", name)):
        src = html.escape("clips/" + name, quote=True)
        return f"<audio controls preload='none' src='{src}'></audio><div class='file'>{html.escape(name)}</div>"
    return f"<div class='file'>{html.escape(name)}</div>"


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
        tier = tier + 1 if last is not None and at - last < end * 0.06 else 0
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
    return (f"<h2><span class='no'>기록</span>방문 결과<span class='aside'>저장하면 같은 기기의 다음 리포트에 반영</span></h2>"
            f"<form id='visit' class='vform' data-endpoint='{e(vf['endpoint'])}'>"
            f"<fieldset><legend>확인한 원인</legend>{radio('cause_id', causes, saved.get('cause_id'))}"
            f"<input type='text' name='cause_text' maxlength='100' placeholder='기타일 때 원인' value='{e(saved.get('cause_text') or '')}'></fieldset>"
            "<fieldset><legend>교체한 부품</legend>" + ("".join(
                f"<label class='opt'><input type='checkbox' name='parts' value='{e(c)}'{chk(c in (saved.get('parts_replaced') or []))}> {e(n)}</label>"
                for c, n in parts) or "<span class='muted'>후보 부품 없음</span>") + "</fieldset>"
            f"<fieldset><legend>현장 재현</legend>{radio('reproduced', REPRO, saved.get('reproduced'))}</fieldset>"
            f"<fieldset><legend>결과</legend>{radio('outcome', OUTCOMES, saved.get('outcome'))}</fieldset>"
            f"<fieldset><legend>메모</legend><textarea name='note' maxlength='500' rows='3' placeholder='고객 설명 내용, 다음 방문 시 참고할 점'>{e(saved.get('note') or '')}</textarea></fieldset>"
            f"<div class='vbar'><button type='submit'>방문 결과 저장</button><span id='visit-msg'>{note}</span></div></form>" + FORM_JS)


def to_html(r):
    e = lambda x: html.escape(str(x if x is not None else "-"))
    s, sv, t = r["summary"], r["service"], r["thinq"]
    w, est = sv["warranty"], sv["estimate"]
    u = LEVEL.get(s["urgency"], "mid")
    code_c, code_t = s["error_code_customer"], s["error_code_thinq"]
    code = code_t or code_c
    rows = []

    # 머리말
    rows.append(f"<div class='top'><strong>기사 방문 전 리포트</strong><span>상담 {e(r['case_id'])}</span>"
                f"<span>희망 방문 <b style='color:var(--ink)'>{e(s['preferred_visit_at'])}</b></span></div>")
    rows.append(f"<h1>{e(s['model'] or '모델 미확인')} · {('에러코드 ' + e(code)) if code else '에러코드 없음'}</h1>")
    if code_c and code_t and code_c != code_t:
        rows.append(f"<p class='lead'>고객이 말한 코드 <b>{e(code_c)}</b>와 ThinQ 기록 <b>{e(code_t)}</b>가 다릅니다.</p>")

    # 결론
    parts = r["parts_to_bring"]
    parts_html = ("<br>".join(f"{e(p['name'])} × {p['qty']}" + ("" if p["stock_ok"] else " <span class='bad'>재고 부족</span>") for p in parts)
                  if parts else "<span class='muted'>없음 · 현장 점검 우선</span>")
    if est["range"]:
        lo_, hi_ = est["range"]
        cost = "무상" if est.get("free") else (f"{lo_:,}원" if lo_ == hi_ else f"{lo_:,}~{hi_:,}원")
    else:
        cost = "-"
    rows.append(f"<section class='verdict u-{u}'>"
                f"<div><span class='lbl'>1순위 추정 원인</span><div class='big'>{e(s['top_cause'])}</div>"
                f"<div class='small'>가능성 <b class='t-{LEVEL.get(s['top_confidence'], 'mid')}'>{e(s['top_confidence'])}</b></div></div>"
                f"<div><span class='lbl'>긴급도</span><div class='mid-t u-text'>{e(s['urgency'])}</div><div class='small'>{e(s['urgency_reason'])}</div></div>"
                f"<div><span class='lbl'>지참 부품 <span class='tag'>재고 가정</span></span><div class='small'>{parts_html}</div></div>"
                f"<div><span class='lbl'>예상 비용 <span class='tag'>가정 규칙</span></span><div class='mid-t'>{e(cost)}</div>"
                f"<div class='small'>{e(w['note'] if cost == w['status'] else w['status'])}</div></div></section>")

    # 방문 전 주의
    alerts = []
    for f in r["revisit"]["flags"]:
        head, _, tail = f.partition(" → ")
        alerts.append(f"<li><b>{e(head)}</b>" + (f" — {e(tail)}" if tail else "") + "</li>")
    for p in parts:
        if not p["stock_ok"]:
            alerts.append(f"<li><b>{e(p['name'])} 센터 재고 {p['stock']}개</b> — 방문 전에 사전 발주하세요.</li>")
    bad = [c for c in r["sound_clips"] if c["stage_match"] is False]
    if bad:
        alerts.append(f"<li><b>로그 단계와 소리 단계가 다른 녹음 {len(bad)}건</b> — 아래 녹음 클립을 먼저 들어 보세요.</li>")
    if alerts:
        rows.append("<section class='alert'><h3>방문 전 꼭 확인</h3><ul>" + "".join(alerts) + "</ul></section>")
    tried = r["self_fix_tried"]
    if tried:
        rows.append("<section class='dont'><h3>고객이 이미 해본 조치 — 같은 안내를 반복하지 마세요</h3><ul>"
                    + "".join(f"<li>{e(a['instruction'])} <span class='muted'>· {e(RESULT.get(a['result'], a['result']))}</span></li>" for a in tried)
                    + "</ul></section>")
    rows.append("<details class='brief'><summary>한 줄 브리핑 (배정 알림 문구)</summary>"
                + "".join(f"<div>{e(x)}</div>" for x in r["brief"]) + "</details>")

    n = 0

    def sec(title, aside=""):
        nonlocal n
        n += 1
        return f"<h2><span class='no'>{n:02d}</span>{title}" + (f"<span class='aside'>{aside}</span>" if aside else "") + "</h2>"

    # 고객 증상
    rows.append(sec("고객 증상", "고객 표현 그대로"))
    rows.append("<ul>" + "".join(f"<li>{e(x)}</li>" for x in s["symptom_customer"]) + "</ul>" if s["symptom_customer"]
                else "<p class='muted'>기록 없음</p>")
    if not tried:
        rows.append("<p class='muted'>고객이 해본 자가조치 기록 없음</p>")

    # 추정 원인
    rows.append(sec("추정 원인", f"{e(r.get('rule_title') or '')} · 규칙 기반 추정 · 최종 진단은 현장에서"))
    for i, h in enumerate(r["hypotheses"]):
        detail = h["evidence_detail"] if "evidence_detail" in h else [dict(zip(("src", "text"), _source(x))) for x in h["evidence"]]
        ev = "".join(f"<li><span class='tag src{' off' if d['src'] == '매뉴얼' else ''}'>{e(d['src'])}</span><span>{e(d['text'])}</span></li>"
                     for d in detail)
        con = "".join(f"<li><span class='tag src'>{e(d['src'])}</span><span>{e(d['text'])}</span></li>" for d in h.get("against", []))
        hp = ", ".join(p["name"] for p in h["parts"]) or "없음"
        score = max(min(float(h.get("score") or 0), 1), 0)
        lv = LEVEL.get(h["confidence"], "mid")
        basis = h.get("basis")
        btag = (f"<span class='tag {'off' if basis == '공식 매뉴얼' else ''}'>{e(basis)}</span>" if basis else "")
        rows.append(f"<div class='hyp{' first' if i == 0 else ''}'><div class='rank'>{i + 1}</div>"
                    f"<div><h3>{e(h['cause'])} {btag}</h3><ul>{ev}</ul>"
                    + (f"<div class='against'><b>반대 근거</b><ul>{con}</ul></div>" if con else "")
                    + f"<div class='muted'>관련 부품 · {e(hp)}</div></div>"
                    f"<div class='score'><span class='lbl'>가능성</span><b class='t-{lv}'>{e(h['confidence'])}</b>"
                    f"<div class='bar'><i style='width:{score * 100:.0f}%'></i></div><div class='file'>점수 {score:.2f}</div></div></div>")

    # 공식 매뉴얼 점검 항목
    off = r.get("official") or {}
    items = off.get("items") or []
    rows.append(sec("공식 매뉴얼 점검 항목", e(" · ".join(x for x in (off.get("document"), off.get("ref")) if x)) or "고객용 사용설명서"))
    if off.get("meaning"):
        rows.append(f"<p class='small'>{e(off['meaning'])}</p>")
    if items:
        st = {"tried_failed": "<span class='bad'>해봤지만 안 됨</span>", "resolved": "<span class='ok'>해결됨</span>",
              "not_done": "<span class='t-mid'>안내했지만 안 함</span>", "not_offered": "<span class='hold'>안내 안 됨</span>"}
        rows.append("<div class='wrap'><table><tr><th>매뉴얼 점검</th><th>조치</th><th>고객 상태</th><th>출처</th></tr>" + "".join(
            f"<tr><td>{e(i['question'])}</td><td>{e(i['instruction'])}</td><td class='nw'>{st.get(i['state'], e(i['state']))}</td>"
            f"<td class='nw muted'>{e(i['ref'])}</td></tr>" for i in items) + "</table></div>")
        rows.append("<p class='muted'>고객용 매뉴얼에는 고객이 할 수 있는 점검만 있습니다. 내부 부품 원인은 '정비 지식(가정)'으로 표시했습니다.</p>")
    else:
        rows.append("<p class='muted'>이 모델·코드의 공식 매뉴얼 항목을 찾지 못했습니다 (매뉴얼 미설치 또는 미등록 모델). 원인 후보는 모두 정비 지식(가정)입니다.</p>")

    # 현장 진단 분기
    rows.append(sec("현장 점검 순서", "위에서부터 · 해당하면 그 단계에서 종료"))
    steps = []
    for st in r.get("tree") or [{"check": x, "found": None, "then": None, "else": None} for x in r["onsite_checks"]]:
        tags = (f"<span class='tag off'>공식 매뉴얼 {e(st['official'])}</span>" if st.get("official") else "") + \
               (f"<span class='tag'>원인 후보 {st['rank'] + 1} · {e(st['cause'])}</span>" if st.get("cause") and st.get("rank") is not None else "")
        branch = ""
        if st.get("found"):
            branch = (f"<div class='br'><span class='yes'>{e(st['found'])}</span> → {e(st['then'])}</div>"
                      f"<div class='br'><span class='no2'>아니면</span> → {e(st['else'])}</div>")
        steps.append(f"<li><div class='stp'><b>{e(st['check'])}</b>{(' ' + tags) if tags else ''}{branch}"
                     + (f"<div class='file'>{e(st['why'])}</div>" if st.get("why") else "") + "</div>"
                     "<input type='checkbox' aria-label='완료'></li>")
    rows.append("<ol class='steps'>" + "".join(steps) + "</ol>")
    if r["reproduce"]:
        rows.append("<div class='repro'><b>현장 재현 방법</b><ul>" + "".join(f"<li>{e(x)}</li>" for x in r["reproduce"]) + "</ul></div>")
    if parts:
        rows.append("<div class='wrap' style='margin-top:16px'><table><tr><th>지참 부품</th><th class='num'>수량</th><th>관련 원인 · 이유</th>"
                    "<th class='num'>센터 재고 <span class='tag'>가정</span></th></tr>" + "".join(
                        f"<tr><td>{e(p['name'])}</td><td class='num'>{p['qty']}</td>"
                        f"<td>{e(p.get('for') or '')}<div class='file'>{e(p['why'])}</div></td>"
                        f"<td class='num'>{p['stock']}" + ("" if p["stock_ok"] else " <span class='bad'>부족 · 사전 발주</span>") + "</td></tr>"
                        for p in parts) + "</table></div>")

    # ThinQ 로그
    rows.append(sec("ThinQ 로그", "<span class='tag'>시연용 가짜 로그</span>"))
    stats = [f"<div>최대 회전<b>{t['max_rpm']:,}rpm</b></div>", f"<div>최대 진동<b>{t['max_vibration_g']:.2f}g</b></div>"]
    if t["stopped_at"]:
        stats.append(f"<div class='t-hi'>정지 시점<b>{e(t['stopped_at'])}</b></div>")
    rows.append("<div class='stats'>" + "".join(stats) + "</div>")
    rows.append(_timeline_html(t, r["sound_clips"], e))
    if t["events"]:
        rows.append("<div class='wrap' style='margin-top:16px'><table><tr><th>시각</th><th>단계</th><th>이벤트</th></tr>" + "".join(
            f"<tr><td>{x['t'] // 60:02d}:{x['t'] % 60:02d}</td><td>{e(x['stage'])}</td><td>{e(x['event'])}</td></tr>" for x in t["events"]) + "</table></div>")
    rows.append(_sparkline(t["spin_vibration_trend"]))

    # 녹음
    rows.append(sec("녹음 클립", "소리 단계는 실제 녹음을 분류기로 판별"))
    if r["sound_clips"]:
        def match(c):
            if c["stage_match"] is None:
                return "<span class='hold'>판정 보류</span>"
            return "<span class='ok'>일치</span>" if c["stage_match"] else "<span class='bad'>불일치</span>"
        rows.append("<div class='wrap'><table><tr><th>시각</th><th>녹음 이유</th><th>로그 단계</th><th>소리 단계 (확률)</th><th>대조</th>"
                    "<th>이상음 특징 <span class='tag'>가정</span></th><th>재생</th></tr>" + "".join(
                        f"<tr><td class='nw'><b>{e(c['mmss'])}</b></td><td>{e(c['reason'])}</td><td class='nw'>{e(c['log_stage'])}</td>"
                        f"<td class='nw'>{e(c['sound_stage'])}<span class='muted'>{prob(c)}</span></td><td class='nw'>{match(c)}</td>"
                        f"<td>{e(c['pattern'])}<div class='file'>{e(c['band'])} · {c['db_delta']:+d}dB · 점수 {c['score']:.2f}</div></td>"
                        f"<td>{player(c['clip'])}</td></tr>" for c in r["sound_clips"]) + "</table></div>")
        rows.append("<p class='muted'>분류기 확률이 60% 미만이면 판정을 보류합니다. 이상음 특징과 점수는 고장음 데이터가 없어 가정값입니다.</p>")
    else:
        rows.append("<p class='muted'>녹음 없음 (트리거 없음 또는 고객 미동의)</p>")

    # 비용
    rows.append(sec("보증·예상 비용", "고객 사전 안내용 · <span class='tag'>가정 규칙</span>"))
    rows.append(f"<p class='small'>보증 <b>{e(w['status'])}</b>" + (f" · 구매 후 {w['months']}개월" if w["months"] is not None else "")
                + f" <span class='muted'>· {e(w['note'])}</span></p>")
    if est["rows"]:
        rows.append("<div class='wrap'><table><tr><th>원인</th><th class='num'>부품</th><th class='num'>기술료</th><th class='num'>출장비</th><th class='num'>합계</th></tr>"
                    + "".join(f"<tr{' class=total' if i == 0 and len(est['rows']) == 1 else ''}><td>{e(x['cause'])}</td><td class='num'>{x['parts']:,}</td>"
                              f"<td class='num'>{x['labor']:,}</td><td class='num'>{x['visit']:,}</td><td class='num'><b>{x['total']:,}원</b></td></tr>"
                              for i, x in enumerate(est["rows"])) + "</table></div>")
    if r["revisit"]["history"]:
        rows.append("<h3 style='font-size:14px;margin:22px 0 6px'>같은 기기 이전 상담</h3>"
                    "<div class='wrap'><table><tr><th>날짜</th><th>코드</th><th>증상</th><th>방문 결과</th></tr>" + "".join(
                        f"<tr><td>{e(x['date'])}</td><td>{e(x['code'])}</td><td>{e(' / '.join(x['symptoms']))}</td><td><b>{e(x['visit_result'])}</b></td></tr>"
                        for x in r["revisit"]["history"]) + "</table></div>")

    if r["similar_cases"]:
        rows.append(sec("비슷한 고객 사례", "팀 DCX 분석 · 세탁기 글"))
        rows.append("<div class='wrap'><table><tr><th class='num'>유사도</th><th>고객 유형</th><th>출처</th><th>내용</th></tr>" + "".join(
            f"<tr><td class='num'>{c['similarity']:.2f}</td><td>{e(c['persona'])}</td><td>{e(c.get('platform', ''))}</td>"
            f"<td>{e(c['snippet'])}…</td></tr>" for c in r["similar_cases"]) + "</table></div>")

    if r.get("visit_form"):
        rows.append(_visit_form(r, e))
    rows.append(f"<div class='note'>{e(r['data_note'])}</div>")
    return ("<!doctype html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>기사 방문 전 리포트 · {e(s['model'])}</title><style>{CSS}</style></head><body><main>" + "".join(rows) + "</main></body></html>")


def save(rep, name):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2, default=str)
    with open(os.path.join(OUT, f"{name}.html"), "w", encoding="utf-8") as f:
        f.write(to_html(rep))
