"""ThinQ 로그 + 소리 분석 + 고객 상담 기록을 대조해 원인 후보, 지참 부품, 긴급도, 현장 점검 순서를 낸다.

규칙 기반이다. 근거(evidence)를 문장으로 모두 남겨서 기사가 판단을 검증할 수 있게 한다.
부품·재고는 더미 카탈로그.
"""
PARTS = {  # 코드: (이름, 더미 재고 — 담당 센터 기준)
    "DRAIN_FILTER": ("배수필터(잔수 필터)", 12),
    "DRAIN_PUMP": ("배수펌프", 3),
    "DRAIN_HOSE": ("배수호스", 8),
    "DAMPER": ("댐퍼(쇼크업소버)", 0),
    "SPRING": ("서스펜션 스프링", 6),
    "INLET_VALVE": ("급수밸브", 4),
    "INLET_HOSE": ("급수호스", 7),
    "HALL_SENSOR": ("홀센서", 5),
    "MOTOR_STATOR": ("모터 고정자(DD모터)", 1),
    "CLUTCH": ("클러치(통돌이)", 2),
    "BEARING_KIT": ("베어링 세트(앞·뒤)", 2),
    "OIL_SEAL": ("오일씰", 2),
}
HAZARD_WORDS = ("타는", "탄 냄새", "연기", "불꽃", "스파크", "감전", "누전", "누수", "물이 새")


def _tried(case, *words):
    """고객이 이미 해본 자가조치 중 words를 포함하는 것 (해결 안 됨)."""
    out = []
    for a in case.get("actions", []):
        if a.get("result") in ("unresolved", "tried_failed") and any(w in a.get("instruction", "") for w in words):
            out.append(a["instruction"])
    return out


def _part(code, why, qty=1):
    name, stock = PARTS[code]
    return {"code": code, "name": name, "qty": qty, "why": why, "stock": stock,
            "stock_ok": stock >= qty}


def diagnose(case, log, sound, hist):
    code = (case.get("error_code") or "").upper()
    log_codes = [c for c in log.error_code.unique() if c]
    lc = log_codes[-1] if log_codes else ""
    model = case.get("model", "")
    drum = model.upper().startswith("F")
    max_rpm = log.attrs.get("max_rpm", 1200)
    symptom = " ".join(case.get("symptoms", []))
    hyps, checks, repro = [], [], []
    ev_common = []
    if code and lc and code != lc:
        ev_common.append(f"고객이 말한 코드 {code}와 ThinQ 로그 코드 {lc}가 다름 → 표시창 오독 가능성, 로그 코드 기준으로 판단")
    if code and not lc:
        ev_common.append(f"고객은 {code}를 봤다고 했으나 최근 로그에는 에러 기록 없음 → 간헐 발생 가능성")
    c = lc or code

    if c == "OE":
        dr = log[(log.stage == "탈수") & (log.phase == "배수")]
        mins = len(dr) * 10 / 60
        wl = dr.water_level
        pump_hum = not sound.empty and sound.band.eq("100~300Hz").any()
        ev = [f"배수 단계가 {mins:.0f}분 지속 (정상 약 1.5분), 수위 {wl.iloc[0]}→{wl.iloc[-1]}로 거의 안 빠짐"]
        if pump_hum:
            ev.append("소리: 배수 중 펌프 구동음은 계속 들림 → 펌프는 돌고 물길이 막힌 상태에 가까움")
        tried = _tried(case, "호스")
        if tried:
            ev.append("고객이 배수호스 점검을 이미 했으나 해결 안 됨: " + " / ".join(tried))
        hyps.append({"cause": "배수필터·펌프 입구 이물 막힘", "score": 0.75 if pump_hum else 0.5, "evidence": ev,
                     "parts": [_part("DRAIN_FILTER", "청소로 해결되는 경우가 많음, 손상 시 교체")]})
        hyps.append({"cause": "배수펌프 고장", "score": 0.2 if pump_hum else 0.45,
                     "evidence": ["펌프 구동음이 " + ("들려서 가능성 낮음" if pump_hum else "확인되지 않음")],
                     "parts": [_part("DRAIN_PUMP", "필터 청소 후에도 배수 안 되면 교체")]})
        if not tried:
            hyps.append({"cause": "배수호스 꺾임·막힘", "score": 0.3, "evidence": ["고객 호스 점검 기록 없음"],
                         "parts": [_part("DRAIN_HOSE", "손상 시 교체")]})
        checks += ["통 안 잔수 처리 준비 (수건·대야) — 고객 세탁물이 물에 잠긴 상태", "배수필터 열어 이물 확인",
                   "배수 단독 코스로 펌프 구동·배수량 확인"]
    elif c == "UE":
        retries = log.event.str.contains("불균형 감지").sum() + 1
        peak = log.vibration_g.max()
        ev = [f"탈수 {retries}회 시도 모두 실패 후 UE, 최대 진동 {peak:.1f}g (정상 고속 탈수 약 0.5g)",
              f"재시도마다 회전수가 {log[log.stage == '탈수'].rpm.max()}rpm 이상 못 올라감"]
        tried = _tried(case, "세탁물", "균형", "고르게")
        if tried:
            ev.append("고객이 세탁물 균형 조정을 했으나 해결 안 됨 → 세탁물 문제보다 기계 쪽 가능성")
        hyps.append({"cause": "댐퍼(쇼크업소버) 마모" if drum else "서스펜션 스프링·댐퍼 마모",
                     "score": 0.65 if tried else 0.4, "evidence": ev,
                     "parts": [_part("DAMPER", "진동 흡수 불량 시 교체 (보통 2개 1세트)", 2)]
                     + ([] if drum else [_part("SPRING", "통돌이 서스펜션")])})
        hyps.append({"cause": "설치 수평 불량", "score": 0.35,
                     "evidence": ["수평이 틀어지면 같은 증상. 최근 이사·이전설치 여부 확인 필요"], "parts": []})
        if not tried:
            hyps.append({"cause": "세탁물 쏠림 (단순 불균형)", "score": 0.5,
                         "evidence": ["고객 균형 조정 기록 없음 → 자가조치 먼저 안내 가능"], "parts": []})
        checks += ["수평계로 4발 수평 확인", "통을 손으로 눌러 댐퍼 복원력 확인", "운송용 고정볼트 제거 여부 (신규 설치 시)"]
    elif c == "IE":
        it = log[log.stage == "급수"]
        long_ = it.groupby((it.t.diff() != 10).cumsum()).size().max() * 10 / 60
        ev = [f"급수 구간 최대 {long_:.0f}분 (정상 약 4분), 수위 상승 매우 느림"]
        if not sound.empty and (sound.db_delta < 0).any():
            ev.append("소리: 급수 소리가 평소보다 약함 → 물이 약하게 들어옴")
        tried = _tried(case, "수도", "꼭지", "급수")
        if tried:
            ev.append("고객이 수도꼭지·급수호스를 이미 확인함: " + " / ".join(tried))
        hyps.append({"cause": "급수밸브 필터 이물 막힘", "score": 0.6 if tried else 0.4, "evidence": ev,
                     "parts": [_part("INLET_VALVE", "필터 청소로 안 되면 밸브 교체")]})
        hyps.append({"cause": "수압 저하·동결", "score": 0.3, "evidence": ["계절·설치 위치(베란다) 확인"],
                     "parts": [_part("INLET_HOSE", "동결·손상 시")]})
        checks += ["수도꼭지 수압 확인", "급수밸브 입구 필터 청소", "겨울철이면 동결 여부"]
    elif c in ("LE", "LE1"):
        stuck = log[(log.stage == "세탁") & (log.rpm == 0) & (log.phase == "모터 구동 명령 중")]
        ev = [f"세탁 중 모터 구동 명령 상태에서 회전수 0이 {len(stuck) * 10}초 지속 후 LE"]
        if not sound.empty and sound.sound_stage.str.startswith("정지").any():
            ev.append("소리: 세탁 단계인데 회전음 없음, 모터 '웅' 소리만 → 모터는 전원을 받으나 돌지 못함")
        hyps.append({"cause": "통 회전 구속 (이물·과부하)", "score": 0.45, "evidence": ev,
                     "parts": []})
        hyps.append({"cause": "홀센서 불량", "score": 0.35, "evidence": ["회전 감지 신호 문제일 때 같은 코드"],
                     "parts": [_part("HALL_SENSOR", "회전 감지 불량 시")]})
        hyps.append({"cause": "모터 고정자 불량" if drum else "클러치 불량", "score": 0.25,
                     "evidence": ["구속·센서 점검 후에도 재발 시"],
                     "parts": [_part("MOTOR_STATOR" if drum else "CLUTCH", "최종 후보")]})
        checks += ["전원 끈 상태에서 통을 손으로 돌려 걸림 확인", "통과 고무패킹 사이 이물 확인", "홀센서 커넥터 확인"]
    else:
        spin = log[(log.stage == "탈수") & (log.rpm > max_rpm * 0.6)]
        noisy = not sound.empty and (sound.score >= 0.7).any()
        trend = hist.spin_vibration_g
        growth = trend.iloc[-1] / trend.iloc[0] - 1
        if noisy or growth > 0.2:
            ev = [f"에러코드 없음. 고속 탈수(>{int(max_rpm * 0.6)}rpm) 구간 진동 평균 {spin.vibration_g.mean():.2f}g",
                  f"최근 {len(trend)}주간 탈수 진동이 {trend.iloc[0]:.2f}→{trend.iloc[-1]:.2f}g로 {growth:.0%} 증가 (서서히 진행)"]
            if noisy:
                s = sound[sound.score >= 0.7].iloc[0]
                ev.append(f"소리: {s.pattern}, {s.band} 대역 평소 대비 +{s.db_delta}dB, 로그 단계와 소리 단계 일치")
            hyps.append({"cause": "드럼 베어링 마모" if drum else "탈수 베어링·클러치 마모", "score": 0.7, "evidence": ev,
                         "parts": [_part("BEARING_KIT", "소음 원인 확인 시 교체"), _part("OIL_SEAL", "베어링 교체 시 함께 교체")]})
            hyps.append({"cause": "이물(동전·와이어) 걸림", "score": 0.25, "evidence": ["통 회전 시 걸리는 소리면 이 경우"],
                         "parts": []})
            repro += [f"무부하·저속에서는 재현이 안 될 수 있음 → 세탁물 2kg 이상 넣고 탈수 단독 코스로 {int(max_rpm * 0.8)}rpm 이상에서 확인",
                      "현장에서 재현 안 되면 첨부된 녹음 클립(아래)과 진동 추세로 판단"]
            checks += ["통을 손으로 돌려 유격·갈리는 소리 확인", "통 아래 녹물 자국(오일씰 누수) 확인"]
        else:
            hyps.append({"cause": "정상 동작 범위", "score": 0.6,
                         "evidence": ["에러코드 없음, 진동·소리 모두 평소 범위", f"최근 {len(trend)}주 진동 추세 변화 {growth:+.0%}"],
                         "parts": []})
            checks += ["출장 전 영상 상담으로 소리 확인 권장 (출장 불필요 가능성)"]

    hyps.sort(key=lambda h: -h["score"])
    for h in hyps:
        h["confidence"] = "높음" if h["score"] >= 0.65 else "중간" if h["score"] >= 0.4 else "낮음"
        h["evidence"] = ev_common + h["evidence"]

    hazard = any(w in symptom for w in HAZARD_WORDS) or case.get("service_reason") == "safety_concern"
    water_left = c in ("OE",) or (not log.empty and log.iloc[-1].water_level > 30 and log.iloc[-1].error_code)
    if hazard:
        urgency, why = "긴급", "안전 위험 표현이 있음 — 사용 중지 안내 완료 후 우선 배정"
    elif water_left or c in ("LE", "LE1"):
        urgency, why = "높음", "코스가 멈춰 세탁물이 젖은 채 통에 남아 있음"
    elif hyps[0]["cause"] == "정상 동작 범위":
        urgency, why = "낮음", "이상 근거 부족 — 방문 전 영상 상담 먼저"
    else:
        urgency, why = "보통", "사용은 가능하나 증상이 진행 중"

    parts = {}
    for h in hyps:
        if h["confidence"] == "낮음":
            continue
        for p in h["parts"]:
            parts.setdefault(p["code"], p)
    return {"code_used": c, "hypotheses": hyps, "urgency": urgency, "urgency_reason": why,
            "parts_to_bring": list(parts.values()), "onsite_checks": checks, "reproduce": repro}
