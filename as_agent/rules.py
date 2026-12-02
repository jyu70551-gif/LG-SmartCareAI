"""에러코드별 진단 규칙 표.

각 코드에는 원인 후보(hypotheses)와 현장 진단 분기(tree)가 있다.

원인 후보 점수 = prior + 조건이 맞는 근거의 가중치 합 (0.02~0.95로 자름).
  - evidence: (조건, 가중치, 문장, 출처) — 출처는 로그·소리·상담·이력.
    가중치가 음수면 '반대 근거'로 리포트에 따로 보인다.
  - official_kw: 공식 매뉴얼 점검 항목의 질문 문장에 이 말이 있으면 근거 출처를 '공식 매뉴얼'로 표시한다.
    없으면 '정비 지식(가정)'이다. 고객용 매뉴얼에는 내부 부품(펌프·댐퍼·베어링 등) 내용이 없다.
  - parts: (부품 코드, 이유, 수량).

prior·가중치·부품 대응은 시연용 가정값이다. 실제 수리 이력 데이터로 다시 맞춰야 한다.
새 코드를 넣을 때는 RULES에 항목을 하나 추가하면 된다. 필요한 신호는 signals.py에 추가한다.
"""


def H(id, cause, prior, parts=(), evidence=(), official_kw=(), note=None):
    return {"id": id, "cause": cause, "prior": prior, "parts": parts, "evidence": evidence,
            "official_kw": official_kw, "note": note}


def T(check, found, then, other, hyp=None):
    """현장 진단 분기 한 단계: 확인할 것 → 이렇게 보이면 → 그때 할 일 / 아니면."""
    return {"check": check, "found": found, "then": then, "else": other, "hyp": hyp}


ALWAYS = lambda s: True
RECENT = lambda s: s["purchase_months"] is not None and s["purchase_months"] <= 3


def _replaced(code):
    return lambda s: code in s["replaced_before"]


RULES = {
    "OE": {
        "title": "배수 오류",
        "hypotheses": [
            H("drain_filter", "배수필터·펌프 입구 이물 막힘", 0.5,
              parts=[("DRAIN_FILTER", "청소로 해결되는 경우가 많음, 손상 시 교체", 1)], official_kw=("금속류 이물질", "펌프가 멈추"),
              evidence=[
                  (ALWAYS, 0, lambda s: f"배수 단계가 {s['drain_min']:.0f}분 지속 (정상 약 1.5분), 수위 {s['drain_wl'][0]}→{s['drain_wl'][1]}로 거의 안 빠짐", "로그"),
                  (lambda s: s["pump_hum"], 0.25, "배수 중 펌프 구동음은 계속 들림 → 펌프는 돌고 물길이 막힌 상태에 가까움", "소리"),
                  (lambda s: s["tried_hose"], 0, lambda s: "고객이 배수호스 점검을 이미 했으나 해결 안 됨: " + " / ".join(s["tried_hose"]), "상담"),
                  (_replaced("DRAIN_FILTER"), -0.15, "이전 방문에서 배수필터를 이미 교체함", "이력"),
              ]),
            H("drain_pump", "배수펌프 고장", 0.45,
              parts=[("DRAIN_PUMP", "필터 청소 후에도 배수 안 되면 교체", 1)],
              evidence=[
                  (lambda s: s["pump_hum"], -0.25, "펌프 구동음이 들림 → 펌프 자체 고장 가능성 낮음", "소리"),
                  (lambda s: s["has_sound"] and not s["pump_hum"], 0.1, "배수 구간에서 펌프 구동음이 확인되지 않음", "소리"),
                  (_replaced("DRAIN_PUMP"), -0.2, "이전 방문에서 배수펌프를 이미 교체함", "이력"),
              ]),
            H("drain_hose", "배수호스 높이·꺾임·막힘", 0.3,
              parts=[("DRAIN_HOSE", "손상 시 교체", 1)], official_kw=("배수 호스 끝", "배수 호스가 올려", "배수 호스가 꺾여"),
              evidence=[
                  (lambda s: s["tried_hose"], -0.3, "고객이 호스 높이·꺾임을 이미 확인함", "상담"),
                  (lambda s: not s["tried_hose"], 0, "고객 호스 점검 기록 없음", "상담"),
              ]),
            H("drain_freeze", "배수호스·펌프 잔수 동결", 0.08, official_kw=("얼어",),
              evidence=[(lambda s: s["winter"], 0.2, "겨울철(12~2월) — 베란다 설치면 동결 가능성", "정비"),
                        (lambda s: not s["winter"], 0, "겨울철이 아니어서 가능성 낮음", "정비")]),
        ],
        "tree": [
            T("통 안 잔수 처리 준비 (수건·대야)", "세탁물이 물에 잠겨 있음", "잔수 호스로 물을 먼저 뺀다", "다음 단계"),
            T("배수필터 캡을 열어 이물 확인", "동전·머리끈·보풀 뭉치 등 이물", "제거 후 배수 단독 코스로 배수 확인 → 정상 배수면 종료", "다음 단계", "drain_filter"),
            T("배수 단독 코스에서 펌프 구동음·배수량 확인", "펌프 소리는 나는데 물이 안 나감", "펌프 입구·호스 내부 막힘 점검", "펌프 소리 없음 → 배수펌프 교체", "drain_pump"),
            T("배수호스 경로·높이 확인", "호스 끝이 높거나 꺾임·막힘", "호스를 내려 바르게 놓고 재확인, 손상 시 교체", "종료 판단", "drain_hose"),
        ],
    },
    "UE": {
        "title": "탈수 불균형",
        "hypotheses": [
            H("damper", lambda s: "댐퍼(쇼크업소버) 마모" if s["drum"] else "서스펜션 스프링·댐퍼 마모", 0.4,
              parts=lambda s: [("DAMPER", "진동 흡수 불량 시 교체 (보통 2개 1세트)", 2)] + ([] if s["drum"] else [("SPRING", "통돌이 서스펜션", 1)]),
              evidence=[
                  (ALWAYS, 0, lambda s: f"탈수 {s['ue_retries']}회 시도 모두 실패 후 UE, 최대 진동 {s['peak_vib']:.1f}g (정상 고속 탈수 약 0.5g)", "로그"),
                  (ALWAYS, 0, lambda s: f"재시도마다 회전수가 {s['spin_rpm_max']}rpm 이상 못 올라감", "로그"),
                  (lambda s: s["tried_balance"], 0.25, "고객이 세탁물 균형 조정을 했으나 해결 안 됨 → 세탁물 문제보다 기계 쪽 가능성", "상담"),
                  (_replaced("DAMPER"), -0.2, "이전 방문에서 댐퍼를 이미 교체함", "이력"),
              ]),
            H("level", "설치 수평 불량", 0.35, official_kw=("수평",),
              evidence=[(ALWAYS, 0, "수평이 틀어지면 같은 증상. 최근 이사·이전설치 여부 확인 필요", "정비")]),
            H("ship_bolt", "운송용 고정볼트 미제거", 0.05, official_kw=("운송용 고정볼트",),
              evidence=[(RECENT, 0.5, lambda s: f"구매 후 {s['purchase_months']}개월 — 신규 설치 직후라 고정볼트 미제거 가능성", "상담"),
                        (lambda s: not RECENT(s), 0, "설치 후 시간이 지나 가능성 낮음", "상담")]),
            H("load", "세탁물 쏠림 (단순 불균형)", 0.5, official_kw=("세탁물이 한쪽", "세탁물이 뭉쳐"),
              evidence=[(lambda s: s["tried_balance"], -0.5, "고객이 이미 세탁물 균형 조정을 함", "상담"),
                        (lambda s: not s["tried_balance"], 0, "고객 균형 조정 기록 없음 → 자가조치 먼저 안내 가능", "상담")]),
        ],
        "tree": [
            T("세탁물 없이 탈수 단독 코스 실행", "빈 통에서도 UE·큰 진동", "기계 쪽 원인 → 다음 단계", "세탁물 쏠림 → 세탁물 나눠 넣는 법 안내 후 종료", "load"),
            T("수평계로 4발 수평 확인", "기울어짐·흔들림", "다리 높이 조정 후 탈수 재확인", "다음 단계", "level"),
            T("통을 손으로 눌렀다 놓아 복원력 확인", "출렁임이 오래 남거나 '퍽' 소리", "댐퍼 교체 (2개 1세트)", "다음 단계", "damper"),
            T("뒷면 운송용 고정볼트 확인 (신규 설치일 때)", "볼트가 남아 있음", "볼트 제거 후 탈수 재확인", "종료 판단", "ship_bolt"),
        ],
    },
    "IE": {
        "title": "급수 오류",
        "hypotheses": [
            H("inlet_filter", "급수밸브 필터(급수구 거름망) 이물 막힘", 0.4,
              parts=[("INLET_VALVE", "거름망 청소로 안 되면 밸브 교체", 1)], official_kw=("급수 호스가 막혀",),
              evidence=[
                  (ALWAYS, 0, lambda s: f"급수 구간 최대 {s['intake_min']:.0f}분 (정상 약 4분), 수위 상승 매우 느림", "로그"),
                  (lambda s: s["weak_intake_sound"], 0, "급수 소리가 평소보다 약함 → 물이 약하게 들어옴", "소리"),
                  (lambda s: s["tried_tap"], 0.2, lambda s: "고객이 수도꼭지·급수호스를 이미 확인함: " + " / ".join(s["tried_tap"]), "상담"),
                  (_replaced("INLET_VALVE"), -0.2, "이전 방문에서 급수밸브를 이미 교체함", "이력"),
              ]),
            H("freeze", "수압 저하·급수호스 동결", 0.3,
              parts=[("INLET_HOSE", "동결·손상 시", 1)], official_kw=("얼어", "단수"),
              evidence=[(ALWAYS, 0, "계절·설치 위치(베란다) 확인", "정비")]),
        ],
        "tree": [
            T("수도꼭지를 끝까지 열고 수압 확인", "물줄기가 약함·안 나옴", "단수·동결 → 관리사무소·수도 문의 또는 해동 안내", "다음 단계", "freeze"),
            T("급수호스를 분리해 급수구 거름망 확인", "거름망에 모래·녹 찌꺼기", "거름망 청소 후 급수 재확인 → 정상이면 종료", "다음 단계", "inlet_filter"),
            T("급수밸브 전원 인가 시 동작음·유량 확인", "밸브가 열리지 않음", "급수밸브 교체", "종료 판단", "inlet_filter"),
        ],
    },
    "LE": {
        "title": "회전 이상",
        "hypotheses": [
            H("rotor_lock", "통 회전 구속 (이물·과부하)", 0.45, official_kw=("많은 양의 세탁물",),
              evidence=[
                  (ALWAYS, 0, lambda s: f"세탁 중 모터 구동 명령 상태에서 회전수 0이 {s['motor_stuck_s']}초 지속 후 LE", "로그"),
                  (lambda s: s["motor_hum"], 0, "세탁 단계인데 회전음 없음, 모터 '웅' 소리만 → 모터는 전원을 받으나 돌지 못함", "소리"),
                  (lambda s: s["tried_load"], -0.15, "고객이 세탁물 양을 이미 줄여 봄", "상담"),
              ]),
            H("hall", "홀센서 불량", 0.35, parts=[("HALL_SENSOR", "회전 감지 불량 시", 1)],
              evidence=[(ALWAYS, 0, "회전 감지 신호 문제일 때 같은 코드", "정비"),
                        (_replaced("HALL_SENSOR"), -0.2, "이전 방문에서 홀센서를 이미 교체함", "이력")]),
            H("motor", lambda s: "모터 고정자 불량" if s["drum"] else "클러치 불량", 0.25,
              parts=lambda s: [("MOTOR_STATOR" if s["drum"] else "CLUTCH", "최종 후보", 1)],
              evidence=[(ALWAYS, 0, "구속·센서 점검 후에도 재발 시", "정비"),
                        (lambda s: "HALL_SENSOR" in s["replaced_before"], 0.2, "홀센서 교체 후에도 재발 → 모터 쪽 가능성 상승", "이력")]),
        ],
        "tree": [
            T("전원 끈 상태에서 통을 손으로 돌려 봄", "걸림·뻑뻑함", "통과 고무패킹 사이 이물 제거 후 재확인", "다음 단계", "rotor_lock"),
            T("홀센서 커넥터 체결·핀 상태 확인", "헐거움·부식", "재체결 또는 홀센서 교체", "다음 단계", "hall"),
            T("모터 저항·구동 점검", "권선 이상", "모터 고정자(통돌이는 클러치) 교체", "종료 판단", "motor"),
        ],
    },
    "FE": {
        "title": "과급수 (급수 계통 이상)",
        "hypotheses": [
            H("inlet_leak", "급수밸브 닫힘 불량 (물이 계속 들어옴)", 0.45,
              parts=[("INLET_VALVE", "닫힘 불량 시 교체", 1)], official_kw=("급수와 배수를 계속",),
              evidence=[
                  (lambda s: s["overfill"], 0.25, lambda s: f"세탁 중 급수 명령이 없는데 수위가 {s['overfill_max']}까지 상승 (상한 60)", "로그"),
                  (lambda s: s["has_sound"], 0, "세탁 중에도 급수 소리가 계속 들림", "소리"),
                  (_replaced("INLET_VALVE"), -0.2, "이전 방문에서 급수밸브를 이미 교체함", "이력"),
              ]),
            H("level_sensor_fe", "수위센서 이상 (수위를 낮게 읽음)", 0.3,
              parts=[("PRESSURE_SENSOR", "센서 값 이상 시 교체", 1)],
              evidence=[(lambda s: s["level_jumps"] > 0, 0.15, "수위 값이 갑자기 튀는 구간 있음", "로그")]),
        ],
        "tree": [
            T("전원을 끈 상태에서 급수구 쪽 물 흐름 확인", "전원이 꺼져도 물이 조금씩 들어옴", "급수밸브 교체", "다음 단계", "inlet_leak"),
            T("수위센서 에어호스 연결·막힘 확인", "빠짐·꺾임·물 고임", "에어호스 재연결·청소 후 재확인", "다음 단계", "level_sensor_fe"),
            T("서비스 모드에서 수위센서 값 확인", "실제 수위와 다름", "수위센서 교체", "종료 판단", "level_sensor_fe"),
        ],
    },
    "PE": {
        "title": "수위센서 이상",
        "hypotheses": [
            H("level_sensor", "수위센서(압력센서) 불량", 0.5,
              parts=[("PRESSURE_SENSOR", "센서 값 이상 시 교체", 1)], official_kw=("물 조절",),
              evidence=[(lambda s: s["level_jumps"] > 0, 0.15, lambda s: f"급수 중 수위 값이 {s['level_jumps']}번 크게 튐 (실제 물은 서서히 참)", "로그"),
                        (_replaced("PRESSURE_SENSOR"), -0.2, "이전 방문에서 수위센서를 이미 교체함", "이력")]),
            H("air_hose", "수위센서 에어호스 빠짐·막힘", 0.35, parts=[("AIR_HOSE", "빠짐·손상 시", 1)],
              evidence=[(ALWAYS, 0, "에어호스 문제도 같은 신호 이상을 만든다", "정비"),
                        (lambda s: "PRESSURE_SENSOR" in s["replaced_before"], 0.2, "수위센서 교체 후에도 재발 → 에어호스·배선 쪽 의심", "이력")]),
            H("main_pcb", "메인 PCB 수위 입력 회로 이상", 0.12, parts=[("MAIN_PCB", "센서·호스 정상일 때 최종 후보", 1)],
              evidence=[(ALWAYS, 0, "센서·호스 점검 후에도 재발할 때", "정비")]),
        ],
        "tree": [
            T("수위센서 에어호스 연결·꺾임·물 고임 확인", "빠짐·꺾임·물 고임", "재연결·청소 후 급수 테스트", "다음 단계", "air_hose"),
            T("서비스 모드에서 수위센서 값 확인", "값이 튀거나 고정됨", "수위센서 교체", "다음 단계", "level_sensor"),
            T("센서 커넥터·배선 확인", "센서·배선 정상인데 재발", "메인 PCB 점검", "종료 판단", "main_pcb"),
        ],
    },
    "NOISE": {
        "title": "에러코드 없는 소음·진동",
        "hypotheses": [
            H("bearing", lambda s: "드럼 베어링 마모" if s["drum"] else "탈수 베어링·클러치 마모", 0.3,
              parts=[("BEARING_KIT", "소음 원인 확인 시 교체", 1), ("OIL_SEAL", "베어링 교체 시 함께 교체", 1)],
              evidence=[
                  (ALWAYS, 0, lambda s: f"에러코드 없음. 고속 탈수(>{int(s['max_rpm'] * 0.6)}rpm) 구간 진동 평균 {s['spin_vib_mean']:.2f}g", "로그"),
                  (lambda s: s["growth"] > 0.2, 0.2, lambda s: f"최근 {s['trend'][2]}주간 탈수 진동이 {s['trend'][0]:.2f}→{s['trend'][1]:.2f}g로 {s['growth']:.0%} 증가 (서서히 진행)", "로그"),
                  (lambda s: s["noisy"], 0.2, lambda s: f"{s['loud_clip']['pattern']}, {s['loud_clip']['band']} 대역 평소 대비 +{s['loud_clip']['db_delta']}dB, 로그 단계와 소리 단계 일치", "소리"),
                  (_replaced("BEARING_KIT"), -0.25, "이전 방문에서 베어링을 이미 교체함", "이력"),
              ]),
            H("foreign", "이물(동전·와이어) 걸림", 0.25,
              evidence=[(ALWAYS, 0, "통 회전 시 걸리는 '딸깍·긁힘' 소리면 이 경우", "정비")]),
        ],
        "tree": [
            T("통을 손으로 돌려 유격·갈림 확인", "덜컹거림·'우웅·갈리는' 소리", "베어링 세트·오일씰 교체", "다음 단계", "bearing"),
            T("통 아래·뒷면 녹물 자국 확인", "녹물 자국 (오일씰 누수)", "베어링 세트·오일씰 교체", "다음 단계", "bearing"),
            T("고무패킹·드럼 구멍 사이 이물 확인", "동전·와이어·단추", "이물 제거 후 탈수 재확인", "다음 단계", "foreign"),
            T("세탁물 2kg 이상 넣고 탈수 단독 코스로 고속 회전", "소리 재현됨", "녹음 클립과 비교해 베어링 판단", "재현 안 됨 → 녹음 클립·진동 추세를 고객과 함께 확인하고 판정 근거를 남긴다", "bearing"),
        ],
    },
    "NORMAL": {
        "title": "이상 근거 부족",
        "hypotheses": [
            H("normal", "정상 동작 범위", 0.6,
              evidence=[(ALWAYS, 0, "에러코드 없음, 진동·소리 모두 평소 범위", "로그"),
                        (ALWAYS, 0, lambda s: f"최근 {s['trend'][2]}주 진동 추세 변화 {s['growth']:+.0%}", "로그")]),
        ],
        "tree": [
            T("출장 전 영상 상담으로 소리 확인", "평소 작동음 범위", "정상 작동음 안내, 출장 취소 제안", "이상음 확인 → 소음 점검으로 방문", "normal"),
        ],
    },
}
RULES["LE1"] = RULES["LE"]
RULES["E3"] = RULES["OE"]


def pick(s):
    """신호로 어떤 규칙을 쓸지 고른다."""
    c = s["code"]
    if c in RULES:
        return c
    if c:
        return None  # 규칙이 없는 코드
    return "NOISE" if s["noisy"] or s["growth"] > 0.2 else "NORMAL"
