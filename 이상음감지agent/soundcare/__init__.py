"""soundcare — 세탁기 소리로 '평소와 다른 지속 이상음'과 '탈수 느림'을 찾는 판정 모듈.

흐름: 녹음 → ① 단계(stage) → ②-c 지속 이상음(baseline, normal_range, events) + ②-b 탈수 rpm(rpm)
      → ⑤ 반복 집계(events.RepeatCounter) → 안내(monitor). 설정값은 config.py 한 곳에 있다.
"""
from .monitor import WasherMonitor
