# 아두이노 버튼 → 아이폰 에러코드 화면

아두이노 소리 버튼을 누르면 아이폰에 해당 에러코드를 띄운다. 노트북이 USB 시리얼을 읽어서 두 곳으로 보낸다.

- **웹 화면**: 아이폰 사파리에서 `http://<노트북IP>:8790`을 열면 에러코드가 크게 표시된다. 화면은 실시간으로 바뀐다.
- **ntfy 푸시**: `.env`에 `NTFY_TOPIC`이 있으면 잠금화면 알림도 보낸다. 알림을 누르면 웹 화면이 열린다.

## 에러코드
버튼별 코드는 washer-simulator(`codex/washer-error-codes`)와 같다.

| 버튼 | 시리얼 신호 | 코드 | 설명 |
|---|---|---|---|
| D2 | ANOMALY:COIN | S01 | 금속 충돌음 |
| D5 | ANOMALY:IMPACT | UE | 탈수 중 세탁물 쏠림 |
| D6 | ANOMALY:RATTLE | S03 | 덜덜 진동 |
| D7 | ANOMALY:SQUEAK | S04 | 끙끙 마찰음 |
| D9 | ANOMALY:WATER | IE | 급수 불량 |
| D4 | RESET | — | 화면을 "정상"으로 되돌림 |

## 실행
```bash
pip install pyserial
python arduino/error_code_app/error_code_app.py            # 아두이노 자동 탐색 + 푸시
python arduino/error_code_app/error_code_app.py --port COM3
python arduino/error_code_app/error_code_app.py --no-serial --no-push   # 아두이노 없이 화면만
curl -X POST "http://127.0.0.1:8790/press?signal=ANOMALY:COIN"          # 테스트 신호
```

## 아이폰 설정
1. 아이폰과 노트북을 같은 와이파이에 연결한다.
2. 사파리에서 실행 로그에 나온 주소(`http://<노트북IP>:8790`)를 연다.
3. 공유 → "홈 화면에 추가"를 누르면 앱처럼 전체 화면으로 열린다.
4. "알림음 · 화면 켜두기 켜기" 버튼을 한 번 누른다. iOS는 사용자가 한 번 눌러야 소리가 난다.
5. 잠금화면 알림을 받으려면 ntfy 앱을 설치하고 `.env`의 토픽을 구독한다.

## 주의
- 시리얼 포트는 한 프로그램만 열 수 있다. washer-simulator에서 아두이노를 연결(Web Serial)해 두었다면 이 앱은 포트를 열지 못한다. 둘 중 하나만 연결한다.
- 윈도우 네트워크가 "공용"이면 방화벽이 아이폰 접속을 막을 수 있다. 이때는 관리자 PowerShell에서 8790 포트를 허용한다.
- ntfy 전송은 5초 타임아웃이다. 실패해도 웹 화면 표시는 계속된다.
