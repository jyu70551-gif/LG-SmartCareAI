# LG SmartCare AI 세탁기 시뮬레이터

LG 통돌이와 트롬 드럼의 외형을 참고한 독립형 3D 시연 앱입니다. 모델은 Three.js 지오메트리와 재질로 구성합니다.

## 실행

Node.js 22.12 이상과 npm을 사용합니다. PowerShell에서는 다음 명령을 실행합니다.

```powershell
cd washer-simulator
npm.cmd ci
npm.cmd run dev
```

터미널에 표시되는 로컬 주소를 WebGL 2 지원 브라우저에서 엽니다.

```powershell
npm.cmd run build
npm.cmd run preview
```

빌드 결과는 `dist/`에 생성됩니다.

## 아이폰 표시창

노트북에서 `npm.cmd run dev`를 실행하고 `http://localhost:5173`에서 시뮬레이터를 엽니다. 같은 네트워크에 연결된 아이폰에서는 Safari로 Vite의 `Network` 주소에 `/display`를 붙여 열고 가로로 돌립니다.

시뮬레이터의 3D 패널에 `E1`이 뜨면 아이폰에도 같은 코드가 표시됩니다. 정상 시나리오로 돌아오거나 보드에서 `RESET`을 받으면 검은 화면으로 돌아갑니다. `npm.cmd run preview`로 실행할 때는 포트 `4173`을 사용합니다.

## 시연

- 트롬 드럼이나 통돌이를 선택합니다. 드래그로 회전하고, 마우스 휠이나 터치 핀치로 확대·축소합니다. 우측 상단 버튼으로 시점을 복원합니다.
- 세탁은 45초 동안 저속으로 방향을 교대합니다. 헹굼은 30초 동안 한 방향으로 저속 회전합니다. 탈수는 20초 동안 빠르게 회전하며 본체가 미세하게 진동합니다. 시간과 속도는 시연용입니다.
- 작동을 정지하면 회전이 감속하고 타이머가 멈춥니다. 재개하면 남은 시간부터 이어집니다. 작동 중에는 기종과 코스 선택이 잠깁니다.
- 정상과 이상은 상태 시나리오에서 수동으로 전환합니다. AI 추론 연결은 아직 구현되지 않았습니다.

## 폴더 구조

| 위치 | 역할 |
| --- | --- |
| `src/models/` | 통돌이와 드럼 모델, 공통 부품, 회전과 진동, 조명 및 카메라 |
| `src/ui/` | 조작 UI, 상태 표시, 반응형 레이아웃 |
| `src/state/simulator.ts` | 코스 정보, 시뮬레이터 상태, 시간 계산 |
| `src/services/audio.ts` | 기종·코스·상태별 오디오 재생 인터페이스 |
| `src/services/arduino.ts` | Arduino 연결, 시작, 정지, 해제 인터페이스 |
| `src/services/inference.ts` | 오디오 입력과 실제 추론 결과를 위한 API 인터페이스 |
| `src/services/automation.ts` | n8n과 기존 챗봇에 진단 이벤트를 전달하기 위한 인터페이스 |

각 서비스의 구현체는 향후 연결할 수 있도록 타입으로 정의되어 있습니다.

## 제품 참고

- [LG 통돌이 컴포트 T19OZ0](https://www.lge.co.kr/product/washing-machines/t19oz0)
- [LG 트롬 오브제컬렉션 FX24KNT](https://www.lge.co.kr/product/washing-machines/fx24knt)
