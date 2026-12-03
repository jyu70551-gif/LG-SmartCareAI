/*
  피에조 진동 센서 -> 노트북 스트리밍 (Arduino Uno / Nano, ATmega328P 16MHz)

  - A0 을 11,025Hz 로 읽어 (10비트, 0~1023) USB 시리얼 1,000,000 baud 로 보낸다.
  - 버튼(D2 ~ GND)을 누를 때마다 녹음 시작/끝 표시를 보낸다. 녹음 중에는 D13 LED 켜짐.
  - 노트북 쪽: src/live.py (live, record 모드)

  보내는 형식
    샘플 1개 = 2바이트: [0x80 | (값 >> 7)] [값 & 0x7F]
    버튼: 0xF0 = 시작, 0xF1 = 끝      (샘플 바이트와 겹치지 않는 값)
    -> 초당 22,050바이트. 1M baud(초당 약 100,000바이트)면 여유 있음.

  회로 (팀 결정, tools/device_sim.py 모의 결과)
    피에조 -> op-amp 버퍼(전압 따라가기) -> A0
    A0 기준 전압 2.5V: 10MΩ 저항 두 개로 5V/GND 사이 중간 전압을 피에조에 걸어 준다.
    100kΩ 처럼 작은 저항을 쓰면 160Hz 아래(탈수 회전음)가 깎인다.
    소리가 커서 0 또는 1023 에 자주 닿으면 증폭을 줄인다.
*/

const uint8_t BUTTON_PIN = 2;
const uint8_t LED_PIN = 13;
const uint8_t START_MARK = 0xF0;
const uint8_t STOP_MARK = 0xF1;

// 링 버퍼: 타이머 인터럽트가 채우고 loop() 가 보낸다. 256칸 = 약 23ms 여유.
volatile uint16_t buf[256];
volatile uint8_t head = 0;   // uint8_t 라서 255 다음 0 으로 자동으로 돈다
volatile uint8_t tail = 0;
volatile bool recording = false;
volatile uint16_t overflow = 0;

void setup() {
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  pinMode(LED_PIN, OUTPUT);
  Serial.begin(1000000);

  // ADC: 기준 AVcc(5V), 입력 A0, 분주 16 -> ADC 클럭 1MHz, 변환 1번 약 13us
  ADMUX = _BV(REFS0);
  ADCSRA = _BV(ADEN) | _BV(ADPS2);
  ADCSRA |= _BV(ADSC);                       // 첫 변환

  // Timer1 CTC: 16MHz / (1450 + 1) = 11,026.9Hz (11,025Hz 와 0.02% 차이)
  noInterrupts();
  TCCR1A = 0;
  TCCR1B = _BV(WGM12) | _BV(CS10);           // CTC, 분주 1
  OCR1A = 1450;
  TIMSK1 = _BV(OCIE1A);
  interrupts();
}

// 11,025Hz 마다: 지난번 변환 결과를 읽고 다음 변환을 시작한다 (변환 13us < 간격 91us)
ISR(TIMER1_COMPA_vect) {
  uint16_t v = ADC;
  ADCSRA |= _BV(ADSC);
  uint8_t next = head + 1;
  if (next == tail) { overflow++; return; }  // 시리얼이 못 따라가면 버림
  buf[head] = v;
  head = next;
}

void checkButton() {
  static bool last = HIGH;
  static unsigned long changedAt = 0;
  bool now = digitalRead(BUTTON_PIN);
  if (now != last && millis() - changedAt > 50) {   // 50ms 떨림 무시
    changedAt = millis();
    last = now;
    if (now == LOW) {                               // 눌렀을 때
      recording = !recording;
      digitalWrite(LED_PIN, recording ? HIGH : LOW);
      Serial.write(recording ? START_MARK : STOP_MARK);
    }
  }
}

void loop() {
  checkButton();
  while (tail != head && Serial.availableForWrite() >= 2) {
    uint16_t v = buf[tail];
    tail++;
    Serial.write((uint8_t)(0x80 | (v >> 7)));
    Serial.write((uint8_t)(v & 0x7F));
  }
}
