// Arduino Mega 2560: 버튼 한쪽은 표시된 핀, 다른 쪽은 GND에 연결.
// D8은 배선 확인용 임시 GND(LOW 출력), LED는 D13 사용.
const byte PIN8_AS_GND = 8;
const byte LED_ALERT = 13;
const unsigned long DEBOUNCE_MS = 50;
struct Button { byte pin; const char *message; bool stable; bool reading; unsigned long changedAt; };
Button buttons[] = {
  {2, "ANOMALY:COIN", HIGH, HIGH, 0},    // 금속 충돌
  {4, "RESET", HIGH, HIGH, 0},           // 리셋
  {5, "ANOMALY:IMPACT", HIGH, HIGH, 0},  // 탈수 치우침
  {6, "ANOMALY:RATTLE", HIGH, HIGH, 0},  // 덜덜 진동
  {7, "ANOMALY:SQUEAK", HIGH, HIGH, 0},  // 끽끽 마찰
  {9, "ANOMALY:WATER", HIGH, HIGH, 0},   // 급수 쉬익
};

void setup() {
  for (Button &button : buttons) pinMode(button.pin, INPUT_PULLUP);
  pinMode(PIN8_AS_GND, OUTPUT);
  digitalWrite(PIN8_AS_GND, LOW);
  pinMode(LED_ALERT, OUTPUT);
  digitalWrite(LED_ALERT, LOW);
  Serial.begin(9600);
  Serial.println("READY");
}

void loop() {
  for (Button &button : buttons) {
    bool reading = digitalRead(button.pin);
    if (reading != button.reading) button.changedAt = millis();
    if (millis() - button.changedAt >= DEBOUNCE_MS && reading != button.stable) {
      button.stable = reading;
      if (reading == LOW) {
        Serial.println(button.message);
        digitalWrite(LED_ALERT, button.pin == 4 ? LOW : HIGH);
      }
    }
    button.reading = reading;
  }
  if (Serial.available()) {
    String command = Serial.readStringUntil('\n');
    command.trim();
    if (command == "LED:RED") digitalWrite(LED_ALERT, HIGH);
    else if (command == "LED:OFF") digitalWrite(LED_ALERT, LOW);
  }
}
