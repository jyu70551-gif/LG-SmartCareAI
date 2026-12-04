/* LG SmartCare controller — Arduino Mega 2560
   D2: coin/foreign-object button to GND; D3: bearing button to GND; D4: reset button to GND.
   D8: LED anode through a 220 ohm resistor; LED cathode to GND. Buttons use INPUT_PULLUP. */
const byte COIN_BUTTON = 2, BEARING_BUTTON = 3, RESET_BUTTON = 4, ALERT_LED = 8;
const unsigned long DEBOUNCE_MS = 50;
struct Button { byte pin; bool stableState; bool lastReading; unsigned long changedAt; };
Button buttons[] = {{COIN_BUTTON, HIGH, HIGH, 0}, {BEARING_BUTTON, HIGH, HIGH, 0}, {RESET_BUTTON, HIGH, HIGH, 0}};
void setup() { Serial.begin(9600); for (Button &button : buttons) pinMode(button.pin, INPUT_PULLUP); pinMode(ALERT_LED, OUTPUT); digitalWrite(ALERT_LED, LOW); Serial.println("READY"); }
void checkButton(Button &button, const char *message) { bool reading = digitalRead(button.pin); if (reading != button.lastReading) button.changedAt = millis(); if (millis() - button.changedAt >= DEBOUNCE_MS && reading != button.stableState) { button.stableState = reading; if (reading == LOW) Serial.println(message); } button.lastReading = reading; }
void handleCommands() { if (!Serial.available()) return; String command = Serial.readStringUntil('\n'); command.trim(); if (command == "LED:RED") digitalWrite(ALERT_LED, HIGH); else if (command == "LED:OFF") digitalWrite(ALERT_LED, LOW); }
void loop() { checkButton(buttons[0], "ANOMALY:COIN"); checkButton(buttons[1], "ANOMALY:BEARING"); checkButton(buttons[2], "RESET"); handleCommands(); }
