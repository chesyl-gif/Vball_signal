/*
 * Volleyball Referee Signal Display - ESP32 + 16x4 I2C LCD + Two Push Buttons + Active DC Buzzer
 * -----------------------------------------------------------------------------------------------
 * Receives armed signal categories from Python (115200 baud):
 *   - ARM|1|<LABEL> : Armed signal belongs to Button 1 (Display Only, NO buzzer)
 *   - ARM|2|<LABEL> : Armed signal belongs to Button 2 (Buzzer + Display)
 *   - DISARM        : Clear any unconfirmed pending signal while in READY state
 *
 * Operation:
 *   - Unconfirmed AI signals stay hidden from the LCD ("READY" screen remains shown).
 *   - Pressing Button 1 (GPIO 18) when an ARM|1 signal is ready -> displays signal for 5 s (no sound).
 *   - Pressing Button 2 (GPIO 19) when an ARM|2 signal is ready -> pulses Active DC Buzzer (GPIO 25)
 *     for 1 s with a whistle-like referee cadence and displays signal for 5 s.
 *   - Wrong button, missing signal, simultaneous button press, or held button -> ignored.
 *   - After 5,000 ms, clears LCD back to READY and sends DONE to Python.
 *
 * Wiring (ESP32 Dev Module):
 *   - 16x4 I2C LCD : GND->GND, VCC->VIN (5V), SDA->GPIO 21, SCL->GPIO 22
 *   - Button 1     : GPIO 18 <-> Switch <-> GND (uses internal INPUT_PULLUP, active-LOW)
 *   - Button 2     : GPIO 19 <-> Switch <-> GND (uses internal INPUT_PULLUP, active-LOW)
 *   - Active Buzzer: (+) -> GPIO 25, (-) -> GND
 */

#include <Wire.h>
#include <LiquidCrystal_I2C.h>

#define I2C_SDA 21
#define I2C_SCL 22
#define SERIAL_BAUD 115200

// Two momentary push buttons (active-LOW with internal INPUT_PULLUP) and Active DC Buzzer
#define BTN1_PIN 18
#define BTN2_PIN 19
#define BUZZER_PIN 25

// Standard HD44780 16x4 DDRAM offsets {0x00, 0x40, 0x10, 0x50}
#define USE_16X4_DDRAM_FIX 1

// Non-blocking timing constants
#define DEBOUNCE_MS 50UL
#define DISPLAY_HOLD_MS 5000UL
#define SCROLL_STEP_MS 350UL

enum SystemState {
  STATE_READY = 0,
  STATE_DISPLAY = 1
};

struct DebouncedButton {
  uint8_t pin;
  int lastRaw;
  int stableState;
  unsigned long lastChangeMs;
};

LiquidCrystal_I2C* lcd = nullptr;
uint8_t detectedAddr = 0x27;

SystemState sysState = STATE_READY;
unsigned long displayStartMs = 0;

// Armed signal buffer (kept hidden from LCD until matching button confirms)
bool hasArmedSignal = false;
uint8_t armedCategory = 0;  // 1 = Button 1 (no buzzer), 2 = Button 2 (with buzzer)
String armedLabel = "";

// Serial line & LCD row cache
String serialBuffer = "";
String currentRows[4] = {"", "", "", ""};
String lcdMode = "";
String activeDisplayedSignal = "";

// Long-label non-blocking marquee scroll
bool scrollActive = false;
String scrollText = "";
size_t scrollIndex = 0;
unsigned long lastScrollMs = 0;

// Non-blocking Active DC Buzzer 1-second whistle-like cadence (1000 ms total)
// Pattern: ON 200 ms -> OFF 50 ms -> ON 750 ms -> OFF
bool buzzerActive = false;
uint8_t buzzerPhase = 0;
unsigned long buzzerPhaseStartMs = 0;
const unsigned long BUZZER_PHASES_MS[3] = {200UL, 50UL, 750UL};
const uint8_t BUZZER_LEVELS[3] = {HIGH, LOW, HIGH};

DebouncedButton btn1 = {BTN1_PIN, HIGH, HIGH, 0};
DebouncedButton btn2 = {BTN2_PIN, HIGH, HIGH, 0};

uint8_t scanLcdAddress() {
  const uint8_t priorityAddrs[] = {0x27, 0x3F, 0x26, 0x20, 0x38};
  for (uint8_t i = 0; i < sizeof(priorityAddrs); i++) {
    Wire.beginTransmission(priorityAddrs[i]);
    if (Wire.endTransmission() == 0) {
      return priorityAddrs[i];
    }
  }
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      return addr;
    }
  }
  return 0x27;
}

String fit16(const String& text) {
  String out = text;
  if (out.length() > 16) {
    out = out.substring(0, 16);
  }
  while (out.length() < 16) {
    out += ' ';
  }
  return out;
}

void setCursor16x4(uint8_t col, uint8_t row) {
  if (!lcd) return;
  if (row > 3) row = 3;
  if (col > 15) col = 15;

#if USE_16X4_DDRAM_FIX
  static const uint8_t rowOffsets[4] = {0x00, 0x40, 0x10, 0x50};
  lcd->command(0x80 | (col + rowOffsets[row]));
#else
  lcd->setCursor(col, row);
#endif
}

void writeRowIfChanged(uint8_t row, const String& rawText) {
  if (!lcd || row > 3) return;
  String text = fit16(rawText);
  if (text == currentRows[row]) {
    return;
  }
  currentRows[row] = text;
  setCursor16x4(0, row);
  lcd->print(text);
}

void clearLcdClean() {
  if (!lcd) return;
  lcd->clear();
  delay(2);
  for (int i = 0; i < 4; i++) {
    currentRows[i] = "                ";
  }
}

void showReadyScreen() {
  if (lcdMode == "READY") {
    return;
  }
  scrollActive = false;
  scrollText = "";
  scrollIndex = 0;
  lcdMode = "READY";
  activeDisplayedSignal = "";

  clearLcdClean();
  writeRowIfChanged(0, "REFEREE SIGNAL");
  writeRowIfChanged(1, "READY");
  writeRowIfChanged(2, "");
  writeRowIfChanged(3, "");
}

bool wrapSignalAcross3Rows(const String& label, String outLines[3]) {
  for (int i = 0; i < 3; i++) {
    outLines[i] = "";
  }

  int lineIdx = 0;
  int start = 0;
  int n = label.length();

  while (start < n) {
    while (start < n && label[start] == ' ') {
      start++;
    }
    if (start >= n) {
      break;
    }

    int spacePos = label.indexOf(' ', start);
    int endPos = (spacePos < 0) ? n : spacePos;
    String word = label.substring(start, endPos);
    start = endPos + 1;

    if (word.length() > 16) {
      return false;
    }

    if (outLines[lineIdx].length() == 0) {
      outLines[lineIdx] = word;
    } else if (outLines[lineIdx].length() + 1 + word.length() <= 16) {
      outLines[lineIdx] += " ";
      outLines[lineIdx] += word;
    } else {
      lineIdx++;
      if (lineIdx >= 3) {
        return false;
      }
      outLines[lineIdx] = word;
    }
  }

  return true;
}

void displayConfirmedSignal(const String& label) {
  lcdMode = "SIG";
  activeDisplayedSignal = label;
  scrollActive = false;
  scrollIndex = 0;

  clearLcdClean();
  writeRowIfChanged(0, "REFEREE SIGNAL");

  String wrapped[3];
  if (wrapSignalAcross3Rows(label, wrapped)) {
    writeRowIfChanged(1, wrapped[0]);
    writeRowIfChanged(2, wrapped[1]);
    writeRowIfChanged(3, wrapped[2]);
  } else {
    scrollActive = true;
    scrollText = label + "   ";
    scrollIndex = 0;
    lastScrollMs = millis();
    writeRowIfChanged(1, scrollText.substring(0, 16));
    writeRowIfChanged(2, "");
    writeRowIfChanged(3, "");
  }
}

void updateScrollIfNeeded() {
  if (!scrollActive || scrollText.length() <= 16) {
    return;
  }
  unsigned long now = millis();
  if ((now - lastScrollMs) < SCROLL_STEP_MS) {
    return;
  }
  lastScrollMs = now;

  scrollIndex = (scrollIndex + 1) % scrollText.length();
  String window = "";
  for (size_t i = 0; i < 16; i++) {
    window += scrollText[(scrollIndex + i) % scrollText.length()];
  }
  writeRowIfChanged(1, window);
}

void startBuzzerCadence() {
  buzzerActive = true;
  buzzerPhase = 0;
  buzzerPhaseStartMs = millis();
  digitalWrite(BUZZER_PIN, BUZZER_LEVELS[0]);
}

void stopBuzzer() {
  buzzerActive = false;
  buzzerPhase = 0;
  digitalWrite(BUZZER_PIN, LOW);
}

void updateBuzzer() {
  if (!buzzerActive) {
    return;
  }
  unsigned long now = millis();
  if ((now - buzzerPhaseStartMs) >= BUZZER_PHASES_MS[buzzerPhase]) {
    buzzerPhase++;
    if (buzzerPhase >= 3) {
      stopBuzzer();
    } else {
      buzzerPhaseStartMs = now;
      digitalWrite(BUZZER_PIN, BUZZER_LEVELS[buzzerPhase]);
    }
  }
}

// Returns true ONLY on a new debounced falling edge (HIGH -> LOW press)
bool pollButtonNewPress(DebouncedButton& btn, unsigned long now) {
  int raw = digitalRead(btn.pin);
  if (raw != btn.lastRaw) {
    btn.lastRaw = raw;
    btn.lastChangeMs = now;
  }
  if ((now - btn.lastChangeMs) >= DEBOUNCE_MS) {
    if (raw != btn.stableState) {
      btn.stableState = raw;
      if (btn.stableState == LOW) {
        return true;
      }
    }
  }
  return false;
}

void handleSerialCommand(String line) {
  line.trim();
  if (line.length() == 0) {
    return;
  }

  if (line == "DISARM" || line == "WAIT" || line == "CLEAR") {
    hasArmedSignal = false;
    armedCategory = 0;
    armedLabel = "";
    return;
  }

  // Format: ARM|<1 or 2>|<SIGNAL LABEL>
  if (line.startsWith("ARM|")) {
    // Ignore incoming re-arms while 10-second confirmation display is active
    if (sysState == STATE_DISPLAY) {
      return;
    }
    int sep2 = line.indexOf('|', 4);
    if (sep2 < 0) {
      return;
    }
    int cat = line.substring(4, sep2).toInt();
    String lbl = line.substring(sep2 + 1);
    lbl.trim();
    if ((cat == 1 || cat == 2) && lbl.length() > 0) {
      hasArmedSignal = true;
      armedCategory = static_cast<uint8_t>(cat);
      armedLabel = lbl;
    }
  }
}

void processConfirmationButtons() {
  unsigned long now = millis();
  bool b1Edge = pollButtonNewPress(btn1, now);
  bool b2Edge = pollButtonNewPress(btn2, now);

  // Lock out repeated triggers during the 10-second display window
  if (sysState == STATE_DISPLAY) {
    return;
  }

  // Reject simultaneous button presses
  bool b1Held = (btn1.stableState == LOW);
  bool b2Held = (btn2.stableState == LOW);
  if ((b1Edge && b2Edge) || (b1Edge && b2Held) || (b2Edge && b1Held)) {
    return;
  }

  // Ignore if AI has not currently recognized a valid signal
  if (!hasArmedSignal || armedLabel.length() == 0) {
    return;
  }

  // Button 1: Confirm Category 1 ONLY -> Display on 16x4 LCD for 5 s (NO buzzer)
  if (b1Edge && armedCategory == 1) {
    String confirmed = armedLabel;
    hasArmedSignal = false;
    armedCategory = 0;
    armedLabel = "";

    stopBuzzer();
    sysState = STATE_DISPLAY;
    displayStartMs = now;
    displayConfirmedSignal(confirmed);
    Serial.print("ACK|");
    Serial.println(confirmed);
    return;
  }

  // Button 2: Confirm Category 2 ONLY -> 1 s Active DC Buzzer + Display on 16x4 LCD for 5 s
  if (b2Edge && armedCategory == 2) {
    String confirmed = armedLabel;
    hasArmedSignal = false;
    armedCategory = 0;
    armedLabel = "";

    startBuzzerCadence();
    sysState = STATE_DISPLAY;
    displayStartMs = now;
    displayConfirmedSignal(confirmed);
    Serial.print("ACK|");
    Serial.println(confirmed);
    return;
  }
}

void setup() {
  Serial.begin(SERIAL_BAUD);
  Wire.begin(I2C_SDA, I2C_SCL);

  pinMode(BTN1_PIN, INPUT_PULLUP);
  pinMode(BTN2_PIN, INPUT_PULLUP);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);

  detectedAddr = scanLcdAddress();
  lcd = new LiquidCrystal_I2C(detectedAddr, 16, 4);
  lcd->init();
  lcd->backlight();
  lcd->clear();

  sysState = STATE_READY;
  showReadyScreen();

  Serial.println("READY");
}

void loop() {
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());
    if (c == '\r') {
      continue;
    }
    if (c == '\n') {
      if (serialBuffer.length() > 0) {
        handleSerialCommand(serialBuffer);
        serialBuffer = "";
      }
    } else if (serialBuffer.length() < 128) {
      serialBuffer += c;
    }
  }

  processConfirmationButtons();
  updateBuzzer();

  if (sysState == STATE_DISPLAY) {
    updateScrollIfNeeded();
    if ((millis() - displayStartMs) >= DISPLAY_HOLD_MS) {
      stopBuzzer();
      sysState = STATE_READY;
      hasArmedSignal = false;
      armedCategory = 0;
      armedLabel = "";
      showReadyScreen();
      Serial.println("DONE");
    }
  }
}
