// FlySky FS-R6B receiver -> ESP32 -> USB serial (6 PWM channels)
//
// Wiring: receiver CH1..CH6 signal pins -> ESP32 GPIO 32, 33, 25, 26, 27, 14 (same as before),
//         receiver + / - from a 5 V supply, receiver ground tied to ESP32 GND.
//
// Output, 100 lines per second, 115200 baud:
//   RC,<seq>,<ch1>,<ch2>,<ch3>,<ch4>,<ch5>,<ch6>,<stale_mask>,<checksum>
//   ch*        pulse width in microseconds (last valid pulse)
//   stale_mask bit i set = channel i+1 has had no valid pulse for STALE_US (wire off, receiver off)
//   checksum   XOR of all characters between "RC," and the last comma, as decimal
//
// Note: the FS-R6B keeps sending the LAST positions when the transmitter is switched off or out of
// range (it has no failsafe output on most channels). The PC side therefore treats a disarmed arm
// switch as STOP, and you must centre the sticks and disarm before switching the transmitter off.

const int PINS[6] = {32, 33, 25, 26, 27, 14};
const unsigned long STALE_US = 100000;   // 100 ms without a valid pulse -> stale (a frame is ~20 ms)
const unsigned long PERIOD_MS = 10;      // 100 Hz output

volatile unsigned long riseTime[6];
volatile unsigned long lastValid[6];
volatile int pulseWidth[6] = {1500, 1500, 1000, 1500, 1500, 1500};

void IRAM_ATTR handleInterrupt(int ch) {
  unsigned long now = micros();
  if (digitalRead(PINS[ch]) == HIGH) {
    riseTime[ch] = now;
  } else {
    unsigned long dt = now - riseTime[ch];
    if (dt >= 800 && dt <= 2200) {        // RC servo pulses are 1000-2000 us; reject glitches
      pulseWidth[ch] = (int)dt;
      lastValid[ch] = now;
    }
  }
}

void IRAM_ATTR isr0() { handleInterrupt(0); }
void IRAM_ATTR isr1() { handleInterrupt(1); }
void IRAM_ATTR isr2() { handleInterrupt(2); }
void IRAM_ATTR isr3() { handleInterrupt(3); }
void IRAM_ATTR isr4() { handleInterrupt(4); }
void IRAM_ATTR isr5() { handleInterrupt(5); }

unsigned long seq = 0;
unsigned long nextOut = 0;

void setup() {
  Serial.begin(115200);
  void (*isrs[6])() = {isr0, isr1, isr2, isr3, isr4, isr5};
  for (int i = 0; i < 6; i++) {
    pinMode(PINS[i], INPUT);
    lastValid[i] = 0;
    attachInterrupt(digitalPinToInterrupt(PINS[i]), isrs[i], CHANGE);
  }
}

void loop() {
  unsigned long nowMs = millis();
  if ((long)(nowMs - nextOut) < 0) return;
  nextOut = nowMs + PERIOD_MS;

  int pw[6];
  unsigned long lv[6];
  noInterrupts();                          // consistent snapshot of all 6 channels
  for (int i = 0; i < 6; i++) { pw[i] = pulseWidth[i]; lv[i] = lastValid[i]; }
  interrupts();

  unsigned long nowUs = micros();
  int stale = 0;
  for (int i = 0; i < 6; i++) {
    if (lv[i] == 0 || nowUs - lv[i] > STALE_US) stale |= (1 << i);
  }

  char body[64];
  int n = snprintf(body, sizeof(body), "%lu,%d,%d,%d,%d,%d,%d,%d",
                   seq++, pw[0], pw[1], pw[2], pw[3], pw[4], pw[5], stale);
  unsigned char cs = 0;
  for (int i = 0; i < n; i++) cs ^= (unsigned char)body[i];
  Serial.print("RC,");
  Serial.print(body);
  Serial.print(",");
  Serial.println(cs);
}
