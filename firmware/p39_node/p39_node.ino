/*
  Project 39: sensor node firmware (FINAL BUILD)
  ==============================================
  Board: ESP32 Dev Module (ESP32 DevKit V1, 38 pin, CP2102 USB chip)
  Reads, once per second:
    MPU6050 (or MPU6500 lookalike)  vibration RMS and peak over a 0.5 s window (200 Hz)
    INA219                          machine supply voltage and machine current
                                    (on its own I2C bus: SDA 33, SCL 26; MPU6050 uses SDA 21, SCL 22)
    DS18B20                         machine body temperature (probe next to the heater)
    ACS712 20A                      heater current (through a 10k/20k divider)
    Voltage divider 47k/10k         supply voltage BEFORE the sag resistor
  Sends each reading as one line of JSON:
    over Wi-Fi to the laptop (public MQTT broker, topic below), and
    over the USB cable (Serial, 115200 baud), so monitor.py --usb also works.

  Design notes (explain these in the viva):
  - Missing sensors are reported and looked for again every 3 s; the program never
    stops. If the vibration sensor loses contact it is marked lost, so no stale value
    is ever sent as if it were new.
  - Lookalike MPU chips (ID 0x70, MPU6500 family) are read directly from registers,
    because the Adafruit library rejects them.
  - NO fallback temperature: if the DS18B20 is missing, temp_c is sent as null.
    The MPU chip sits in a different place, so mixing the two would corrupt training data.
  - Analog inputs use ADC1 pins (34, 35) only: ADC2 pins stop working while Wi-Fi is on.
  - The ACS712 zero point is measured at start-up: the HEATER MUST BE OFF when the
    ESP32 starts (or press EN after switching the heater off).
  - Motor noise can corrupt single I2C reads. Each vibration sample is retried up to
    3 times (resetting the bus between tries); a window is kept if at least 70 of its
    100 samples are good. The sensor is only marked lost after 3 bad windows in a row.
    The MPU bus runs at 100 kHz, which tolerates noise better than faster speeds.
    Samples are timed by the clock, so the window stays 0.5 s at 200 Hz.

  The ONLY lines you must change are the Wi-Fi name and password below.
*/

#include <WiFi.h>
#include <PubSubClient.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_INA219.h>
#include <OneWire.h>
#include <DallasTemperature.h>

// ================= CHANGE THESE TWO LINES =================
const char* WIFI_NAME     = "PUT_YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "PUT_YOUR_WIFI_PASSWORD";
// ===========================================================
// The Wi-Fi must be 2.4 GHz. iPhone hotspot: turn ON "Maximise Compatibility".
// Copy the name EXACTLY (capitals, spaces, and the curly apostrophe that iPhones use).
// Easiest: rename the phone or router network to something simple like  P39rig .

// Safety warning threshold for the heater (the dashboard also alarms)
const float TEMP_WARN_C = 60.0;

// ---------- Where the data goes ----------
const char* MQTT_HOST  = "broker.hivemq.com";          // free public broker
const int   MQTT_PORT  = 1883;
const char* MQTT_TOPIC = "pinnacle5/p39/final/rig1";   // must match TOPIC in ml/p39_common.py

// ---------- Pins ----------
const int SDA_PIN      = 21;   // I2C bus 0 data  (MPU6050)
const int SCL_PIN      = 22;   // I2C bus 0 clock (MPU6050)
const int INA_SDA_PIN  = 33;   // I2C bus 1 data  (INA219, on its own bus)
const int INA_SCL_PIN  = 26;   // I2C bus 1 clock (INA219, on its own bus)
const int ONE_WIRE_PIN = 18;   // DS18B20 data (yellow) + 4.7k resistor to 3.3 V. Pin 18 is not an
                               // RTC pin, so the internal pull-up also stays on as a backup.
const int ACS_PIN      = 34;   // ACS712 OUT through the 10k/20k divider (ADC1)
const int SUPPLY_PIN   = 35;   // supply voltage through the 47k/10k divider (ADC1)
const int LED_PIN      = 2;    // built-in blue light: blinks once per reading

// ---------- ACS712 settings ----------
const float ACS_SENS_V_PER_A = 0.100;  // 20A version: 0.100 V per amp (5A = 0.185, 30A = 0.066)
const float DIVIDER_RATIO    = 20.0 / (10.0 + 20.0);   // 10k top, 20k bottom = 0.667
                                       // (keeps the ACS712's up-to-5 V output under 3.3 V)

// ---------- Supply voltage divider ----------
const float SUPPLY_RATIO = 10.0 / (47.0 + 10.0);       // 47k top, 10k bottom = 0.175
float SUPPLY_CAL = 1.000;   // calibration: set to (multimeter reading / supply_v shown), once

// ---------- Timing ----------
const int VIB_SAMPLES = 100;           // 100 samples x 5 ms = 0.5 s window
const int VIB_DT_MS   = 5;
const unsigned long PUBLISH_MS = 1000; // one reading per second

// ---------- Noise tolerance for the vibration sensor ----------
const uint32_t I2C_HZ           = 100000; // MPU bus speed (slower = more noise-resistant)
const int MIN_GOOD_SAMPLES      = 70;     // keep a window if at least 70 of 100 samples are good
const int LOST_AFTER_BAD_WINDOWS = 3;     // only mark the MPU lost after 3 bad windows in a row

WiFiClient net;
PubSubClient mqtt(net);
Adafruit_MPU6050 mpu;
Adafruit_INA219 ina219;
OneWire oneWire(ONE_WIRE_PIN);
DallasTemperature ds18b20(&oneWire);

bool mpuOK = false;
int  mpuMode = 0;          // 0 = not found, 1 = Adafruit library, 2 = direct register reading
uint8_t mpuAddr = 0x68;
uint8_t mpuWho = 0;        // chip ID read from register 0x75
String lastScan = "";
unsigned long lastRetry = 0;
int badWindows = 0;          // windows in a row with too few good samples
unsigned long i2cGlitches = 0;   // bad reads that were recovered (reported every 10 s)
unsigned long lastGlitchReport = 0;
bool inaOK = false;
int  dsCount = 0;
bool wifiFilledIn = false;
float acsZeroV = 2.5;
float mpuTempC = NAN;
float vibBuf[VIB_SAMPLES];
unsigned long lastPublish = 0, lastWifiTry = 0, lastMqttTry = 0;
bool ledState = false;
String clientId;

// ---------------------------------------------------------------------------
// The MPU6050 is on bus 0 (Wire, pins 21/22); the INA219 is on bus 1 (Wire1, pins 33/26).
bool presentOn(TwoWire &bus, uint8_t addr) {
  bus.beginTransmission(addr);
  return bus.endTransmission() == 0;
}

bool present(uint8_t addr) {   // bus 0 (MPU6050)
  return presentOn(Wire, addr);
}

String scanBus(TwoWire &bus) {
  String found = "";
  for (uint8_t addr = 1; addr < 127; addr++) {
    if (presentOn(bus, addr)) {
      char b[8];
      snprintf(b, sizeof(b), " 0x%02X", addr);
      found += b;
    }
  }
  if (found.length() == 0) found = " none";
  return found;
}

String scanI2C() {
  return " bus0(21/22):" + scanBus(Wire) + " | bus1(33/26):" + scanBus(Wire1);
}

void writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(mpuAddr);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

uint8_t readReg(uint8_t reg) {
  Wire.beginTransmission(mpuAddr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return 0;
  if (Wire.requestFrom((int)mpuAddr, 1) != 1) return 0;
  return Wire.read();
}

// Reset bus 0 after a bad read (motor noise can leave it stuck), then re-apply the
// lookalike chip's settings in case the noise also reset the chip.
void recoverBus0() {
  Wire.end();
  delay(1);
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(I2C_HZ);
  if (mpuMode == 2) {
    writeReg(0x6B, 0x00);   // wake up
    writeReg(0x1C, 0x10);   // +-8 g
    writeReg(0x1A, 0x02);   // ~94 Hz filter
  }
}

// Find the vibration sensor at 0x68 or 0x69 (the AD0 pin chooses which).
// Genuine MPU6050 -> Adafruit library. Lookalike chip -> read its registers directly.
void tryMPU() {
  for (uint8_t addr = 0x68; addr <= 0x69; addr++) {
    if (!present(addr)) continue;
    mpuAddr = addr;
    mpuWho = readReg(0x75);
    if (mpu.begin(addr)) {
      mpuMode = 1;
      mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
      mpu.setFilterBandwidth(MPU6050_BAND_94_HZ);
    } else {
      mpuMode = 2;
      writeReg(0x6B, 0x00);   // wake up (the chip starts asleep)
      delay(50);
      writeReg(0x1C, 0x10);   // accelerometer range +-8 g
      writeReg(0x1A, 0x02);   // low-pass filter about 94 Hz
    }
    Wire.setClock(I2C_HZ);    // in case the library changed the bus speed
    badWindows = 0;
    mpuOK = true;
    Serial.printf("# MPU6050  (vibration)       : FOUND at 0x%02X, chip ID 0x%02X%s\n", addr, mpuWho,
                  mpuMode == 2 ? " (lookalike chip, reading it directly)" : "");
    return;
  }
}

void tryINA() {
  if (!presentOn(Wire1, 0x40)) return;
  inaOK = ina219.begin(&Wire1);   // tell the library to use bus 1
  if (inaOK) Serial.println("# INA219   (voltage, current): FOUND at 0x40 on bus 1 (33/26)");
}

void tryDS() {
  pinMode(ONE_WIRE_PIN, INPUT_PULLUP);
  ds18b20.begin();
  dsCount = ds18b20.getDeviceCount();
  if (dsCount > 0) {
    ds18b20.setWaitForConversion(false);
    ds18b20.requestTemperatures();
    Serial.println("# DS18B20  (temperature)     : FOUND");
  }
}

// One accelerometer sample in m/s^2, plus chip temperature, whichever mode is active
bool readAccel(float &x, float &y, float &z, float &tC) {
  if (mpuMode == 1) {
    sensors_event_t a, g, t;
    mpu.getEvent(&a, &g, &t);
    x = a.acceleration.x; y = a.acceleration.y; z = a.acceleration.z;
    tC = t.temperature;
    return true;
  }
  Wire.beginTransmission(mpuAddr);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)mpuAddr, 14) != 14) return false;
  int16_t v[7];
  for (int i = 0; i < 7; i++) {
    int16_t hi = Wire.read();
    int16_t lo = Wire.read();
    v[i] = (int16_t)((hi << 8) | (lo & 0xFF));
  }
  const float G = 9.80665f / 4096.0f;   // +-8 g range: 4096 counts per g
  x = v[0] * G; y = v[1] * G; z = v[2] * G;
  // MPU6050 temperature formula; MPU6500-family chips use a different one
  tC = (mpuWho == 0x68) ? v[3] / 340.0f + 36.53f : v[3] / 333.87f + 21.0f;
  return true;
}

const char* wifiReason(wl_status_t s) {
  switch (s) {
    case WL_CONNECTED:      return "connected";
    case WL_NO_SSID_AVAIL:  return "network name not found (check spelling, and that it is 2.4 GHz)";
    case WL_CONNECT_FAILED: return "connection failed (check the password)";
    case WL_DISCONNECTED:   return "not connected yet";
    default:                return "still trying";
  }
}

void startWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_NAME, WIFI_PASSWORD);
  lastWifiTry = millis();
}

float readPinVolts(int pin, int n) {
  long sum = 0;
  for (int i = 0; i < n; i++) sum += analogReadMilliVolts(pin);
  return (sum / (float)n) / 1000.0;
}

// Vibration: same method as the simulation. Magnitude of acceleration over a
// 0.5 s window, window average removed (cancels gravity), then RMS and peak.
void readVibration(float &rms, float &peak) {
  float x = 0, y = 0, z = 0, tC = NAN;
  int good = 0;
  unsigned long t0 = micros();
  for (int i = 0; i < VIB_SAMPLES; i++) {
    // wait for this sample's time slot (keeps the rate at 200 Hz even after retries)
    long waitUs = (long)(t0 + (unsigned long)i * VIB_DT_MS * 1000UL - micros());
    if (waitUs > 0) {
      if (waitUs >= 1000) delay(waitUs / 1000);
      delayMicroseconds(waitUs % 1000);
    }
    bool ok = false;
    for (int attempt = 0; attempt < 3 && !ok; attempt++) {
      ok = readAccel(x, y, z, tC);
      if (!ok) { i2cGlitches++; recoverBus0(); }
    }
    if (!ok) continue;   // skip this one sample, keep the window
    vibBuf[good++] = sqrt(x * x + y * y + z * z);
  }

  if (good < MIN_GOOD_SAMPLES) {
    rms = NAN; peak = NAN; mpuTempC = NAN;
    badWindows++;
    if (badWindows >= LOST_AFTER_BAD_WINDOWS) {
      mpuOK = false;
      mpuMode = 0;
      badWindows = 0;
      Serial.println("# MPU6050  (vibration)       : LOST CONTACT -> press it back, looking again every 3 s");
    }
    return;
  }
  badWindows = 0;
  mpuTempC = tC;   // chip temperature (backup temperature source)

  float mean = 0;
  for (int i = 0; i < good; i++) mean += vibBuf[i];
  mean /= good;
  float sumSq = 0;
  peak = 0;
  for (int i = 0; i < good; i++) {
    float d = vibBuf[i] - mean;
    sumSq += d * d;
    if (fabs(d) > peak) peak = fabs(d);
  }
  rms = sqrt(sumSq / good);
}

void addNum(String &s, const char* key, float v, int decimals) {
  s += "\"";
  s += key;
  s += "\":";
  if (isnan(v)) s += "null";
  else s += String(v, decimals);
  s += ",";
}

// ---------------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  delay(1500);  // time to open Serial Monitor
  Serial.println();
  Serial.println("# ========== Project 39 rig: start-up check ==========");

  Wire.begin(SDA_PIN, SCL_PIN);           // bus 0: MPU6050
  Wire.setClock(I2C_HZ);
  Wire1.begin(INA_SDA_PIN, INA_SCL_PIN);  // bus 1: INA219
  lastScan = scanI2C();
  Serial.println("# I2C devices found at:" + lastScan + "   (0x68 or 0x69 = MPU6050 on bus0, 0x40 = INA219 on bus1)");

  tryMPU();
  if (!mpuOK) Serial.println("# MPU6050  (vibration)       : NOT FOUND -> check SCL->22, SDA->21, VCC, GND");
  tryINA();
  if (!inaOK) Serial.println("# INA219   (voltage, current): NOT FOUND -> check SCL->26, SDA->33, VCC, GND");

  // No 4.7k resistor: tryDS() switches on the ESP32's internal pull-up on the data pin
  tryDS();
  if (dsCount == 0) Serial.println("# DS18B20  (temperature)     : NOT FOUND -> temp_c will be null (check wiring and the 4.7k resistor)");

  // Heater must be OFF now: this measures the ACS712's zero-current output
  acsZeroV = readPinVolts(ACS_PIN, 200) / DIVIDER_RATIO;
  Serial.printf("# ACS712   (heater current)  : zero = %.3f V %s\n", acsZeroV,
                (acsZeroV > 2.2 && acsZeroV < 2.8) ? "(ok, about 2.5)" : "(EXPECTED ABOUT 2.5: check 5 V supply and divider)");
  Serial.printf("# Supply voltage divider     : %.2f V %s\n", readPinVolts(SUPPLY_PIN, 50) / SUPPLY_RATIO * SUPPLY_CAL,
                "(compare with a multimeter across the battery)");

  wifiFilledIn = String(WIFI_NAME).indexOf("PUT_YOUR") < 0;
  clientId = "p39-rig-" + String((uint32_t)ESP.getEfuseMac(), HEX);
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setBufferSize(512);
  mqtt.setSocketTimeout(5);

  if (!wifiFilledIn) {
    Serial.println("# Wi-Fi                      : name not filled in -> USB-only mode");
  } else {
    Serial.printf("# Wi-Fi                      : connecting to \"%s\"", WIFI_NAME);
    startWiFi();
    for (int i = 0; i < 30 && WiFi.status() != WL_CONNECTED; i++) {
      delay(500);
      Serial.print(".");
    }
    Serial.printf(" %s\n", wifiReason(WiFi.status()));
  }
  Serial.println("# ======================================================");
  Serial.println("# One line of readings per second follows.");
}

void loop() {
  // ----- keep Wi-Fi and the broker connection alive, without freezing readings
  if (wifiFilledIn) {
    if (WiFi.status() != WL_CONNECTED && millis() - lastWifiTry > 20000) {
      Serial.printf("# Wi-Fi: %s, retrying\n", wifiReason(WiFi.status()));
      WiFi.disconnect();
      startWiFi();
    }
    if (WiFi.status() == WL_CONNECTED && !mqtt.connected() && millis() - lastMqttTry > 5000) {
      lastMqttTry = millis();
      Serial.print("# MQTT broker: connecting... ");
      if (mqtt.connect(clientId.c_str())) Serial.println("connected");
      else Serial.printf("failed (code %d), will retry\n", mqtt.state());
    }
    mqtt.loop();
  }

  // ----- every 3 s, look again for any sensor that is still missing
  if ((!mpuOK || !inaOK || dsCount == 0) && millis() - lastRetry > 3000) {
    lastRetry = millis();
    String scan = scanI2C();
    if (scan != lastScan) {
      Serial.println("# I2C now sees:" + scan);
      lastScan = scan;
    }
    if (!mpuOK) tryMPU();
    if (!inaOK) tryINA();
    if (dsCount == 0) tryDS();
  }

  if (millis() - lastPublish < PUBLISH_MS) return;
  lastPublish = millis();

  // ----- read every sensor that was found
  float vibRms = NAN, vibPeak = NAN;
  if (mpuOK) readVibration(vibRms, vibPeak);

  float tempC = NAN;
  const char* tempSrc = "none";
  if (dsCount > 0) {
    float t = ds18b20.getTempCByIndex(0);   // result of the previous request
    ds18b20.requestTemperatures();           // start the next one
    // -127 = no answer, 85 = power-on value: both are errors, not temperatures
    if (t > -55 && t < 125 && t != 85.0) {
      tempC = t;
      tempSrc = "DS18B20";
    }
  }
  if (!mpuOK) mpuTempC = NAN;
  if (!isnan(tempC) && tempC >= TEMP_WARN_C) {
    Serial.printf("# WARNING: temperature %.1f C is above %.0f C. Turn the heater knob down.\n", tempC, TEMP_WARN_C);
  }

  float voltageV = NAN, currentA = NAN;
  if (inaOK) {
    voltageV = ina219.getBusVoltage_V();
    currentA = ina219.getCurrent_mA() / 1000.0;
  }

  float heaterA = (readPinVolts(ACS_PIN, 50) / DIVIDER_RATIO - acsZeroV) / ACS_SENS_V_PER_A;
  float supplyV = readPinVolts(SUPPLY_PIN, 20) / SUPPLY_RATIO * SUPPLY_CAL;

  // ----- build one line of JSON (same field names as receiver.py, plus extras)
  String s = "{";
  s += "\"ms\":" + String(millis()) + ",";
  addNum(s, "temp_c", tempC, 2);
  addNum(s, "current_a", currentA, 4);
  addNum(s, "voltage_v", voltageV, 3);
  addNum(s, "supply_v", supplyV, 3);
  addNum(s, "vib_rms", vibRms, 4);
  addNum(s, "vib_peak", vibPeak, 4);
  addNum(s, "heater_a", heaterA, 3);
  addNum(s, "chip_temp_c", mpuTempC, 2);
  s += "\"temp_src\":\"" + String(tempSrc) + "\",";
  s += "\"mpu\":" + String(mpuOK ? 1 : 0) + ",";
  s += "\"ina\":" + String(inaOK ? 1 : 0) + ",";
  s += "\"ds\":" + String(dsCount > 0 ? 1 : 0) + ",";
  s += "\"wifi\":" + String(mqtt.connected() ? 1 : 0);
  s += "}";

  if (mqtt.connected()) mqtt.publish(MQTT_TOPIC, s.c_str());
  Serial.println(s);

  // ----- every 10 s, say how many noisy reads were caught and recovered
  if (millis() - lastGlitchReport > 10000) {
    lastGlitchReport = millis();
    if (i2cGlitches > 0) {
      Serial.printf("# MPU6050: %lu noisy reads recovered in the last 10 s\n", i2cGlitches);
      i2cGlitches = 0;
    }
  }

  ledState = !ledState;
  digitalWrite(LED_PIN, ledState ? HIGH : LOW);
}