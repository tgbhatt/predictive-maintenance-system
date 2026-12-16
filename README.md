# Project 39 · Predictive Maintenance System

A battery-powered bench rig that detects machine faults **live**. An ESP32 reads four sensors once per second and streams the readings to a laptop dashboard, which flags **overload, voltage sag, imbalance and overheating** within about 2 seconds.

Built for Pinnacle 5 (Semester 5, B.Tech CSE AI & ML, ATLAS SkillTech University, Mumbai) by **Tanushree Bhatt** and **Bhavya Patel**.

<p align="center">
  <img src="docs/images/team_expo.jpg" width="720" alt="Tanushree Bhatt and Bhavya Patel with the rig and poster at the Pinnacle 5 project expo, 26 November 2026">
  <br><em>Live demo at the Pinnacle 5 project expo, 26 November 2026</em>
</p>

📄 [Project poster (PDF)](docs/Project39_Poster_A2.pdf)

---

## How it works

```
 Battery A ─ fuse ─ switch ─ [5 Ω sag ‖ bypass] ─ INA219 ─ speed knob ─ 12 V motor (+ 22 Ω overload switch)
 Battery B ─ fuse ─ speed knob ─ ACS712 ─ nichrome heater coil (DS18B20 probe beside it)

 MPU6050 · INA219 · DS18B20 · ACS712 · voltage divider
                     │
                   ESP32 ── 1 JSON line / s ──► USB (Web Serial) ──► p39_dashboard.html
                     └─────────────────────────► Wi-Fi / MQTT (optional)
```

- **12 V motor** = the "machine". **Nichrome heater** = the "hot component", on a separate battery and circuit for safety.
- Each fault is created on demand with a switch, a clip-on weight or a knob.

| Fault | How it's created | What the rig measured | Detection rule |
|---|---|---|---|
| Overload | 22 Ω switched across the motor | current 0.125 → 0.175 A (**+40 %**) | current > normal × 1.25 |
| Voltage sag | 5 Ω switched into the supply line | battery − motor voltage gap 0.1 → 0.55 V (**5.5×**) | gap > normal + 0.25 V |
| Imbalance | clip-on weight on the motor shaft | vibration RMS clearly above 1.5 × normal | median of 3 readings > normal × 1.5 |
| Overheating | heater on, under a ceramic cover | 29 → 35 °C in about 5 min | temperature ≥ 35 °C |

A fault is raised after **2 readings in a row** and cleared after **3**, so a single noisy reading never trips an alarm. Limits are relative to a **"Calibrate normal"** baseline taken at the rig's normal operating point, because battery charge and motor speed shift what "normal" looks like.

## The rig

<table>
  <tr>
    <td width="50%"><img src="docs/images/rig_top.jpg" alt="Top-down view of the full rig on its plywood base"></td>
    <td width="50%"><img src="docs/images/rig_running.gif" alt="The rig running: ESP32 and sensor LEDs blinking while the motor speed knob is turned"></td>
  </tr>
  <tr>
    <td><em>The full rig: the heater circuit (battery B and the tile) at the top, the ESP32 and sensors in the middle, and the machine circuit (battery A, motor, fault switches and resistors) at the bottom.</em></td>
    <td><em>Running: the ESP32's LED blinks once per reading while the motor speed knob is turned.</em></td>
  </tr>
  <tr>
    <td><img src="docs/images/heater.jpg" alt="Nichrome heater coil on a ceramic tile with the DS18B20 temperature probe"></td>
    <td><img src="docs/images/esp32_breadboard.jpg" alt="ESP32 and breadboard with the INA219 and MPU6050 sensors"></td>
  </tr>
  <tr>
    <td><em>The heater: a nichrome coil on a ceramic tile, with the DS18B20 probe inside the arch (a bowl goes on top during tests).</em></td>
    <td><em>ESP32, breadboard, INA219 current/voltage sensor and MPU6050 vibration sensor.</em></td>
  </tr>
</table>

Full wiring and pin map: [docs/HARDWARE.md](docs/HARDWARE.md)

## Repository layout

| Path | What it is |
|---|---|
| `firmware/p39_node/p39_node.ino` | ESP32 firmware (Arduino). Reads all sensors and prints one JSON line per second over USB, plus MQTT if Wi-Fi is set |
| `dashboard/p39_dashboard.html` | Single-file live dashboard. Reads the ESP32 over USB using the Web Serial API. Includes a simulated test mode |
| `ml/` | Python ML pipeline: rig simulator, training, evaluation, threshold baseline, live monitor (see below) |
| `docs/RESULTS.md` | ML results on data simulated from the measured rig behaviour, with figures |
| `docs/HARDWARE.md` | Parts list, ESP32 pin map, wiring of both battery circuits |
| `docs/images/` | Photos of the rig and the expo, and a short clip of the rig running |
| `docs/Project39_Poster_A2.pdf` | Project poster (A2) |

## Running it

**Firmware**
1. Arduino IDE 2.x with the ESP32 board package. Board: **ESP32 Dev Module**, 115200 baud.
2. Libraries: `PubSubClient`, `Adafruit MPU6050`, `Adafruit Unified Sensor`, `Adafruit INA219`, `OneWire`, `DallasTemperature`.
3. Optional: put your 2.4 GHz Wi-Fi name and password in the two lines at the top. If you leave the placeholders, the node runs in USB-only mode.
4. Upload. The start-up check in the Serial Monitor reports which sensors were found.

**Dashboard**
1. Quit the Arduino IDE (only one program can hold the serial port).
2. Open `dashboard/p39_dashboard.html` in **Google Chrome or Microsoft Edge** (Web Serial is needed).
3. Click **Connect USB** and pick the ESP32's port. With the heater off, click **Zero heater**. Run the motor at its normal setting and click **Calibrate normal**.
4. No hardware? Open *Settings → Test mode* to watch the dashboard cycle through simulated faults.

## ML pipeline (`ml/`)

> ⚠️ **Status:** the rig was dismantled before a labelled dataset could be recorded, so the ML is evaluated on **sessions simulated from the rig's measured behaviour** (`simulate_rig.py`), with realistic sensor glitches. These are not recordings from the physical rig. The live demo itself used the dashboard's threshold rules. Full write-up: **[docs/RESULTS.md](docs/RESULTS.md)**.

**Results** (5 independently simulated datasets, session-wise cross-validation, mean and range):

| | ML models | Dashboard thresholds |
|---|---|---|
| Accuracy | **97.2 %** (95.0–99.7) | 96.6 % (94.6–98.6) |
| Overheating recall | **95.5 %** | 85.9 % |
| False alarms per healthy session | **0.12** | 0.57 |
| Time-to-limit forecast (RUL) error | 4.3 min, starting ~10 min ahead | – |

Simple calibrated thresholds are nearly as accurate on these induced faults. The ML's gains are about 5× fewer false alarms and better overheating detection, at the cost of a ~10 s alert delay instead of ~2 s.

| Script | What it does |
|---|---|
| `p39_common.py` | Shared code: USB/MQTT input, cleaning (incl. spike filter), 10 features over 10 s windows, the models, health score and RUL estimator |
| `simulate_rig.py` | Generates sessions from the measured rig values (battery drift, knob variation, resonance, EMI dropouts, sensor glitches) |
| `train.py` | Session-wise cross-validation, acceptance checks, saves the model, writes a confusion matrix, feature importance and a report |
| `baseline_thresholds.py` | Scores the live dashboard's threshold rules on the same sessions, for comparison |
| `evaluate_rul.py` | Compares remaining-life forecasts with the true time to failure (`--signal temp` = time to the 35 °C limit) |
| `run_sim_study.py` | Repeats everything on several simulated datasets and reports mean and range |
| `record.py` | Records one labelled session from the real rig (`--label overload --usb`, `--onset` to mark a fault start) |
| `monitor.py` | Live (or `--replay`) monitor: health score, detected faults with maintenance advice, remaining life |

**Models**
- **Fault detectors:** one Random Forest per fault, each given only the features that physically carry evidence of that fault, so several faults can be flagged at once.
- **Anomaly detector:** Mahalanobis distance from healthy behaviour (Ledoit-Wolf covariance), trained on healthy data only.
- **Remaining life:** a linear trend on the thermal margin to the 35 °C limit, extrapolated to zero.
- **Honest evaluation:** cross-validation is split **by session, not by row**, because readings one second apart are almost identical and row splits overstate accuracy.

**Reproduce**
```bash
cd ml
pip install -r requirements.txt
python3 simulate_rig.py && python3 train.py --data data_sim
python3 baseline_thresholds.py --data data_sim
python3 evaluate_rul.py data_sim_rul/overheat_degradation_SIM.csv --signal temp
python3 run_sim_study.py            # 5-seed study, about 2 minutes
```

**With a rebuilt rig:** run `record.py` for each label (at least 2 sessions per label, plus `--onset` sessions), then `train.py`, then `monitor.py --usb`.

## Engineering notes

- **Motor noise vs I2C.** The brushed motor's electrical noise corrupted MPU6050 reads, so the sensor kept dropping out. The firmware runs that bus at 100 kHz, retries each sample up to 3 times with a bus reset, keeps a 0.5 s window if at least 70 of its 100 samples are good, and only declares the sensor lost after 3 bad windows. Result: zero dropouts in testing.
- **Lookalike MPU6050** (chip ID 0x70) is rejected by the Adafruit library, so it's read directly from its registers.
- **Two I2C buses.** MPU6050 on pins 21/22, INA219 on 33/26.
- **ACS712 is a 5 V part.** Its output goes through a 10k/20k divider before reaching the 3.3 V ADC. Analog inputs only use ADC1 pins (34, 35) because ADC2 stops working when Wi-Fi is on.
- **Sag is measured as a gap** (battery voltage before the sag resistor minus motor voltage), not as absolute voltage, because the battery itself drifts from about 12.3 V to 11 V over a session.
- **No stale data.** A missing sensor sends `null` and is searched for again every 3 s.

## Limitations

- One rig, with induced faults rather than natural wear.
- The live demo used calibrated thresholds. The ML models were only evaluated on simulated data.
- Limits depend on motor speed (there's no RPM sensor).
- The heater tops out near 38 °C.
- Sampling vibration at 200 Hz can't see high-frequency bearing faults.

## Future work

- Rebuild the rig, record a labelled dataset, and validate the ML models on real recordings.
- Multi-node **CAN bus** with a Raspberry Pi gateway (the original design).
- TinyML on the ESP32, FFT features, an RPM sensor, and hardware noise suppression on the motor.

## Authors

- **Tanushree Bhatt:** physical build, wiring and bring-up, debugging, fault tests, firmware noise fix, live dashboard
- **Bhavya Patel:** original design, Wokwi simulation, firmware and PC code base, poster design
