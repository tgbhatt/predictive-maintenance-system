# ML results (simulated from measured rig behaviour)

> **Read this first.** The physical rig was dismantled before a labelled dataset could be recorded. Every result on this page comes from **simulated sessions**. The simulator (`ml/simulate_rig.py`) is built from the values measured on the real rig on 23–25 Nov 2026, plus realistic glitches. These results show how the ML pipeline performs on rig-like data. They are **not** measurements of the real rig. Describe them as "simulated from measured rig behaviour".

## 1. How the data was made

### 1.1 Values taken from the real rig

| Quantity | Measured on the rig | Used in the simulator |
|---|---|---|
| Battery A voltage | 11.78–12.26 V at the plug; drifts from ~12.3 V to ~11 V over a session | session start 11.75–12.30 V, drift 0.6–1.2 V/h |
| Motor current at the 2 o'clock mark | 0.12–0.13 A | 0.115–0.135 A per session (the knob never lands exactly on the mark) |
| Wiring + fuse-holder resistance | ~0.75–0.8 Ω (normal voltage gap ~0.1 V) | 0.70–0.85 Ω |
| Overload (22 Ω across the motor) | current +40 % (0.125 → 0.175 A), vibration slightly down | current ×1.36–1.44, vibration ×0.93 |
| Voltage sag (5 Ω in series) | gap 0.1 → 0.55–0.6 V, current 0.12 → 0.10 A | 5 Ω, current ×0.83 (gives a 0.57–0.59 V gap) |
| Vibration RMS at 2 o'clock | 1.05–1.25, steady | 1.05–1.25 per session |
| Resonance near 3 o'clock | 0.9–3.8, jumpy | 20 % of sessions have jumpy vibration |
| Room / probe start temperature | ~29 °C | 27–31 °C |
| Heater with the bowl cover | 29 → 35 °C in ~5 min, plateau ~38.5 °C | first-order heating, rise 7.5–9.5 °C, time constant 270–420 s |
| Heater current reading | 1.55–1.6 A (about 20 % high), negative sign, falls to ~1.35 A as battery B drains | same |
| DS18B20 resolution | 0.0625 °C steps | same |

### 1.2 Assumed (not measured)
- **Imbalance severity:** vibration 1.45–2.4 × normal. Only "above 1.5 × normal" was confirmed on the rig. The range deliberately includes mild clips near the limit.
- **Crest factor (peak / RMS) of healthy running:** 2.4–2.9.
- **"Warm but healthy" sessions:** in 30 % of healthy sessions the heater runs at a partial knob setting, so temperature rises 2.5–4.5 °C but stays below the 35 °C limit.

### 1.3 Glitches injected (seen on the bench)

| Glitch | Rate |
|---|---|
| Vibration window lost to motor EMI (null for 1 s) | 0.6 % of readings |
| MPU6050 LOST CONTACT (3–6 s of nulls) | ~1.5 per hour |
| Bump to the table (one big vibration spike) | 0.3 % |
| Garbled INA219 current reading | 0.2 % |
| DS18B20 error value (85.0 or −127) | 0.2 %, plus 10 % chance on the first reading |
| Readings lost on the USB link (1–3 s gaps) | 0.4 % |

### 1.4 Dataset
- **44 sessions** for training and testing: 12 healthy; for each of the 4 faults, 5 sessions with the fault throughout and 3 where it starts at 90 s.
  - Imbalance onsets include the motor stopping for about 7 s while the clip goes on.
  - Overheating onsets last 10 min, because the heater is slow.
- **1 separate 20-minute degradation run** (heater knob turned up gradually) for remaining-life testing.
- 1 reading per second → 11,625 scored 10-second feature windows in the main run.

## 2. Method

The pipeline is the one in `ml/`. Per-fault Random Forests use 10 window features. A Mahalanobis anomaly detector is trained on healthy data only.

Testing uses **session-wise cross-validation**: each session is predicted by models that never saw it.

Rows in the settling period right after a fault starts are left out of accuracy, because the fault can't be visible yet. They're used to measure alert delay instead. The settling period is 60 s, or **300 s for overheating**: the real heater needed about 5 min to reach 35 °C.

**Changes made while building this (and why):**
1. **Overheating settling window 60 s → 300 s.** With 60 s, rows at 30–34 °C were labelled "overheat", which taught the model that a warm healthy machine is overheating. 300 s is the measured heat-up time.
2. **The degradation run is kept out of training.** Most of it is "heating up, not over the limit yet", so it's the wrong example for the classifier. It's used only for the remaining-life test.
3. **Spike filter in cleaning** (`despike` in `p39_common.py`): a single-reading spike is replaced by the median of the last 5 readings. A real fault passes through after one reading.
4. **Remaining life is forecast from the thermal margin** (degrees left before 35 °C) instead of the generic anomaly "condition index". See finding 3 below.

## 3. Results

### 3.1 Five independent simulated datasets (the numbers to report)

One train/test run with ~45 sessions depends on luck: which sessions land in which fold, and how mild the imbalance clips were. So the entire study was repeated on 5 datasets generated with different random seeds (`ml/run_sim_study.py`). Figures are mean (min – max).

| Metric | ML models | Dashboard thresholds (the live-demo method) |
|---|---|---|
| Accuracy | **97.2 %** (95.0 – 99.7) | 96.6 % (94.6 – 98.6) |
| Recall: imbalance | 98.9 % (94.8 – 100) | 97.0 % (90.8 – 99.7) |
| Recall: overheating | **95.5 %** (86.0 – 100) | 85.9 % (73.3 – 95.8) |
| Recall: voltage sag | 98.8 % (94.8 – 100) | 99.7 % (99.7 – 99.7) |
| Recall: overload | 100 % (100 – 100) | 98.8 % (97.3 – 99.7) |
| False alarms per healthy 5-min session | **0.12** (0.00 – 0.25) | 0.57 (0.08 – 1.17) |
| Median fault onset → alert | 9.9 s (9.0 – 10.5) | ~2 s by design (2 readings in a row) |

**Remaining useful life** (forecast of the time until the temperature reaches 35 °C, one degradation run per dataset):
- **Mean absolute error 4.3 min** (3.8 – 4.6).
- 65 % (61 – 70 %) of estimates are within 30 % (+30 s) of the truth.
- The first estimate comes 9.7 min (8.6 – 10.8) before the limit is reached.

### 3.2 Main run (seed 2611): figures

Accuracy 97.0 %, macro-F1 0.976. Recall: imbalance 100 %, overheating 97.1 %, voltage sag 99.0 %, overload 100 %. One false-alarm event across 12 healthy sessions. Every marked fault onset was caught.

![Confusion matrix](figures/confusion_matrix.png)

![Feature importance](figures/feature_importance.png)

![Remaining useful life](figures/rul_temp_overheat_degradation_SIM.png)

## 4. Findings

1. **Simple calibrated thresholds are almost as accurate as ML on these faults.** Each induced fault moves one clear signal (current, voltage gap, vibration, temperature), so overall accuracy is close: 97.2 % vs 96.6 %. Where the ML clearly helps:
   - **About 5× fewer false alarms** (0.12 vs 0.57 per healthy session). The ML looks at 10-second windows and several signals together, so one jumpy resonance reading doesn't trip it.
   - **Better overheating recall** (95.5 % vs 85.9 %). It uses the temperature trend, not just the fixed 35 °C line.

   The cost is speed: about 10 s to alert instead of about 2 s, because of the 10-second window. A sensible real system would use both: thresholds for instant alarms, ML to confirm and to reduce false alarms.
2. **The hard cases are the realistic ones.**
   - **Warm but healthy machine vs overheating:** most of the remaining errors are healthy sessions with the heater on part-way at 33–34 °C, flagged as overheating.
   - **Mild imbalance vs a healthy motor at resonance:** a resonating healthy motor can shake as much as a lightly imbalanced one. In one early run (a different fold split), two mild-imbalance sessions (about 1.8× normal) were missed entirely. Across the 5-dataset study, imbalance recall drops as low as 94.8 %.
3. **The generic anomaly "condition index" could not forecast remaining life on realistic data.** Healthy sessions differ a lot from each other (battery charge, knob position, a warm heater, resonance), so the anomaly detector's alarm limit ends up high (distance about 22). A slow temperature rise stayed under it the whole time. Forecasting from the physical quantity that actually degrades, the thermal margin to 35 °C, worked.
4. **The remaining-life forecast starts pessimistic and converges.** Early on, the heating trend is still curving up, so the linear forecast gives long estimates (capped at 30 min). Once the trend is established, the estimates track the truth closely for the last ~6 minutes, which is the window that matters for a maintenance alert.
5. **Results vary between datasets** (accuracy 95.0–99.7 %). With this few sessions, a single run can't be trusted on its own, which is why Section 3.1 reports the range.

## 5. Limitations
- **Simulated data:** the simulator encodes how the rig was *measured* to behave, so the models can't discover effects the simulator doesn't contain. Real recordings would include drift, wear and interactions that weren't measured.
- **Assumed values:** imbalance severity, crest factor and partial-heater sessions were assumed, not measured.
- **One fault at a time:** combined faults weren't simulated.
- **Remaining-life test:** tested on one degradation pattern (a gradual heater increase).
- **Live monitor:** `monitor.py` still shows remaining life from the anomaly condition index, which finding 3 shows doesn't work on realistic data. Switching its live panel to the thermal-margin forecast is a small follow-up.

## 6. Reproduce
```bash
cd ml
pip install -r requirements.txt
python3 simulate_rig.py                                   # data_sim/ and data_sim_rul/ (seed 2611)
python3 train.py --data data_sim                          # main run: results/
python3 baseline_thresholds.py --data data_sim            # dashboard rules on the same data
python3 evaluate_rul.py data_sim_rul/overheat_degradation_SIM.csv --signal temp
python3 run_sim_study.py                                  # 5-seed study: results/sim_study.md
```

## 7. Suggested wording for the report
> "Because the rig was dismantled before a labelled dataset could be recorded, the ML pipeline was evaluated on sessions simulated from the rig's measured behaviour (currents, voltages, vibration levels, heating curve and observed sensor glitches). Across five independently simulated datasets, the per-fault Random Forest detectors achieved 97.2 % accuracy (range 95.0–99.7 %) under session-wise cross-validation, compared with 96.6 % for the calibrated threshold rules used in the live demo, while producing about five times fewer false alarms (0.12 vs 0.57 per healthy session). Time to the overheating limit was forecast with a mean absolute error of 4.3 min, starting about 10 min ahead. Validation on recordings from the physical rig remains future work."
