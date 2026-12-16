#!/usr/bin/env python3
"""
Project 39: rig simulator calibrated to REAL measurements (SIMULATED data)
==========================================================================
The physical rig was dismantled before a labelled dataset could be recorded. This
script generates session files in exactly the format record.py writes, but every
number that drives it comes from measurements taken on the real rig on 23-25 Nov 2026
(see the PARAMETERS table below and docs/RESULTS.md). Things that were NOT measured
are marked ASSUMED.

On top of the physics it injects the imperfections the real rig showed:
  - battery A drifting from ~12.3 V down to ~11 V, and different charge per session
  - the knob never landing exactly on the 2 o'clock mark (different "normal" each session)
  - motor resonance near 3 o'clock: jumpy vibration in some healthy sessions
  - motor EMI: single-second vibration dropouts and occasional LOST CONTACT bursts
  - DS18B20 glitches (85.0 power-on value, -127 no answer) and 0.0625 C steps
  - INA219 current spikes, bumps to the table, and missing seconds on the USB link
  - imbalance of varying severity (different clip weights)
  - heater current reading ~20 % high and negative, falling as battery B runs down

Output is SIMULATED. Report it as "simulated from measured rig behaviour", never as
data recorded on the rig.

Run:  python3 simulate_rig.py            -> data_sim/ and data_sim_rul/
      python3 train.py --data data_sim
      python3 evaluate_rul.py data_sim_rul/overheat_degradation_SIM.csv
"""
import argparse
import csv
import os
import time

import numpy as np

import p39_common as C

# ---------------------------------------------------------------------------
# PARAMETERS. "MEASURED" values are from the real rig (handoff Section 5).
# ---------------------------------------------------------------------------
P = dict(
    # battery A at the plug: 11.78-12.26 V, drifts ~12.3 -> ~11 V over a session    MEASURED
    supply_start=(11.75, 12.30), supply_drift_v_per_h=(0.6, 1.2),
    # motor current at the 2 o'clock mark: 0.12-0.13 A                               MEASURED
    i_normal=(0.115, 0.135), i_noise=0.004,
    # wiring + fuse holder resistance ~0.75-0.8 ohm (gives the ~0.1 V normal gap)   MEASURED
    r_wire=(0.70, 0.85),
    # sag resistor 5 ohm; current falls 0.12 -> 0.10 A with it in                   MEASURED
    r_sag=5.0, sag_current_factor=0.83,
    # overload: 22 ohm across the motor, current +~40 % (0.125 -> 0.175 A)          MEASURED
    overload_factor=(1.36, 1.44),
    # vibration RMS at 2 o'clock 1.05-1.25, steady                                  MEASURED
    vib_normal=(1.05, 1.25), vib_noise=0.05,
    # 3 o'clock resonance: 0.9-3.8, jumpy                                           MEASURED
    resonance_prob=0.2,
    # crest factor (peak/RMS) of healthy running                                    ASSUMED
    crest=(2.4, 2.9),
    # imbalance: dashboard alarms above 1.5 x normal; clip weights vary             ASSUMED range
    imbalance_factor=(1.45, 2.4),
    # overload lowers vibration slightly ("vib slightly down")                      MEASURED (qualitative)
    overload_vib_factor=0.93,
    # ambient / probe start ~29 C (Mumbai room)                                     MEASURED
    ambient=(27.0, 31.0),
    # heater with bowl: 29 -> 35 C in ~5 min (fresh), plateau ~38.5 C               MEASURED
    heat_rise=(7.5, 9.5), heat_tau_s=(270, 420),
    # partial-knob heater in some healthy sessions (stays under the 35 C limit)     ASSUMED
    warm_normal_prob=0.3, warm_rise=(2.5, 4.5),
    # heater current ~1.3 A real, reads 1.55-1.6 A (20 % high), negative, falls to 1.35 MEASURED
    heater_read=(1.50, 1.62), heater_decline_per_h=(0.2, 0.5),
    # DS18B20 resolution                                                            MEASURED (datasheet)
    ds_step=0.0625,
)

# Anomaly rates (per reading unless stated). Chosen to match how often things went
# wrong on the bench; the firmware fix cut MPU dropouts to near zero, so they are rare.
A = dict(
    vib_null=0.006,          # one bad vibration window -> null for 1 s
    lost_contact_per_h=1.5,  # MPU LOST CONTACT: 3-6 s of nulls
    bump=0.003,              # someone bumps the table: one big vibration spike
    ina_spike=0.002,         # one garbled INA219 current reading
    ds_glitch=0.002,         # DS18B20 returns 85.0 or -127
    usb_gap=0.004,           # 1-3 readings never arrive
)

U = lambda rng, ab: rng.uniform(*ab)


def session(rng, label, seconds=300, onset_at=None, degrade=False):
    """One recording. onset_at = second the fault starts (None = fault for the whole session)."""
    amb = U(rng, P["ambient"])
    sup0 = U(rng, P["supply_start"])
    drift = U(rng, P["supply_drift_v_per_h"]) / 3600
    i0 = U(rng, P["i_normal"])
    rw = U(rng, P["r_wire"])
    vib0 = U(rng, P["vib_normal"])
    crest0 = U(rng, P["crest"])
    resonant = rng.random() < P["resonance_prob"]
    imb = U(rng, P["imbalance_factor"])
    ovl = U(rng, P["overload_factor"])
    sup_offset = rng.normal(0, 0.03)                  # divider reads a little off the meter
    h_read0 = U(rng, P["heater_read"])
    h_decl = U(rng, P["heater_decline_per_h"]) / 3600

    # heater plan for this session
    heater_on_from = None
    rise = 0.0
    if label == "overheat":
        rise = U(rng, P["heat_rise"])
        heater_on_from = onset_at if onset_at is not None else -int(rng.uniform(600, 1500))  # pre-heated
    elif label == "normal" and rng.random() < P["warm_normal_prob"]:
        rise = min(U(rng, P["warm_rise"]), 34.5 - amb)   # partial knob stays under the 35 C limit
        heater_on_from = -int(rng.uniform(0, 900))
    tau = U(rng, P["heat_tau_s"])

    # imbalance is injected by stopping the motor, clipping on the weight, restarting
    stop_window = (onset_at - 7, onset_at) if (label == "imbalance" and onset_at) else None

    lost_left = 0
    t0 = time.time()
    rows = []
    t_rec = 0.0
    for s in range(seconds):
        active = onset_at is None or s >= onset_at
        f = label if active else "normal"
        stopped = stop_window is not None and stop_window[0] <= s < stop_window[1]

        # ---- battery A and motor
        supply = sup0 - drift * s + rng.normal(0, 0.006)
        batt_factor = supply / 12.1                    # weaker battery -> a bit less current
        i = i0 * batt_factor + rng.normal(0, P["i_noise"])
        r_series = rw
        vib, crest = vib0, crest0
        if resonant:
            vib *= rng.choice([1.0, rng.uniform(0.85, 1.9)], p=[0.75, 0.25])
        if f == "overload":
            i *= ovl
            vib *= P["overload_vib_factor"]
        if f == "voltage_sag":
            i *= P["sag_current_factor"]
            r_series += P["r_sag"]
            vib *= 0.95
        if f == "imbalance":
            vib *= imb * rng.uniform(0.92, 1.08)
            crest *= 0.92
            i *= 1.04
        if stopped:
            i, vib, crest = 0.015 + rng.normal(0, 0.002), 0.035, 3.0
        vib = max(0.02, vib + rng.normal(0, P["vib_noise"] * (2.5 if resonant else 1)))
        peak = vib * (crest + rng.normal(0, 0.15))
        volt = supply - r_series * i + rng.normal(0, 0.008)

        # ---- heater (battery B) and temperature
        heater_a = rng.normal(0, 0.03)
        heat = 0.0
        if heater_on_from is not None and s >= heater_on_from:
            th = s - heater_on_from
            if degrade:
                # slow degradation: knob turned up gradually over the session
                frac = min(1.0, th / ((seconds - heater_on_from) * 0.85))
                heat = rise * 1.25 * frac * (1 - np.exp(-th / tau))
            else:
                heat = rise * (1 - np.exp(-th / tau))
            heater_a = -(h_read0 - h_decl * max(th, 0)) + rng.normal(0, 0.02)
        temp = amb + 0.0004 * s + heat + rng.normal(0, 0.03)
        temp = round(temp / P["ds_step"]) * P["ds_step"]

        # ---- anomalies
        vib_out, peak_out, temp_out, cur_out = vib, peak, temp, i
        mpu_ok = 1
        if lost_left > 0:
            lost_left -= 1
            vib_out = peak_out = None
            mpu_ok = 0
        elif rng.random() < A["lost_contact_per_h"] / 3600:
            lost_left = int(rng.integers(3, 7))
            vib_out = peak_out = None
            mpu_ok = 0
        elif rng.random() < A["vib_null"]:
            vib_out = peak_out = None
        elif rng.random() < A["bump"]:
            vib_out = vib + rng.uniform(1.0, 3.0)
            peak_out = rng.uniform(5.0, 8.5)
        if rng.random() < A["ina_spike"]:
            cur_out = i * rng.uniform(1.6, 3.0)
        if rng.random() < A["ds_glitch"] or (s == 0 and rng.random() < 0.1):
            temp_out = 85.0 if rng.random() < 0.5 else -127.0
        if rng.random() < A["usb_gap"]:
            t_rec += int(rng.integers(1, 4))        # those seconds never arrive
            continue

        t_rec += 1
        rows.append(dict(
            t=round(t0 + t_rec, 3), label=f,
            onset=1 if (onset_at is not None and s == onset_at) else 0,
            temp_c=round(temp_out, 4), current_a=round(cur_out, 4), voltage_v=round(volt, 3),
            supply_v=round(supply + sup_offset, 3),
            vib_rms="" if vib_out is None else round(vib_out, 4),
            vib_peak="" if peak_out is None else round(peak_out, 4),
            heater_a=round(heater_a, 3), temp_src="DS18B20", mpu=mpu_ok, ina=1, ds=1))
    # the onset row may have been dropped by a USB gap: mark the first fault row instead
    if onset_at is not None and not any(r["onset"] for r in rows):
        for r in rows:
            if r["label"] != "normal":
                r["onset"] = 1
                break
    return rows


def write(folder, rows, name):
    with open(os.path.join(folder, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=C.SESSION_COLS)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sim")
    ap.add_argument("--seed", type=int, default=2611)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    for old in os.listdir(args.out):
        if old.endswith(".csv"):
            os.remove(os.path.join(args.out, old))
    n = 0
    for k in range(12):
        write(args.out, session(rng, "normal"), f"normal_SIM_{k:02d}.csv"); n += 1
    for fault in C.FAULTS:
        for k in range(5):
            write(args.out, session(rng, fault), f"{fault}_SIM_{k:02d}.csv"); n += 1
        for k in range(3):
            secs = 600 if fault == "overheat" else 240
            write(args.out, session(rng, fault, seconds=secs, onset_at=90),
                  f"{fault}_onset_SIM_{k:02d}.csv"); n += 1
    # The run-to-failure session is for testing remaining-useful-life (evaluate_rul.py), not
    # for training the classifier: most of it is "heating up, not yet over the limit".
    rul_dir = args.out + "_rul"
    os.makedirs(rul_dir, exist_ok=True)
    write(rul_dir, session(rng, "overheat", seconds=1200, onset_at=60, degrade=True),
          "overheat_degradation_SIM.csv")
    print(f"Wrote {n} SIMULATED sessions (calibrated to measured rig values) to {args.out}/")
    print(f"Wrote 1 SIMULATED degradation run to {rul_dir}/ (for evaluate_rul.py)")


if __name__ == "__main__":
    main()
