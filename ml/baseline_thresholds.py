#!/usr/bin/env python3
"""
Project 39: score the live dashboard's threshold rules on recorded/simulated sessions
====================================================================================
Applies exactly the rules p39_dashboard.html used in the live demo, with its default
"normal" baseline (measured on the rig, 25 Nov), so the ML models can be compared
against the method that was actually demonstrated:

  overload     current > normal current x 1.25
  voltage sag  (supply_v - voltage_v) > normal gap + 0.25 V
  imbalance    median of the last 3 vibration RMS > normal vibration x 1.5
  overheating  temperature >= 35 C
  (motor faults only checked while current > 0.05 A; raised after 2 readings in a row,
   cleared after 3)

Scored on the same "established" rows as train.py (settling time after a marked onset
excluded), one prediction per reading.

Run:  python3 baseline_thresholds.py --data data_sim
"""
import argparse
import json

import numpy as np

import p39_common as C

DEFAULTS = dict(ov_factor=1.25, sag_delta=0.25, imb_factor=1.5, temp_c=35.0,
                b_current=0.125, b_gap=0.10, b_vib=1.15, run=0.05)
SETTLE_S, SETTLE_BY_FAULT = 60, {"overheat": 300}
NAME = {"overload": "overload", "sag": "voltage_sag", "imbalance": "imbalance", "overheat": "overheat"}


def run_session(raw, S=DEFAULTS):
    n = len(raw["t"])
    on = {f: 0 for f in NAME}
    off = {f: 0 for f in NAME}
    active = {f: False for f in NAME}
    vib_win = []
    preds, events = [], 0
    for i in range(n):
        g = lambda k: None if np.isnan(raw[k][i]) else raw[k][i]
        cur, volt, sup, vib, temp = g("current_a"), g("voltage_v"), g("supply_v"), g("vib_rms"), g("temp_c")
        if temp is not None and (temp == 85.0 or temp <= -100):
            temp = None
        gap = sup - volt if (sup is not None and volt is not None and volt > 1) else None
        if vib is not None:
            vib_win = (vib_win + [vib])[-3:]
        vib_med = float(np.median(vib_win)) if vib_win else None
        running = cur is not None and cur > S["run"]
        raw_f = {
            "overload": running and cur > S["b_current"] * S["ov_factor"],
            "sag": running and gap is not None and gap > S["b_gap"] + S["sag_delta"],
            "imbalance": running and vib_med is not None and vib_med > S["b_vib"] * S["imb_factor"],
            "overheat": temp is not None and temp >= S["temp_c"],
        }
        started = False
        for f in NAME:
            if raw_f[f]:
                on[f] += 1; off[f] = 0
            else:
                off[f] += 1; on[f] = 0
            if not active[f] and on[f] >= 2:
                active[f], started = True, True
            if active[f] and off[f] >= 3:
                active[f] = False
        events += started
        # one label per reading: the active fault furthest past its limit
        score = {}
        if active["overload"] and cur is not None:
            score["overload"] = cur / (S["b_current"] * S["ov_factor"])
        if active["sag"] and gap is not None:
            score["sag"] = gap / (S["b_gap"] + S["sag_delta"])
        if active["imbalance"] and vib_med is not None:
            score["imbalance"] = vib_med / (S["b_vib"] * S["imb_factor"])
        if active["overheat"] and temp is not None:
            score["overheat"] = temp / S["temp_c"]
        preds.append(NAME[max(score, key=score.get)] if score else "normal")
    return np.array(preds, dtype=object), events


def evaluate(folder):
    sessions = C.load_folder(folder)
    y_all, p_all, normal_events = [], [], []
    for s in sessions:
        raw, labels = s["raw"], s["labels"]
        pred, events = run_session(raw)
        keep = np.ones(len(labels), bool)
        if s["onset"] is not None:
            t_on = raw["t"][s["onset"]]
            settle = SETTLE_BY_FAULT.get(labels[-1], SETTLE_S)
            keep = ~((raw["t"] >= t_on) & (raw["t"] < t_on + settle))
        y_all.append(labels[keep]); p_all.append(pred[keep])
        if labels[-1] == "normal":
            normal_events.append(int(events))
    y, p = np.concatenate(y_all), np.concatenate(p_all)
    acc = float(np.mean(y == p))
    recall = {f: float(np.mean(p[y == f] == f)) for f in C.FAULTS if np.any(y == f)}
    return dict(accuracy=acc, per_fault_recall=recall,
                normal_recall=float(np.mean(p[y == "normal"] == "normal")),
                normal_session_alarm_events=normal_events,
                mean_false_alarms=float(np.mean(normal_events)) if normal_events else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    print(json.dumps(evaluate(args.data), indent=2))


if __name__ == "__main__":
    main()
