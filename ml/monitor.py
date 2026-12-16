#!/usr/bin/env python3
"""
Project 39: live predictive-maintenance monitor (the final dashboard)
=====================================================================
Loads the trained model (models/p39_model.joblib, made by train.py) and shows, live:
  - health score 0..100 and state (HEALTHY / WARNING / FAULT)
  - which fault(s) the detectors see, with a maintenance suggestion
  - remaining useful life: time until health reaches the FAULT line, from the trend
  - latched alarms (stay until acknowledged with the  a  key), and an event log
  - live graphs of health, vibration, temperature, current and voltage

Run
  python3 monitor.py                       live over Wi-Fi
  python3 monitor.py --usb                 live over the USB cable
  python3 monitor.py --replay data/x.csv   replay a recorded session (testing, video)
  python3 monitor.py --replay data/x.csv --speed 10    ten times faster
Keys in the window:  a = acknowledge alarm
Every displayed value is also logged to results/monitor_<time>.csv for the report.
"""
import argparse
import csv
import os
import sys
import textwrap
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np

import p39_common as C

BUFFER = max(C.SLOPE_WINDOW, C.WINDOW) + 5    # readings kept for feature computation
SHOW_S = 300                                   # seconds of history on the graphs


def replay(path, speed):
    s = C.load_session(path)
    if s is None:
        sys.exit(f"Empty file: {path}")
    raw, labels, onset = s

    def run():
        t0 = raw["t"][0]
        start = time.time()
        for i in range(len(labels)):
            wait = (raw["t"][i] - t0) / speed - (time.time() - start)
            if wait > 0:
                time.sleep(wait)
            d = {k: (None if np.isnan(raw[k][i]) else float(raw[k][i])) for k in C.RAW}
            d.update(_t=time.time(), _rec_t=float(raw["t"][i]), _src="replay", _true=labels[i], mpu=1, ina=1, ds=1,
                     temp_src="replay")
            C.inbox.put(d)
    threading.Thread(target=run, daemon=True).start()
    return f"REPLAY x{speed:g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/p39_model.joblib")
    ap.add_argument("--usb", action="store_true")
    ap.add_argument("--port")
    ap.add_argument("--replay", help="session CSV to replay instead of live data")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed factor")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        sys.exit(f"No model at {args.model}. Run train.py first.")
    import joblib
    bundle = joblib.load(args.model)
    if bundle.get("features") != C.FEATURES:
        sys.exit("This model was trained with different features. Re-run train.py.")
    known_faults = list(bundle["detectors"].models)
    for _, rf in bundle["detectors"].models.values():
        rf.n_jobs = 1

    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    if matplotlib.get_backend().lower() == "agg":
        print("Warning: no window can open here. Try:  MPLBACKEND=macosx python3 monitor.py")

    if args.replay:
        mode = replay(args.replay, args.speed)
    else:
        mode = C.start_usb(args.port) if args.usb else C.start_wifi()

    os.makedirs(args.results, exist_ok=True)
    log_path = os.path.join(args.results, f"monitor_{datetime.now():%Y%m%d-%H%M%S}.csv")
    lf = open(log_path, "w", newline="")
    lw = csv.writer(lf)
    lw.writerow(["time", "health", "state", "faults", "rul_s", "condition_index", "anomaly_distance", "true_label"])

    buf = {k: deque(maxlen=BUFFER) for k in C.RAW}
    hist = {k: deque() for k in ("t", "health", "vib", "temp", "cur", "volt", "sup")}
    events = deque(maxlen=6)
    rul = C.RULEstimator(threshold=C.WARNING)
    anomaly_deb = C.AlarmDebouncer()
    fault_deb = {f: C.AlarmDebouncer(on=2, off=5) for f in known_faults}
    st = {"d": None, "health": 100.0, "state": None, "faults": [], "dist": 0.0, "rul": (None, 0.0),
          "alarm": None, "t0": None}

    fig = plt.figure(figsize=(15, 9))
    fig.canvas.manager.set_window_title("Project 39 predictive maintenance monitor")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1, 1], hspace=0.55, wspace=0.18,
                          left=0.05, right=0.97, top=0.89, bottom=0.06)
    ax_card = fig.add_subplot(gs[0, 0]); ax_card.axis("off")
    ax_h = fig.add_subplot(gs[0, 1])
    ax_v = fig.add_subplot(gs[1, 0]); ax_t = fig.add_subplot(gs[1, 1])
    ax_i = fig.add_subplot(gs[2, 0]); ax_u = fig.add_subplot(gs[2, 1])
    top = fig.text(0.5, 0.965, "", ha="center", fontsize=14, weight="bold")
    sub = fig.text(0.5, 0.935, "", ha="center", fontsize=9.5, color="#444")
    fig.text(0.5, 0.912, f"Model trained {bundle.get('trained_at', '?')} on {bundle.get('sessions', '?')} sessions "
             f"(cross-validated accuracy {bundle.get('cv_accuracy', float('nan')):.1%}).  "
             "Health = average of P(no known fault) and closeness to healthy behaviour.  Press  a  to acknowledge an alarm.",
             ha="center", fontsize=8.5, color="#666")

    big = ax_card.text(0.0, 0.80, "", fontsize=48, weight="bold", transform=ax_card.transAxes)
    state_t = ax_card.text(0.30, 0.86, "", fontsize=22, weight="bold", transform=ax_card.transAxes)
    faults_t = ax_card.text(0.30, 0.70, "", fontsize=11, transform=ax_card.transAxes)
    ax_card.add_patch(plt.Rectangle((0, 0.55), 1, 0.07, transform=ax_card.transAxes, color="#e5e7eb", clip_on=False))
    bar = plt.Rectangle((0, 0.55), 0, 0.07, transform=ax_card.transAxes, color="#2e7d32", clip_on=False)
    ax_card.add_patch(bar)
    rul_t = ax_card.text(0.0, 0.45, "", fontsize=12, weight="bold", transform=ax_card.transAxes)
    advice_t = ax_card.text(0.0, 0.36, "", fontsize=10, va="top", transform=ax_card.transAxes)
    alarm_t = ax_card.text(0.0, 0.14, "", fontsize=10.5, weight="bold", va="top", transform=ax_card.transAxes)
    log_t = ax_card.text(0.62, 0.36, "", fontsize=8.5, va="top", family="monospace", color="#444",
                         transform=ax_card.transAxes)

    ax_h.set_title("Health over time", fontsize=11, weight="bold")
    ax_h.set_ylim(0, 105)
    ax_h.axhspan(C.HEALTHY, 105, color="#2e7d32", alpha=0.08)
    ax_h.axhspan(C.WARNING, C.HEALTHY, color="#d97706", alpha=0.08)
    ax_h.axhspan(0, C.WARNING, color="#c0392b", alpha=0.08)
    l_h, = ax_h.plot([], [], color="#111827", lw=2)
    l_v, = ax_v.plot([], [], color="#7c3aed", lw=1.4)
    l_t, = ax_t.plot([], [], color="#c0504d", lw=1.4)
    l_i, = ax_i.plot([], [], color="#2563eb", lw=1.4)
    l_u, = ax_u.plot([], [], color="#059669", lw=1.4, label="machine")
    l_s, = ax_u.plot([], [], color="#9ca3af", lw=1.0, ls="--", label="supply")
    ax_u.legend(loc="lower left", fontsize=8)
    for ax, unit in ((ax_v, "m/s²"), (ax_t, "°C"), (ax_i, "A"), (ax_u, "V"), (ax_h, "")):
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3)
        ax.set_xlabel("seconds", fontsize=8)

    def on_key(e):
        if e.key == "a" and st["alarm"]:
            events.appendleft(f"{datetime.now():%H:%M:%S} alarm acknowledged")
            st["alarm"] = None
    fig.canvas.mpl_connect("key_press_event", on_key)

    def process(d):
        clock = d.get("_rec_t", d["_t"])   # replay: the recording's own time, so RUL is in real minutes
        if st["t0"] is None:
            st["t0"] = clock
        t = clock - st["t0"]
        for k in C.RAW:
            buf[k].append(C.num(d.get(k)))
        hist["t"].append(t)
        for k, key in (("vib", "vib_rms"), ("temp", "temp_c"), ("cur", "current_a"),
                       ("volt", "voltage_v"), ("sup", "supply_v")):
            hist[k].append(C.num(d.get(key)))
        if len(buf["temp_c"]) < C.WINDOW:
            hist["health"].append(np.nan)
            return
        X, valid = C.features({k: np.array(buf[k]) for k in C.RAW})
        if not valid[-1]:
            hist["health"].append(np.nan)
            return
        x = X[-1:]
        probs = bundle["detectors"].fault_proba(x)
        h_raw, dist = C.health_raw(bundle, x, probs)
        st["health"] = 0.6 * st["health"] + 0.4 * float(h_raw[0])
        st["dist"] = float(dist[0])
        st["cond"] = 0.8 * st.get("cond", 100.0) + 0.2 * float(C.condition_index(bundle, dist)[0])
        active = []
        for f, p in probs.items():
            fault_deb[f].update(p[0] > 0.5)
            if fault_deb[f].active:
                active.append(f)
        unknown = anomaly_deb.update(dist[0] > bundle["anomaly"].limit) or anomaly_deb.active
        st["faults"] = active + (["unknown anomaly"] if unknown and not active else [])
        rul.update(t, st["cond"])
        st["rul"] = rul.estimate()
        hist["health"].append(st["health"])
        name, _ = C.state_of(st["health"])
        if name != st["state"]:
            events.appendleft(f"{datetime.now():%H:%M:%S} {name}" + (f" ({', '.join(st['faults'])})" if st["faults"] else ""))
            st["state"] = name
        if name != "HEALTHY" or active:
            cause = ", ".join(C.NICE.get(f, f) for f in st["faults"]) or "abnormal readings"
            if st["alarm"] is None:
                st["alarm"] = dict(time=f"{datetime.now():%H:%M:%S}", cause=cause, worst=st["health"])
                events.appendleft(f"{st['alarm']['time']} ALARM: {cause}")
            st["alarm"]["worst"] = min(st["alarm"]["worst"], st["health"])
        lw.writerow([f"{datetime.now():%H:%M:%S}", round(st["health"], 1), name, ";".join(st["faults"]),
                     "" if st["rul"][0] is None else round(st["rul"][0]), round(st["cond"], 1),
                     round(st["dist"], 2), d.get("_true", "")])
        lf.flush()

    def update(_):
        for _ in range(25):                 # at most 25 readings per screen refresh
            if C.inbox.empty():
                break
            d = C.inbox.get()
            st["d"] = d
            process(d)
        while hist["t"] and hist["t"][-1] - hist["t"][0] > SHOW_S:
            for k in hist:
                hist[k].popleft()
        d = st["d"]
        if d is None:
            top.set_text(f"WAITING FOR DATA ...  ({mode})")
            top.set_color("#c0392b")
            return []
        age = time.time() - d["_t"]
        top.set_text(("LIVE" if age < 3 else f"NO NEW DATA FOR {age:.0f} s") + f"   |   {mode}   |   log: {log_path}")
        top.set_color("#2e7d32" if age < 3 else "#c0392b")
        on = lambda k: "ok" if d.get(k) else "MISSING"
        sub.set_text(f"Sensors  vibration {on('mpu')}   current/voltage {on('ina')}   temperature probe {on('ds')}"
                     + (f"      true label (replay): {d.get('_true')}" if d.get("_true") else ""))

        if len(hist["t"]) < C.WINDOW:
            big.set_text("--"); state_t.set_text("STARTING"); state_t.set_color("#2563eb")
            faults_t.set_text(f"collecting {C.WINDOW} s of readings")
        else:
            h = st["health"]
            name, colour = C.state_of(h)
            big.set_text(f"{h:.0f}"); big.set_color(colour)
            state_t.set_text(name); state_t.set_color(colour)
            bar.set_width(h / 100); bar.set_color(colour)
            faults_t.set_text("Detected: " + (", ".join(C.NICE.get(f, f) for f in st["faults"]) or "no fault")
                              + f"\nDistance from healthy: {st['dist']:.1f} (limit {bundle['anomaly'].limit:.1f})")
            secs, slope = st["rul"]
            if secs is None:
                rul_t.set_text(f"Remaining useful life: no decline (condition index {st.get('cond', 100):.0f})")
                rul_t.set_color("#2e7d32")
            elif secs == 0:
                rul_t.set_text(f"Remaining useful life: condition index {st['cond']:.0f} has reached the limit. Maintain now")
                rul_t.set_color("#c0392b")
            else:
                txt = "more than 30" if secs >= C.RULEstimator.MAX_S else f"about {secs / 60:.1f}"
                rul_t.set_text(f"Remaining useful life: {txt} min "
                               f"(condition index {st['cond']:.0f}, falling {-slope:.1f} pts/min, limit {C.WARNING})")
                rul_t.set_color("#d97706")
            if st["faults"] and st["faults"][0] in C.ADVICE:
                adv = " ".join(C.ADVICE[f] for f in st["faults"] if f in C.ADVICE)
            elif st["faults"]:
                adv = "Readings are unlike healthy running but match no known fault. Inspect the rig."
            else:
                adv = "All signals within the healthy pattern. No action needed."
            advice_t.set_text(textwrap.fill(adv, 62))
        if st["alarm"]:
            a = st["alarm"]
            alarm_t.set_text(f"ALARM since {a['time']}: {a['cause']}, worst health {a['worst']:.0f}\n"
                             "Inspect, then press  a  to acknowledge.")
            alarm_t.set_color("#c0392b")
        else:
            alarm_t.set_text("")
        log_t.set_text("Events\n" + "\n".join(events))

        t = list(hist["t"])
        for line, k in ((l_h, "health"), (l_v, "vib"), (l_t, "temp"), (l_i, "cur"), (l_u, "volt"), (l_s, "sup")):
            line.set_data(t, list(hist[k]))
        last = lambda k: next((v for v in reversed(hist[k]) if v == v), float("nan"))
        ax_v.set_title(f"Vibration RMS  {last('vib'):.3f} m/s²", fontsize=11, weight="bold")
        ax_t.set_title(f"Temperature  {last('temp'):.2f} °C", fontsize=11, weight="bold")
        ax_i.set_title(f"Machine current  {last('cur'):.3f} A", fontsize=11, weight="bold")
        ax_u.set_title(f"Voltage  machine {last('volt'):.2f} V  /  supply {last('sup'):.2f} V", fontsize=11, weight="bold")
        for ax in (ax_v, ax_t, ax_i, ax_u):
            ax.relim(); ax.autoscale_view()
        if t:
            for ax in (ax_h, ax_v, ax_t, ax_i, ax_u):
                ax.set_xlim(max(0, t[-1] - SHOW_S), max(60, t[-1] + 1))
        return []

    anim = FuncAnimation(fig, update, interval=300, cache_frame_data=False)
    print(f"Monitor open ({mode}). Close the window to stop. Logging to {log_path}")
    plt.show()
    lf.close()
    return anim


if __name__ == "__main__":
    main()
