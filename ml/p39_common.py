"""
Project 39: shared code used by record.py, train.py and monitor.py
==================================================================
Everything that must be IDENTICAL during training and during live monitoring lives
here: how readings arrive, how they are cleaned, which features are computed, and
how the models turn features into fault probabilities, an anomaly score, a health
score and a remaining-useful-life estimate. Keeping it in one file means the live
dashboard can never silently compute features differently from the training code.
"""
import csv
import glob
import json
import os
import queue
import sys
import threading
import time
from collections import deque

import numpy as np

# --------------------------------------------------------------------------
# Connection settings (must match the firmware)
# --------------------------------------------------------------------------
BROKER = "broker.hivemq.com"
PORT = 1883
TOPIC = "pinnacle5/p39/final/rig1"

# Fields the firmware sends once per second
RAW = ["temp_c", "current_a", "voltage_v", "supply_v", "vib_rms", "vib_peak", "heater_a"]

# Labels used for recording. "normal" plus the four injected faults the spec asks for.
FAULTS = ["imbalance", "overheat", "voltage_sag", "overload"]
LABELS = ["normal"] + FAULTS
NICE = {"normal": "Normal", "imbalance": "Vibration / imbalance", "overheat": "Overheating",
        "voltage_sag": "Voltage sag", "overload": "Current overload"}
ADVICE = {
    "imbalance": "Vibration above normal: check the motor mounting, bearings and any loose "
                 "or unbalanced rotating part.",
    "overheat": "Temperature rising above normal: reduce load, check cooling, let the machine "
                "cool before continuing.",
    "voltage_sag": "Supply voltage sagging under load: check battery charge, connectors and "
                   "wiring for loose or corroded contacts.",
    "overload": "Current above normal: the machine is drawing more power than usual. Check for "
                "a short, a seized part or an extra load.",
}

# --------------------------------------------------------------------------
# Receiving readings: Wi-Fi (MQTT broker) or USB cable
# --------------------------------------------------------------------------
inbox = queue.Queue()


def _handle(text, source):
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        return
    d["_t"] = time.time()
    d["_src"] = source
    inbox.put(d)


def start_wifi():
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        sys.exit("Missing library. Run:  pip3 install paho-mqtt")

    def on_connect(client, userdata, flags, rc, properties=None):
        print(f"Connected to {BROKER}, listening on '{TOPIC}'")
        client.subscribe(TOPIC)

    def on_message(client, userdata, msg):
        _handle(msg.payload.decode(errors="ignore"), "Wi-Fi")

    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    except AttributeError:
        client = mqtt.Client()
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect_async(BROKER, PORT, keepalive=60)
    client.loop_start()
    return "Wi-Fi"


def start_usb(port=None):
    try:
        import serial
    except ImportError:
        sys.exit("Missing library. Run:  pip3 install pyserial")
    if not port:
        found = sorted(glob.glob("/dev/cu.usbserial*") + glob.glob("/dev/cu.SLAB_USBtoUART*")
                       + glob.glob("/dev/cu.wchusbserial*") + glob.glob("/dev/ttyUSB*")
                       + glob.glob("COM[0-9]*"))
        if not found:
            sys.exit("No ESP32 found on USB. Check the cable (must be a data cable).")
        port = found[0]
    try:
        ser = serial.Serial(port, 115200, timeout=1)
    except Exception as e:
        sys.exit(f"Could not open {port}: {e}\nClose Arduino IDE's Serial Monitor and try again.")
    print(f"Reading the ESP32 over USB on {port}")

    def run():
        while True:
            line = ser.readline().decode(errors="ignore").strip()
            if line.startswith("{"):
                _handle(line, "USB")
            elif line.startswith("#"):
                print(line)
    threading.Thread(target=run, daemon=True).start()
    return "USB"


def num(v):
    """None / missing -> NaN, everything else -> float."""
    try:
        return float("nan") if v is None or v == "" else float(v)
    except (TypeError, ValueError):
        return float("nan")


# --------------------------------------------------------------------------
# Session files written by record.py
# --------------------------------------------------------------------------
SESSION_COLS = ["t", "label", "onset"] + RAW + ["temp_src", "mpu", "ina", "ds"]


def load_session(path):
    """Returns (raw dict of float arrays, labels array, has_onset, onset_index)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    raw = {k: np.array([num(r.get(k)) for r in rows]) for k in RAW}
    raw["t"] = np.array([num(r.get("t")) for r in rows])
    labels = np.array([r.get("label", "") for r in rows])
    onset_idx = next((i for i, r in enumerate(rows) if r.get("onset") == "1"), None)
    return raw, labels, onset_idx


def load_folder(folder):
    files = sorted(p for p in glob.glob(os.path.join(folder, "*.csv"))
                   if os.path.basename(p) != "link_log.csv")
    sessions = []
    for p in files:
        s = load_session(p)
        if s is None:
            continue
        raw, labels, onset = s
        sessions.append(dict(path=p, name=os.path.basename(p), raw=raw, labels=labels, onset=onset))
    return sessions


# --------------------------------------------------------------------------
# Cleaning and features
# --------------------------------------------------------------------------
WINDOW = 10        # readings (= seconds at 1 reading per second) for most features
SLOPE_WINDOW = 60  # temperature slope uses up to 60 s: over 10 s, sensor steps of
                   # 0.0625 C make the slope swing by about 1.4 C/min with no real change
FEATURES = [
    "temp_c", "temp_slope_c_per_min",
    "current_mean", "current_std",
    "voltage_mean", "voltage_drop",
    "vib_rms_mean", "vib_rms_std", "crest_factor",
    "amps_per_volt",
]
WHY = {
    "temp_c": "absolute temperature of the machine body",
    "temp_slope_c_per_min": "how fast temperature is rising (over the last 60 s): warns of overheating before a limit is hit",
    "current_mean": "average current over 10 s: overload raises it, sag lowers it",
    "current_std": "current spikes and fluctuation",
    "voltage_mean": "machine supply voltage",
    "voltage_drop": "supply voltage minus machine voltage: the sag itself, unaffected by battery charge",
    "vib_rms_mean": "vibration energy (root mean square)",
    "vib_rms_std": "how unsteady the vibration is",
    "crest_factor": "peak / RMS: shape of the vibration (impacts vs smooth rotation)",
    "amps_per_volt": "electrical load on the machine",
}


def clean(raw):
    """
    1. DS18B20 error codes (85.0 = power-on value, -127 = no answer) become missing.
    2. Missing readings are filled with the last good value, for at most 5 readings.
    3. If the supply-voltage divider is not fitted (whole session missing), the
       voltage drop feature is set to 0 so the rest still works.
    """
    raw = {k: np.array(v, dtype=float).copy() for k, v in raw.items()}
    t = raw["temp_c"]
    t[(t == 85.0) | (t <= -100)] = np.nan
    for k in RAW:
        v = raw[k]
        last, gap = np.nan, 0
        for i in range(len(v)):
            if np.isnan(v[i]):
                gap += 1
                if gap <= 5:
                    v[i] = last
            else:
                last, gap = v[i], 0
    if np.all(np.isnan(raw["supply_v"])):
        raw["supply_v"] = raw["voltage_v"].copy()
    # 4. Single-reading spikes (a bump to the table, a garbled INA219 read) are replaced
    #    by the median of the last 5 readings (trailing Hampel filter, so it works live).
    #    A real fault lasts, so it passes through after about 2 readings.
    for k in SPIKE_FILTERED:
        raw[k] = despike(raw[k])
    return raw


SPIKE_FILTERED = ["current_a", "voltage_v", "vib_rms", "vib_peak"]


def despike(v, win=5, n_sigma=3.0):
    v = np.asarray(v, dtype=float)
    out = v.copy()
    for i in range(win - 1, len(v)):
        w = v[i - win + 1: i + 1]
        w = w[~np.isnan(w)]
        if len(w) < 3 or np.isnan(v[i]):
            continue
        med = np.median(w)
        mad = 1.4826 * np.median(np.abs(w - med))
        if mad > 0 and abs(v[i] - med) > n_sigma * mad and abs(v[i] - med) > 0.25 * abs(med):
            out[i] = med
    return out


def features(raw):
    """
    Trailing-window features. Row i describes readings i-WINDOW+1 .. i.
    Returns (X, valid) where valid marks rows with no missing inputs.
    """
    raw = clean(raw)
    n = len(raw["temp_c"])
    X = np.full((n, len(FEATURES)), np.nan)
    for i in range(WINDOW - 1, n):
        s = slice(i - WINDOW + 1, i + 1)
        temp, cur, volt = raw["temp_c"][s], raw["current_a"][s], raw["voltage_v"][s]
        sup, rms, peak = raw["supply_v"][s], raw["vib_rms"][s], raw["vib_peak"][s]
        if np.isnan(np.concatenate([temp, cur, volt, sup, rms, peak])).any():
            continue
        v_mean = volt.mean()
        long = raw["temp_c"][max(0, i - SLOPE_WINDOW + 1): i + 1]
        long = long[~np.isnan(long)]
        slope = np.polyfit(np.arange(len(long)), long, 1)[0] * 60 if len(long) >= WINDOW else np.nan
        X[i] = [
            temp[-1], slope,
            cur.mean(), cur.std(),
            v_mean, (sup - volt).mean(),
            rms.mean(), rms.std(), np.mean(peak / np.maximum(rms, 1e-6)),
            cur.mean() / max(v_mean, 0.1),
        ]
    valid = ~np.isnan(X).any(axis=1)
    return X, valid


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class FaultDetectors:
    """
    One Random Forest per fault, each only given the features that physically carry
    evidence of that fault. Two reasons:
      - faults can happen together (a single multi-class model can only say one)
      - a detector cannot learn shortcuts such as "high vibration means not overheating",
        which is only true because each recording contained one fault
    """
    EVIDENCE = {
        "imbalance": ["vib_rms_mean", "vib_rms_std", "crest_factor", "current_mean", "amps_per_volt"],
        "overheat": ["temp_c", "temp_slope_c_per_min"],
        "voltage_sag": ["voltage_mean", "voltage_drop", "current_mean", "amps_per_volt", "vib_rms_mean"],
        "overload": ["current_mean", "current_std", "amps_per_volt", "voltage_drop", "voltage_mean"],
    }

    def fit(self, X, y):
        from sklearn.ensemble import RandomForestClassifier
        self.models = {}
        for fault, cols in self.EVIDENCE.items():
            if not np.any(y == fault):
                continue                      # fault not recorded yet: no detector
            idx = [FEATURES.index(c) for c in cols]
            rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                        class_weight="balanced", random_state=0, n_jobs=-1)
            rf.fit(X[:, idx], y == fault)
            rf.n_jobs = 1     # predicting one row at a time is far faster without worker threads
            self.models[fault] = (idx, rf)
        imp = np.zeros(len(FEATURES))
        for idx, rf in self.models.values():
            imp[idx] += rf.feature_importances_ / max(len(self.models), 1)
        self.feature_importances_ = imp
        return self

    def fault_proba(self, X):
        return {f: rf.predict_proba(X[:, idx])[:, 1] for f, (idx, rf) in self.models.items()}

    def p_normal(self, X):
        p = self.fault_proba(X)
        return np.prod([1 - v for v in p.values()], axis=0) if p else np.ones(len(X))

    def predict(self, X):
        """Single label (for scoring against single-fault recordings)."""
        p = self.fault_proba(X)
        faults = list(p)
        P = np.column_stack([p[f] for f in faults])
        best = np.array(faults, dtype=object)[P.argmax(1)]
        return np.where(P.max(1) > 0.5, best, "normal")


class HealthyDistance:
    """
    Anomaly detector trained on NORMAL data only: Mahalanobis distance (how many
    standard deviations from healthy, accounting for features that move together),
    with a Ledoit-Wolf shrinkage covariance that stays stable with correlated features.
    It needs no fault examples, so it can flag a fault type nobody recorded.
    """
    ALARM_PCT = 99.9   # about 1 window in 1000 of a new healthy session crosses it

    def _fit_cov(self, Xn):
        from sklearn.covariance import LedoitWolf
        self.mu, self.sd = Xn.mean(0), Xn.std(0) + 1e-9
        self.cov = LedoitWolf().fit((Xn - self.mu) / self.sd)

    def fit(self, Xn, groups=None):
        """
        The alarm limit is set from sessions the detector has NOT seen: each normal
        session is held out in turn, the detector is fitted on the others, and the
        held-out distances are pooled. A limit set on the training rows themselves
        is too tight, because every new session differs a little (room temperature,
        battery charge) and would raise false alarms.
        """
        if groups is not None and len(np.unique(groups)) >= 3:
            held_out = []
            for gname in np.unique(groups):
                m = groups == gname
                self._fit_cov(Xn[~m])
                held_out.append(self.distance(Xn[m]))
            pooled = np.concatenate(held_out)
        else:
            pooled = None
        self._fit_cov(Xn)
        d = pooled if pooled is not None else self.distance(Xn)
        self.limit = float(np.percentile(d, self.ALARM_PCT))
        return self

    def distance(self, X):
        return np.sqrt(self.cov.mahalanobis((X - self.mu) / self.sd))


def health_raw(bundle, X, probs=None):
    """
    Health 0..100 for each feature row = average of two views:
      classifier view  P(no known fault)
      anomaly view     1 inside the healthy limit, falling to 0 at three times the limit
    probs: fault probabilities already computed for X (saves predicting twice).
    """
    det, anom = bundle["detectors"], bundle["anomaly"]
    if probs is None:
        probs = det.fault_proba(X)
    p_norm = np.prod([1 - v for v in probs.values()], axis=0) if probs else np.ones(len(X))
    d = anom.distance(X)
    a_norm = np.clip(1 - (d - anom.limit) / (2 * anom.limit), 0, 1)
    return 100 * (p_norm + a_norm) / 2, d


def condition_index(bundle, dist):
    """
    Condition index 0..100 from the anomaly distance alone: 100 inside the healthy limit,
    0 at three times the limit. Unlike the health score it has no sudden steps when a
    classifier changes its mind, so it is the quantity used to estimate remaining life.
    """
    lim = bundle["anomaly"].limit
    return 100 * np.clip(1 - (np.asarray(dist) - lim) / (2 * lim), 0, 1)


class AlarmDebouncer:
    """
    An alarm starts after ON readings in a row are abnormal and ends after OFF readings
    in a row are normal. This stops one noisy reading from raising an alarm, which is
    what the spec's '<= 1 false alarm per session' asks for.
    """
    def __init__(self, on=3, off=5):
        self.on, self.off = on, off
        self.active, self.run_bad, self.run_good = False, 0, 0

    def update(self, bad):
        if bad:
            self.run_bad += 1
            self.run_good = 0
        else:
            self.run_good += 1
            self.run_bad = 0
        started = False
        if not self.active and self.run_bad >= self.on:
            self.active, started = True, True
        elif self.active and self.run_good >= self.off:
            self.active = False
        return started


class RULEstimator:
    """
    Remaining useful life from the degradation trend: a straight line is fitted to the
    condition index over the last `span` seconds. If it is falling, the time until the
    line reaches the FAULT threshold is the estimate. Honest limits: it assumes the
    trend continues at the same rate, and it can only be validated on degradation runs
    recorded on this rig (see train.py / monitor.py --replay).
    """
    MAX_S = 1800   # estimates above 30 min are shown as "more than 30 min"

    def __init__(self, threshold=40.0, span=180, min_points=30, min_decline=1.0):
        # span=180 s: on the synthetic degradation run, 90/120/180/240/300 s gave mean
        # errors of 3.2/3.1/1.9/2.4/3.1 min. Re-check on REAL degradation runs with
        # evaluate_rul.py --span and change it here if another value does better.
        self.threshold, self.span, self.min_points = threshold, span, min_points
        self.min_decline = min_decline / 60.0   # points per second; smaller declines are noise
        self.hist = deque()

    def update(self, t, h):
        self.hist.append((t, h))
        while self.hist and t - self.hist[0][0] > self.span:
            self.hist.popleft()

    def estimate(self):
        """Returns (seconds or None, slope in health points per minute)."""
        if len(self.hist) < self.min_points:
            return None, 0.0
        t = np.array([p[0] for p in self.hist])
        h = np.array([p[1] for p in self.hist])
        slope = np.polyfit(t - t[0], h, 1)[0]
        h_now = h[-5:].mean()
        if h_now <= self.threshold:
            return 0.0, slope * 60
        if slope >= -self.min_decline:   # flat, improving or noise: no end of life predicted
            return None, slope * 60
        return min((h_now - self.threshold) / -slope, self.MAX_S), slope * 60


HEALTHY, WARNING = 75, 40


def state_of(h):
    if h >= HEALTHY:
        return "HEALTHY", "#2e7d32"
    if h >= WARNING:
        return "WARNING", "#d97706"
    return "FAULT", "#c0392b"
