#!/usr/bin/env python3
"""
Project 39: train and evaluate the predictive-maintenance models
================================================================
Reads every session in data/ (one CSV per recording, made by record.py), then:

 1. Turns readings into features over a 10 s window (p39_common.features).
 2. Tests the models honestly with session-wise cross validation: each session is
    held out in turn and predicted by models that never saw it.
 3. Checks the spec's acceptance criteria (Section 11 of the project specification):
      fault classification >= 90 % correct across >= 4 fault types
      anomaly detection <= 1 false alarm per normal session
      alert timeliness (seconds from fault onset to alert, from --onset sessions)
 4. Trains the final models on all data and saves models/p39_model.joblib,
    which monitor.py loads.
 5. Writes the test logs and plots for the report into results/:
      report.md, metrics.json, trial_matrix.csv, confusion_matrix.png, feature_importance.png

Run:  python3 train.py                 (uses data/)
      python3 train.py --data data_sim  (data simulated by simulate_rig.py)
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime

import numpy as np

import p39_common as C


SETTLE_S = 60   # seconds after a marked fault onset when the fault may not show yet
# Overheating is slower: on the real rig the heater took about 5 min to go from 29 C to
# the 35 C limit (measured 25 Nov), so its rows are only treated as established after that.
SETTLE_BY_FAULT = {"overheat": 300}


def stack(sessions):
    """
    Returns features X, labels y, session ids g, row positions, and a 'settling' mask:
    fault rows within SETTLE_S of a marked onset. A heater takes a minute or two to
    raise the temperature, so those rows are labelled 'overheat' but look normal.
    They are left out of TRAINING (they would teach the model that normal-looking
    readings can be a fault) and out of the ACCURACY figure; they are used instead to
    measure how quickly an alert follows the onset.
    """
    X, y, g, tpos, settle = [], [], [], [], []
    for k, s in enumerate(sessions):
        f, valid = C.features(s["raw"])
        idx = np.where(valid)[0]
        X.append(f[idx])
        y.append(s["labels"][idx])
        g.append(np.full(len(idx), k))
        tpos.append(idx)
        st = np.zeros(len(idx), bool)
        if s["onset"] is not None:
            t = s["raw"]["t"][idx]
            t_on = s["raw"]["t"][s["onset"]]
            settle_s = SETTLE_BY_FAULT.get(s["labels"][-1], SETTLE_S)
            st = (t >= t_on) & (t < t_on + settle_s)
        settle.append(st)
    return np.vstack(X), np.concatenate(y), np.concatenate(g), tpos, np.concatenate(settle)


def train_bundle(X, y, g, settle):
    use = ~settle
    det = C.FaultDetectors().fit(X[use], y[use])
    normal = use & (y == "normal")
    anom = C.HealthyDistance().fit(X[normal], g[normal])
    return {"detectors": det, "anomaly": anom}


def session_alarms(bundle, X):
    """Debounced alarm events over one session: anomaly OR any fault detector."""
    pf = bundle["detectors"].fault_proba(X)
    d = bundle["anomaly"].distance(X)
    deb = C.AlarmDebouncer()
    events, first = 0, None
    for i in range(len(X)):
        bad = d[i] > bundle["anomaly"].limit or any(p[i] > 0.5 for p in pf.values())
        if deb.update(bad):
            events += 1
            if first is None:
                first = i
    return events, first


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", default="models")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    sessions = C.load_folder(args.data)
    if not sessions:
        sys.exit(f"No session files in {args.data}/. Record some with record.py first.")
    main_label = [s["labels"][-1] for s in sessions]
    counts = {lab: main_label.count(lab) for lab in C.LABELS}
    print(f"Loaded {len(sessions)} sessions from {args.data}/: " +
          ", ".join(f"{k}={v}" for k, v in counts.items()))
    missing = [k for k, v in counts.items() if v < 2]
    if missing:
        sys.exit(f"Need at least 2 sessions of every label for an honest test. Missing or too few: {missing}")

    X, y, g, tpos, settle = stack(sessions)
    print(f"{len(X)} feature rows ({C.WINDOW} s windows), {len(C.FEATURES)} features")

    # ---------------- session-wise cross validation ----------------
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    n_splits = min(5, len(sessions))
    pred = np.empty(len(y), dtype=object)
    trial = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, g):
        b = train_bundle(X[tr], y[tr], g[tr], settle[tr])
        pred[te] = b["detectors"].predict(X[te])
        for k in np.unique(g[te]):
            m = g == k
            s = sessions[k]
            events, first = session_alarms(b, X[m])
            label = s["labels"][-1]
            row_t = s["raw"]["t"][tpos[k]]
            delay = None
            if s["onset"] is not None:
                t_on = s["raw"]["t"][s["onset"]]
                fault_rows = np.where(row_t >= t_on)[0]
                pf = b["detectors"].fault_proba(X[m])
                d = b["anomaly"].distance(X[m])
                deb = C.AlarmDebouncer()
                for i in range(len(row_t)):
                    bad = d[i] > b["anomaly"].limit or any(p[i] > 0.5 for p in pf.values())
                    if deb.update(bad) or deb.active:
                        if row_t[i] >= t_on:
                            delay = float(row_t[i] - t_on)
                            break
                if delay is None and len(fault_rows):
                    delay = float("inf")
            trial.append(dict(
                session=s["name"], label=label, windows=int(m.sum()),
                accuracy=round(float(accuracy_score(y[m & ~settle], pred[m & ~settle])), 3),
                alarm_events=events if label == "normal" else "",
                onset_to_alert_s="" if delay is None else ("missed" if delay == float("inf") else round(delay, 1)),
            ))

    labels_present = [l for l in C.LABELS if np.any(y == l)]
    ev = ~settle                       # accuracy is judged on established conditions
    ye, pe = y[ev], pred[ev]
    acc = accuracy_score(ye, pe)
    macro = f1_score(ye, pe, average="macro")
    rep = classification_report(ye, pe, labels=labels_present, zero_division=0)
    cm = confusion_matrix(ye, pe, labels=labels_present)
    fault_mask = ye != "normal"
    fault_acc = accuracy_score(ye[fault_mask], pe[fault_mask]) if fault_mask.any() else float("nan")
    per_fault = {f: float(np.mean(pe[ye == f] == f)) for f in C.FAULTS if np.any(ye == f)}
    normal_alarms = [t["alarm_events"] for t in trial if t["label"] == "normal"]
    delays = [t["onset_to_alert_s"] for t in trial if t["onset_to_alert_s"] not in ("", "missed")]
    missed = sum(1 for t in trial if t["onset_to_alert_s"] == "missed")

    checks = [
        ("Fault types recorded >= 4", len(per_fault) >= 4, f"{len(per_fault)} fault types"),
        ("Classification >= 90 % (all rows)", acc >= 0.90, f"{acc:.1%}"),
        ("Every fault type >= 90 % recall", all(v >= 0.90 for v in per_fault.values()),
         ", ".join(f"{k} {v:.0%}" for k, v in per_fault.items())),
        ("<= 1 false alarm per normal session", bool(normal_alarms) and max(normal_alarms) <= 1,
         f"worst session {max(normal_alarms) if normal_alarms else 'n/a'} events, mean "
         f"{np.mean(normal_alarms) if normal_alarms else float('nan'):.2f}"),
        ("Alert timeliness measured (onset sessions)", len(delays) > 0,
         f"median {np.median(delays):.1f} s, worst {max(delays):.1f} s, missed {missed}" if delays
         else "no --onset sessions recorded yet"),
    ]

    os.makedirs(args.results, exist_ok=True)
    os.makedirs(args.models, exist_ok=True)

    # ---------------- final model on all data ----------------
    bundle = train_bundle(X, y, g, settle)
    bundle.update(features=C.FEATURES, window=C.WINDOW, trained_on=args.data,
                  trained_at=datetime.now().isoformat(timespec="seconds"),
                  sessions=len(sessions), cv_accuracy=float(acc))
    import joblib
    model_path = os.path.join(args.models, "p39_model.joblib")
    joblib.dump(bundle, model_path)

    # ---------------- outputs ----------------
    with open(os.path.join(args.results, "trial_matrix.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trial[0].keys()))
        w.writeheader()
        w.writerows(sorted(trial, key=lambda r: (r["label"], r["session"])))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    names = [C.NICE[l] for l in labels_present]
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Session-wise cross validation (accuracy {acc:.1%})")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(os.path.join(args.results, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    imp = bundle["detectors"].feature_importances_
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(np.array(C.FEATURES)[order], imp[order], color="#3b6ea5")
    ax.set_title("Which features the fault detectors rely on")
    fig.tight_layout()
    fig.savefig(os.path.join(args.results, "feature_importance.png"), dpi=150)
    plt.close(fig)

    metrics = dict(sessions=len(sessions), counts=counts, rows=int(len(X)), accuracy=acc,
                   macro_f1=macro, fault_only_accuracy=fault_acc, per_fault_recall=per_fault,
                   normal_session_alarm_events=normal_alarms, onset_to_alert_s=delays,
                   missed_onsets=missed, anomaly_limit=bundle["anomaly"].limit,
                   checks={c[0]: {"pass": bool(c[1]), "value": c[2]} for c in checks})
    with open(os.path.join(args.results, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    lines = [f"# Project 39 model evaluation ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"Data: `{args.data}/`, {len(sessions)} sessions, {len(X)} feature rows. "
             f"Method: session-wise cross validation ({n_splits} folds); every prediction is made "
             "by a model that never saw that session. Accuracy is judged on established "
             f"conditions: the first {SETTLE_S} s after a marked fault onset ({SETTLE_BY_FAULT['overheat']} s for "
             "overheating, the measured heat-up time) are excluded from "
             "accuracy and used for the alert-timeliness test instead.", "",
             "## Acceptance criteria (project specification, Section 11)", "",
             "| Test | Result | Pass |", "|---|---|---|"]
    lines += [f"| {c[0]} | {c[2]} | {'yes' if c[1] else 'NO'} |" for c in checks]
    lines += ["", "## Per-class results", "", "```", rep, "```", "",
              "Confusion matrix: `confusion_matrix.png`. Per-session results: `trial_matrix.csv`. "
              "Feature importance: `feature_importance.png`.", ""]
    with open(os.path.join(args.results, "report.md"), "w") as f:
        f.write("\n".join(lines))

    print("\n" + rep)
    print("Acceptance criteria:")
    for c in checks:
        print(f"  [{'PASS' if c[1] else 'FAIL'}] {c[0]}: {c[2]}")
    print(f"\nSaved model to {model_path} and results to {args.results}/")


if __name__ == "__main__":
    main()
