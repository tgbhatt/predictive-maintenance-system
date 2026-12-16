#!/usr/bin/env python3
"""
Project 39: check the remaining-useful-life (RUL) estimate against what really happened
=======================================================================================
Takes a recorded DEGRADATION session (for example: heater knob turned up slowly over
10 to 15 minutes, recorded with  record.py --label overheat --onset --minutes 15),
runs it through exactly the same pipeline as monitor.py, and compares, second by
second, the predicted remaining time with the actual time until the condition index
really crossed the FAULT limit.

Writes results/rul_<session>.png and prints the error. This is the evidence for the
spec's objective "estimate remaining useful life from degradation trends".

Run:  python3 evaluate_rul.py data/overheat_onset_....csv
      python3 evaluate_rul.py data/overheat_onset_....csv --signal temp   (time to the 35 C limit)
"""
import argparse
import os
import sys

import numpy as np

import p39_common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--model", default="models/p39_model.joblib")
    ap.add_argument("--results", default="results")
    ap.add_argument("--span", type=float, default=None, help="trend window in seconds (default from p39_common)")
    ap.add_argument("--signal", choices=["condition", "temp"], default="condition",
                    help="condition = anomaly-based condition index (generic); "
                         "temp = thermal margin to the overheat limit (physical)")
    ap.add_argument("--temp-limit", type=float, default=35.0, help="overheat limit in C (rig: 35)")
    args = ap.parse_args()
    s = C.load_session(args.session)
    if s is None:
        sys.exit("empty file")
    raw, labels, onset = s
    X, valid = C.features(raw)
    t = raw["t"] - raw["t"][0]
    idx = np.where(valid)[0]
    if args.signal == "condition":
        import joblib
        bundle = joblib.load(args.model)
        series = C.condition_index(bundle, bundle["anomaly"].distance(X[idx]))
        start, threshold, min_decline, ylabel, limit_name = 100.0, C.WARNING, 1.0, "condition index", "FAULT limit"
    else:
        # thermal margin = how many degrees are left before the overheat limit
        temp = C.clean(raw)["temp_c"][idx]
        series = args.temp_limit - temp
        start, threshold, min_decline = series[0], 0.0, 0.1
        ylabel, limit_name = f"degrees below {args.temp_limit:g} C", f"{args.temp_limit:g} C limit"
    smooth, cond = [], start
    for v in series:
        cond = 0.8 * cond + 0.2 * v
        smooth.append(cond)
    smooth = np.array(smooth)
    tt = t[idx]
    below = np.where(smooth < threshold)[0]
    if len(below) == 0:
        sys.exit(f"The {ylabel} never reached the {limit_name} in this session, so there is "
                 "no true end of life to compare with. Record a longer or stronger degradation run.")
    t_fail = tt[below[0]]
    kw = dict(threshold=threshold, min_decline=min_decline)
    if args.span is not None:
        kw["span"] = args.span
    est = C.RULEstimator(**kw)
    pred, true, when = [], [], []
    for k in range(len(tt)):
        if tt[k] >= t_fail:
            break
        est.update(tt[k], smooth[k])
        r, _ = est.estimate()
        if r is not None:
            pred.append(r)
            true.append(t_fail - tt[k])
            when.append(tt[k])
    if not pred:
        sys.exit("No RUL estimate was produced before failure (decline too fast or too short).")
    pred, true, when = map(np.array, (pred, true, when))
    err = pred - true
    mae = np.mean(np.abs(err)) / 60
    within = np.mean(np.abs(err) <= 0.3 * true + 30)
    first_warn = true[0] / 60
    print(f"True end of life at {t_fail / 60:.1f} min into the session.")
    print(f"First RUL estimate made {first_warn:.1f} min before it.")
    print(f"Mean absolute error {mae:.2f} min; {within:.0%} of estimates within 30 % (+30 s) of the truth.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(tt / 60, smooth, color="#111827")
    ax[0].axhline(threshold, color="#c0392b", ls="--", label=limit_name)
    ax[0].axvline(t_fail / 60, color="#c0392b", lw=0.8)
    ax[0].set(xlabel="minutes", ylabel=ylabel, title=f"{ylabel[0].upper() + ylabel[1:]} over the degradation run")
    ax[0].legend()
    ax[1].plot(when / 60, true / 60, color="#111827", label="actual time left")
    ax[1].plot(when / 60, pred / 60, color="#d97706", label="predicted (RUL)")
    ax[1].set(xlabel="minutes into session", ylabel=f"minutes until {limit_name}",
              title=f"RUL estimate vs truth (mean abs error {mae:.2f} min)")
    ax[1].legend()
    fig.tight_layout()
    os.makedirs(args.results, exist_ok=True)
    out = os.path.join(args.results, f"rul_{args.signal}_" + os.path.splitext(os.path.basename(args.session))[0] + ".png")
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
