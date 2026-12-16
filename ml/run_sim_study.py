#!/usr/bin/env python3
"""
Project 39: repeat the whole evaluation on several independently simulated datasets
==================================================================================
With ~45 sessions, one train/test run depends on luck (which sessions land in which
fold, how mild the imbalance clips were). This script generates N datasets with
different random seeds, runs train.py, the threshold baseline and the RUL test on
each, and reports the mean and the range. Report THESE numbers, not one lucky run.

Run:  python3 run_sim_study.py            (5 seeds, about 2 minutes)
      python3 run_sim_study.py --seeds 10
Writes results/sim_study.json and results/sim_study.md
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

import baseline_thresholds as B

PY = sys.executable


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 and "never reached" not in r.stdout + r.stderr:
        sys.exit(f"Failed: {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return r.stdout + r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--work", default="sim_study_tmp")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    os.makedirs(args.results, exist_ok=True)
    rows = []
    for k in range(args.seeds):
        seed = 1000 + k
        d = os.path.join(args.work, f"seed{seed}")
        run([PY, "simulate_rig.py", "--out", d, "--seed", str(seed)])
        run([PY, "train.py", "--data", d, "--models", d + "_models", "--results", d + "_results"])
        m = json.load(open(os.path.join(d + "_results", "metrics.json")))
        b = B.evaluate(d)
        rul_out = run([PY, "evaluate_rul.py", os.path.join(d + "_rul", "overheat_degradation_SIM.csv"),
                       "--signal", "temp", "--results", d + "_results"])
        mae = re.search(r"Mean absolute error ([\d.]+) min", rul_out)
        within = re.search(r"(\d+)% of estimates within", rul_out)
        ahead = re.search(r"First RUL estimate made ([\d.]+) min before", rul_out)
        rows.append(dict(
            seed=seed,
            ml_accuracy=m["accuracy"], ml_macro_f1=m["macro_f1"],
            ml_recall=m["per_fault_recall"],
            ml_false_alarms=float(np.mean(m["normal_session_alarm_events"])),
            ml_worst_false_alarms=max(m["normal_session_alarm_events"]),
            ml_onset_median_s=float(np.median(m["onset_to_alert_s"])) if m["onset_to_alert_s"] else None,
            ml_missed_onsets=m["missed_onsets"],
            thr_accuracy=b["accuracy"], thr_recall=b["per_fault_recall"],
            thr_false_alarms=b["mean_false_alarms"],
            rul_mae_min=float(mae.group(1)) if mae else None,
            rul_within_pct=int(within.group(1)) if within else None,
            rul_first_warning_min=float(ahead.group(1)) if ahead else None,
        ))
        print(f"seed {seed}: ML {m['accuracy']:.1%}  thresholds {b['accuracy']:.1%}  "
              f"RUL MAE {rows[-1]['rul_mae_min']} min")

    def stat(key, sub=None):
        v = [r[key][sub] if sub else r[key] for r in rows]
        v = [x for x in v if x is not None]
        return dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v)))

    faults = list(rows[0]["ml_recall"])
    summary = dict(
        seeds=[r["seed"] for r in rows],
        ml_accuracy=stat("ml_accuracy"), ml_macro_f1=stat("ml_macro_f1"),
        ml_recall={f: stat("ml_recall", f) for f in faults},
        ml_false_alarms_per_normal_session=stat("ml_false_alarms"),
        ml_onset_to_alert_median_s=stat("ml_onset_median_s"),
        threshold_accuracy=stat("thr_accuracy"),
        threshold_recall={f: stat("thr_recall", f) for f in faults},
        threshold_false_alarms_per_normal_session=stat("thr_false_alarms"),
        rul_mae_min=stat("rul_mae_min"), rul_within_30pct=stat("rul_within_pct"),
        rul_first_warning_min=stat("rul_first_warning_min"),
        per_seed=rows,
    )
    json.dump(summary, open(os.path.join(args.results, "sim_study.json"), "w"), indent=2)

    pct = lambda s: f"{s['mean']:.1%} ({s['min']:.1%} – {s['max']:.1%})"
    num = lambda s, d=2: f"{s['mean']:.{d}f} ({s['min']:.{d}f} – {s['max']:.{d}f})"
    L = [f"# Simulation study: {len(rows)} independently simulated datasets", "",
         "All data SIMULATED from measured rig behaviour (simulate_rig.py). Mean (min – max) over seeds.", "",
         "| Metric | ML models (train.py) | Dashboard thresholds |", "|---|---|---|",
         f"| Accuracy (established rows) | {pct(summary['ml_accuracy'])} | {pct(summary['threshold_accuracy'])} |"]
    for f in faults:
        L.append(f"| Recall: {f} | {pct(summary['ml_recall'][f])} | {pct(summary['threshold_recall'][f])} |")
    L += [f"| False alarms per healthy session | {num(summary['ml_false_alarms_per_normal_session'])} | "
          f"{num(summary['threshold_false_alarms_per_normal_session'])} |",
          f"| Median onset → alert (s) | {num(summary['ml_onset_to_alert_median_s'], 1)} | – |", "",
          "Remaining useful life (time to the 35 °C limit, one degradation run per seed):", "",
          f"- mean absolute error: {num(summary['rul_mae_min'])} min",
          f"- estimates within 30 % (+30 s): {num(summary['rul_within_30pct'], 0)} %",
          f"- first estimate made {num(summary['rul_first_warning_min'], 1)} min before the limit", ""]
    open(os.path.join(args.results, "sim_study.md"), "w").write("\n".join(L))
    print("\n".join(L))
    shutil.rmtree(args.work, ignore_errors=True)


if __name__ == "__main__":
    main()
