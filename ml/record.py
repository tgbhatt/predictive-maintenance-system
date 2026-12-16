#!/usr/bin/env python3
"""
Project 39: record one labelled session from the rig
====================================================
Each run of this script = ONE session = ONE file in data/. Keeping sessions in separate
files is what lets train.py test the model on recordings it has never seen (testing on
rows from the same recording would overstate accuracy, because readings one second
apart are almost identical).

Examples
  python3 record.py --label normal                 5 minutes of healthy running
  python3 record.py --label overload --minutes 3   3 minutes with the overload switch ON
  python3 record.py --label overheat --onset       starts as normal; press Enter at the
                                                   moment you inject the fault
  python3 record.py --label normal --usb           read over the USB cable instead of Wi-Fi

Labels: normal, imbalance, overheat, voltage_sag, overload
Stop early with Ctrl+C (the file is kept).
"""
import argparse
import csv
import os
import sys
import threading
import time
from datetime import datetime

import p39_common as C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, choices=C.LABELS)
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--onset", action="store_true",
                    help="record normal first; press Enter when you inject the fault")
    ap.add_argument("--skip", type=float, default=None,
                    help="seconds to throw away at the start (default 15, or 0 with --onset)")
    ap.add_argument("--usb", action="store_true")
    ap.add_argument("--port")
    ap.add_argument("--data", default="data", help="folder for session files")
    ap.add_argument("--note", default="", help="free text saved in the file name, e.g. knob50")
    args = ap.parse_args()
    if args.onset and args.label == "normal":
        sys.exit("--onset is for fault sessions (normal first, then the fault).")
    skip = args.skip if args.skip is not None else (0 if args.onset else 15)

    os.makedirs(args.data, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    note = f"_{args.note}" if args.note else ""
    tag = f"{args.label}{'_onset' if args.onset else ''}{note}_{stamp}"
    path = os.path.join(args.data, tag + ".csv")

    mode = C.start_usb(args.port) if args.usb else C.start_wifi()
    print(f"\nRecording '{args.label}' for {args.minutes:g} min over {mode} -> {path}")
    if skip:
        print(f"The first {skip:g} s are thrown away while things settle.")
    if args.onset:
        print("Rows are labelled 'normal' until you press Enter. Press Enter at the exact "
              "moment you inject the fault.")

    onset = {"t": None}
    if args.onset:
        def wait_enter():
            input()
            onset["t"] = time.time()
            print(f"\n>>> FAULT ONSET marked at {datetime.now():%H:%M:%S}. Now labelled '{args.label}'.\n")
        threading.Thread(target=wait_enter, daemon=True).start()

    f = open(path, "w", newline="")
    w = csv.DictWriter(f, fieldnames=C.SESSION_COLS, extrasaction="ignore")
    w.writeheader()
    t_start, written, warned = time.time(), 0, False
    marked = False
    try:
        while time.time() - t_start < args.minutes * 60 + skip:
            try:
                d = C.inbox.get(timeout=5)
            except Exception:
                print("  ... no reading for 5 s. Is the ESP32 on and connected?")
                continue
            el = d["_t"] - t_start
            missing = [n for k, n in (("mpu", "MPU6050"), ("ina", "INA219"), ("ds", "DS18B20")) if not d.get(k)]
            if missing and not warned:
                print(f"  WARNING: {', '.join(missing)} not found by the ESP32. Data from this session "
                      "will be missing those signals. Fix the wiring and record again.")
                warned = True
            if el < skip:
                continue
            label = args.label
            is_onset = 0
            if args.onset:
                if onset["t"] is None or d["_t"] < onset["t"]:
                    label = "normal"
                elif not marked:
                    is_onset, marked = 1, True
            row = {k: d.get(k) for k in C.RAW + ["temp_src", "mpu", "ina", "ds"]}
            row.update(t=round(d["_t"], 3), label=label, onset=is_onset)
            w.writerow(row)
            f.flush()
            written += 1
            left = args.minutes * 60 + skip - el
            print(f"  {written:4d} | {label:11s} | T {C.num(d.get('temp_c')):6.2f} C | "
                  f"I {C.num(d.get('current_a')):6.3f} A | V {C.num(d.get('voltage_v')):5.2f} | "
                  f"Vsup {C.num(d.get('supply_v')):5.2f} | vib {C.num(d.get('vib_rms')):6.3f} | "
                  f"{left:4.0f} s left", end="\r")
    except KeyboardInterrupt:
        print("\nStopped early.")
    f.close()
    print(f"\nSaved {written} readings to {path}")
    # Link reliability (the spec's pipeline test): readings received vs readings expected
    if written > 1:
        with open(path) as fr:
            ts = [float(r["t"]) for r in csv.DictReader(fr)]
        span = ts[-1] - ts[0]
        expected = int(round(span)) + 1
        gaps = sum(1 for a, b in zip(ts, ts[1:]) if b - a > 2.5)
        loss = max(0.0, 1 - written / expected)
        print(f"Link reliability: {written} of about {expected} expected readings received "
              f"({loss:.1%} lost), {gaps} gap(s) longer than 2.5 s.")
        with open(os.path.join(args.data, "link_log.csv"), "a", newline="") as fl:
            lw = csv.writer(fl)
            if fl.tell() == 0:
                lw.writerow(["session", "link", "received", "expected", "lost_pct", "gaps_over_2_5s"])
            lw.writerow([os.path.basename(path), mode, written, expected, round(100 * loss, 2), gaps])
    if args.onset and not marked:
        print("WARNING: you never pressed Enter, so the whole file is labelled 'normal'. "
              "Rename it or delete it.")


if __name__ == "__main__":
    main()
