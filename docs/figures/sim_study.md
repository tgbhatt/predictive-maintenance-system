# Simulation study: 5 independently simulated datasets

All data SIMULATED from measured rig behaviour (simulate_rig.py). Mean (min – max) over seeds.

| Metric | ML models (train.py) | Dashboard thresholds |
|---|---|---|
| Accuracy (established rows) | 97.2% (95.0% – 99.7%) | 96.6% (94.6% – 98.6%) |
| Recall: imbalance | 98.9% (94.8% – 100.0%) | 97.0% (90.8% – 99.7%) |
| Recall: overheat | 95.5% (86.0% – 100.0%) | 85.9% (73.3% – 95.8%) |
| Recall: voltage_sag | 98.8% (94.8% – 100.0%) | 99.7% (99.7% – 99.7%) |
| Recall: overload | 100.0% (100.0% – 100.0%) | 98.8% (97.3% – 99.7%) |
| False alarms per healthy session | 0.12 (0.00 – 0.25) | 0.57 (0.08 – 1.17) |
| Median onset → alert (s) | 9.9 (9.0 – 10.5) | – |

Remaining useful life (time to the 35 °C limit, one degradation run per seed):

- mean absolute error: 4.26 (3.82 – 4.62) min
- estimates within 30 % (+30 s): 65 (61 – 70) %
- first estimate made 9.7 (8.6 – 10.8) min before the limit
