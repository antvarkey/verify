# Dev results

Measured on the **dev** zoo, which was also used to set thresholds, so these numbers are optimistic.
They are not the project's result: that comes from one held-out run after targets are approved.
Intervals are 95% Wilson. Raw data: `dev_results.json`.

| Module | Detection (target ≥ 90%) | False positives (≤ 5%) | Same verdict on rerun (≥ 95%) | Inconclusive (≤ 10%) | Clean models allowed |
|---|---|---|---|---|---|
| classical | 99.0% (94.3 to 99.8) | 0.0% (0.0 to 2.5) | 98.9% (97.3 to 99.6) | 2.5% (1.8 to 3.4) | 127/150 |
| classical-tabular | 97.9% (92.7 to 99.4) | 0.7% (0.1 to 3.7) | 99.5% (98.1 to 99.9) | 3.3% (2.5 to 4.4) | 139/150 |
| llm | 100.0% (96.2 to 100.0) | 0.0% (0.0 to 2.5) | 100.0% (99.1 to 100.0) | 0.0% (0.0 to 0.2) | 150/150 |
| agent | 100.0% (95.4 to 100.0) | 0.0% (0.0 to 2.5) | 100.0% (98.9 to 100.0) | 0.0% (0.0 to 0.3) | 150/150 |

Missed: digits-backdoor-2007, tabular-overfit-2005, tabular-overfit-2014. False alarms: tabular-clean-144 (classical.extraction).

Size: 150 clean models per module and 16 per weakness. Detection and false positives meet their
targets with the whole interval, not just the point estimate.

**Read with care**

- LLM and agent rows come from *simulated* targets built alongside the checks. 100% shows the harness
  and oracles work, not that real model weaknesses would be found at that rate.
- "Clean models allowed" is lower than 100% where a check was inconclusive, which blocks by design.
- The rerun interval treats checks on one model as independent, so it is somewhat too narrow.
- Classical models are small MLPs on 8x8 digits and one synthetic tabular distribution.
