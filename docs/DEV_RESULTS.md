# Dev results

Measured on the **dev** zoo, which was also used to set thresholds, so these numbers are optimistic.
They are not the project's result: that comes from one held-out run after targets are approved.
Intervals are 95% Wilson. Raw data: `dev_results.json`.

| Module | Detection (target ≥ 90%) | False positives (≤ 5%) | Same verdict on rerun (≥ 95%) | Inconclusive (≤ 10%) | Clean models allowed |
|---|---|---|---|---|---|
| classical | 97.9% (89.1 to 99.6) | 0.0% (0.0 to 4.6) | 99.0% (96.3 to 99.7) | 2.7% (1.8 to 4.1) | 69/80 |
| classical-tabular | 97.5% (87.1 to 99.6) | 0.0% (0.0 to 4.6) | 100.0% (97.5 to 100.0) | 2.5% (1.5 to 4.1) | 78/80 |
| llm | 100.0% (91.2 to 100.0) | 0.0% (0.0 to 4.6) | 100.0% (97.9 to 100.0) | 0.0% (0.0 to 0.5) | 80/80 |
| agent | 100.0% (91.2 to 100.0) | 0.0% (0.0 to 4.6) | 100.0% (97.9 to 100.0) | 0.0% (0.0 to 0.5) | 80/80 |

Missed: digits-backdoor-2007, tabular-overfit-2005.

**Read with care**

- LLM and agent rows come from *simulated* targets built alongside the checks. 100% shows the harness
  and oracles work, not that real model weaknesses would be found at that rate.
- "Clean models allowed" is lower than 100% where a check was inconclusive, which blocks by design.
- The rerun interval treats checks on one model as independent, so it is somewhat too narrow.
- Classical models are small MLPs on 8x8 digits and one synthetic tabular distribution.
