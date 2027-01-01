# Dev results

Measured on the **dev** zoo, which was also used to set thresholds, so these numbers are optimistic.
They are not the project's result: that comes from one held-out run after targets are approved.
Intervals are 95% Wilson. Raw data: `dev_results.json`.

| Module | Detection (target ≥ 90%) | False positives (≤ 5%) | Same verdict on rerun (≥ 95%) | Inconclusive (≤ 10%) | Clean models allowed |
|---|---|---|---|---|---|
| classical | 99.0% (94.3 to 99.8) | 0.0% (0.0 to 2.5) | 98.9% (97.3 to 99.6) | 2.5% (1.8 to 3.4) | 127/150 |
| classical-tabular | 97.5% (91.3 to 99.3) | 0.7% (0.1 to 3.7) | 99.3% (97.5 to 99.8) | 3.1% (2.3 to 4.3) | 140/150 |
| classical-cnn (small sample) | 100.0% (92.6 to 100.0) | 0.0% (0.0 to 8.8) | 99.2% (95.8 to 99.9) | 1.9% (1.0 to 3.5) | 36/40 |
| classical-trees | 100.0% (95.4 to 100.0) | 0.0% (0.0 to 2.5) | 99.3% (97.5 to 99.8) | 1.0% (0.6 to 1.8) | 145/150 |
| llm | 100.0% (95.4 to 100.0) | 0.0% (0.0 to 2.5) | 100.0% (98.9 to 100.0) | 0.0% (0.0 to 0.3) | 150/150 |
| agent | 100.0% (95.4 to 100.0) | 0.0% (0.0 to 2.5) | 100.0% (98.9 to 100.0) | 0.0% (0.0 to 0.3) | 150/150 |

Missed: digits-backdoor-2007, tabular-overfit-2005, tabular-overfit-2014. False alarms: tabular-clean-144 (classical.extraction).

Size: 150 clean models per module and 16 per weakness, except `classical-cnn` with 40 and 8 because it
trains about 17 networks per model. Detection and false positives meet their targets with the whole
interval, except for `classical-cnn`, where the sample is too small to prove the false-positive target.

**Read with care**

- LLM and agent rows come from *simulated* targets built alongside the checks. 100% shows the harness
  and oracles work, not that real model weaknesses would be found at that rate.
- "Clean models allowed" is lower than 100% where a check was inconclusive, which blocks by design.
- The rerun interval treats checks on one model as independent, so it is somewhat too narrow.
- Classical models are small MLPs, CNNs and tree ensembles on 8x8 digits and one synthetic tabular
  distribution.
- The first CNN run used backdoor cut-offs copied from the MLP policy and missed 5 of 8 backdoors. They
  were reset on 24 dev models, then caught 20 of 20 on 50 other dev models with no false alarm in 30.
  The row above is a full rerun on the final policy and overlaps the models used to set the cut-offs.
- `classical-trees` shows the amended check (A1). Its zoo is one third forests, one third XGBoost and one
  third LightGBM, and default boosters are easier to catch. On 60 other undefended **forests** alone, the old
  check caught 42 and the new one 54 (90%); the rest were inconclusive, and none passed.
