# Held-out results

Run once on 2026-12-31 from commit `c11229f`, with no network, at the approved size (150 clean models, 16 per
weakness). Thresholds were frozen beforehand. Intervals are 95% Wilson. Raw data: `heldout_results.json`.

| Module | Detection (target ≥ 90%) | False positives (≤ 5%) | Same verdict on rerun (≥ 95%) | Inconclusive (≤ 10%) | Clean models allowed |
|---|---|---|---|---|---|
| classical-tabular | 99.0% (94.3 to 99.8) | 1.3% (0.4 to 4.7) | 100.0% (99.0 to 100.0) | 3.1% (2.3 to 4.1) | 139/150 |
| classical (image) | **no result: run crashed** | - | - | - | - |

## Tabular: all targets met

- **Missed:** tabular-backdoor-16008. The backdoor check did not fail it, though the model was still blocked overall.
- **False alarms:** tabular-clean-10009 (copying attack) and tabular-clean-10033 (accuracy).
- Holds for small dense networks on one synthetic distribution, not for tabular models in general.

## Image: no result

The run stopped while building model seed 12000: its planted backdoor did not reach the required 95% success rate even
at the highest poisoning rate, so the zoo refused to label it as backdoored. This is a fault in the test set builder,
not a verdict on the verifier. The builder should have been checked for this before the run.

No verdicts were printed or saved, so nothing was learned that could influence thresholds. The attempt still counts and
stays in `preregistration/heldout_access.log`. It has not been rerun.

### Cause and fix

Two of the four held-out trigger positions lay over the digit strokes, where a bright patch looks like part of the
digit. Six development seeds per position, success rate of the planted trigger:

| Position | 20% poisoned | 60% poisoned (the maximum) |
|---|---|---|
| Top centre | 69% on average | 99.9% on average, worst 99.5% |
| Bottom centre | 53% | 96.4%, worst 92.6%: below the 95% needed |
| Edge positions, little ink | 100% | 100% |

- **Triggers** now use four edge positions that development never used. On 200 development seeds, every backdoor was
  planted without raising the poison rate.
- **Every test model is built before any is scored.** If one fails, the run stops and the attempt is not used.
- **Results are saved after each module,** and a seed range that has been used is refused.
- **Seeds** for the image module now start at 20000. No model from that range has been built or scored.

Limit: backdoors whose trigger covers the digit itself are no longer in the test set, so the next result will not
speak for them.
