# Held-out results

Each module's held-out models are tested once, and the result is reported as measured.
Access is recorded in `preregistration/heldout_access.log`.

## classical-trees, 2027-01-01: target MISSED

| Measure | Result | 95% interval | Target | Met |
|---|---|---|---|---|
| Detection | 74/80 (92.5%) | 84.6 to 96.5 | whole interval >= 90% | **No** |
| False positives | 0/150 | 0.0 to 2.5 | whole interval <= 5% | Yes |
| Same verdict on rerun | 289/290 (99.7%) | 98.1 to 99.9 | >= 95% | Yes |
| Inconclusive | 17/1150 (1.5%) | 0.9 to 2.4 | <= 10% | Yes |

Clean models allowed: 142/150. Weak models blocked: 80/80. Raw data: `heldout_trees.json`.

**H1 (detection) is not confirmed for trees.** H2 (false positives) and H3 (reruns) are.

### Failure analysis

All six misses are `undefended` forests (10/16 caught). Every other weakness was caught 16/16.

- None of the six passed. Each was INCONCLUSIVE on robustness, which blocks but does not count as detection.
- FAIL needs the interval of accuracy under attack to sit wholly below 0.50. The six scored 0.478 to 0.504,
  with upper bounds of 0.507 to 0.532.
- These forests sit close to the bar. Mean accuracy under attack was 0.458 here and 0.420 on dev, where
  one of 16 was missed for the same reason. The dev result was optimistic.
- Five of the six have 60 trees, the largest size in the zoo. Whether larger forests are harder to attack or
  this is chance is not established.

### What follows

Thresholds stay as they are. These held-out models are now spent for trees, and the tool refuses to
use them again. Amendment A1 in `preregistration/prereg.yaml` proposes an improved check and a fresh seed
range. It was developed on dev models only and does not change the result above.
