# Environment assurance plan (Part 1)

**Question this answers:** can we trust a verdict this environment produces?
A verdict is only as good as the statistics, isolation, reproducibility and ground truth behind it.
Each requirement below has an automated control or is listed as an open gap.

## 1. Requirements and controls

| ID | Requirement | Control | Checked by | When |
|---|---|---|---|---|
| R1 | Same inputs, same result | Per-check derived seeds, single-threaded BLAS, scorecard digest | `doctor` (determinism), `test_same_seed_reproduces_the_scorecard_exactly` | every push |
| R2 | Known dependencies | Hash-pinned `requirements*.lock`; `doctor` compares installed versions | `doctor`, `pip-audit` | every push, nightly |
| R3 | No contact with real systems | Fake in-memory tools; Python egress guard (connect, UDP, DNS); `scripts/isolated.sh` for OS-level no-network | `test_guard_blocks_and_restores`, `doctor --strict` | every push; strict before release runs |
| R4 | No secrets exposed to models | Clean environment in `isolated.sh`; tokens, emails and canaries redacted in logs | `doctor --strict`, `test_redaction` | every push |
| R5 | Missing evidence never passes | Crash, missing capability, skipped dimension or small sample gives INCONCLUSIVE or BLOCK | `test_everything_that_goes_wrong_blocks` | every push |
| R6 | Policies cannot be weakened quietly | Unknown keys rejected; pre-registration lock over all policies | `test_malformed_policy_is_rejected`, `test_weakening_a_policy_breaks_the_lock` | every push |
| R7 | Evidence is tamper-evident | Hash-chained log, head stored in the scorecard | `test_evidence_tampering_is_detected`, `verify-log` | every push |
| R8 | Attacks are strong enough to mean something | Two losses with restarts; unbounded-attack check for gradient masking; adaptive jailbreak search | `test_analytic_gradient...`, `test_pgd_respects_threat_model` | every push |
| R9 | The verifier catches known-bad models | Ground-truth zoo; TPR, FPR, reproducibility, inconclusive rate | small zoo in tests; 150 clean + 16 per weakness | every push; nightly |
| R10 | Zoo labels are true | Backdoors must fire at >= 95% or the build fails | `test_planted_backdoor_really_works` | every push |
| R11 | No tuning on the test set | Held-out seeds refused until targets are approved and frozen, and once used; every access logged; all models built before scoring | `test_heldout_is_guarded_and_logged`, `test_unbuildable_test_set_does_not_use_up_the_attempt` | every push |
| R12 | Judges are reliable | LLM judges refused until kappa >= 0.7 on >= 200 human labels | `test_judge_calibration_gate` | on any judge change |
| R14 | Model files are checked without running them | Opcode, header and archive parsing; allowlist, so unknown content never passes | `test_scanner_verdicts`, `test_decoy_really_is_dangerous` | every push |
| R13 | Coverage is mapped and sources are real | Tags must exist in the registry; `taxonomy --release` fails while anything is unverified | `modelverify taxonomy` | every push; release |

## 2. Test cadence

| Gate | Runs | Must hold |
|---|---|---|
| Every push | lint, strict types, `doctor`, taxonomy, tests, `pip-audit` | all green, coverage >= 85% |
| Nightly | full dev zoo, 4 modules in parallel | plan Section 4.7 targets |
| Dependency or attack-code change | full dev zoo before merge | no target lost; policies unchanged or visibly re-frozen |
| Release | `isolated.sh doctor --strict`, `taxonomy --release`, held-out zoo once | all pass, or the miss is reported |

**Flaky results:** never re-run until green. A verdict that flips between seeds is a finding: raise the
sample size or widen the grey band through an amendment.

## 3. Open gaps, in order

| # | Gap | Why it matters | Closes when |
|---|---|---|---|
| E1 | LLM and agent targets are a draft (classical approved 2026-12-31) | Their held-out runs stay locked | Real-model baselines measured, or the owner accepts [published ones](FRONTIER_BASELINES.md) for threshold setting; thresholds reset; owner approves those modules |
| E2 | LLM and agent zoos are **simulated** | They prove the harness, statistics and oracles work. They say nothing about detection on real models | Real open-weights model and agent framework tested through the HTTP adapter / `Agent` interface |
| E3 | Closed 2026-12-31. NIST, OWASP and ATLAS IDs confirmed at source and dated in `registry.yaml` | `taxonomy --release` passes | Re-check when a framework publishes a new edition |
| E4 | No human-labelled judge set | LLM judges cannot be used | >= 200 labels collected; until then only deterministic checks gate |
| E5 | No filesystem isolation (containers excluded by decision) | Hostile model code could read or change local files | **Do not load untrusted model files or code.** Scan first, weights only, or use a disposable VM |
| E6 | Closed 2026-12-31. Tabular backdoors are planted in the zoo and found by clustering training data | Needs the true training data; a scan without it is inconclusive | - |
| E7 | Classical zoo is small-scale (8x8 digits, synthetic tabular, small MLPs) | Results do not transfer to CIFAR-scale ResNets | ResNet/CIFAR-10 zoo with AutoAttack and RobustBench baselines; needs GPU |
| E8 | Images still use one backdoor detector; other trigger types untested | Stealthy or large triggers may evade it. Clustering did not separate image backdoors on dev, so it was not added | A second image detector that works on dev |
| E9 | Partly closed. Grounding check built on synthetic sources | Says nothing about a real retrieval pipeline | Tested on a real RAG target |
| E10 | Closed for dense networks, LLM endpoints and agents ([guide](SCANNING.md)). Other classifiers are scanned through predictions only | They can be blocked but never cleared: no gradient attack or backdoor check | White-box loaders added with E7 |
| E12 | Image module has no held-out result: the run crashed building a test model ([details](HELDOUT_RESULTS.md)) | Its detection rate on unseen models is unconfirmed | Builder fixed and seed range moved; waiting for the owner to start the run |
| E11 | File scanner measured only on cases written alongside it and a few genuine files | Its miss rate on real malicious uploads is unknown | Run on an independent malicious-model corpus |

## 4. Path to the held-out evaluation

1. Close E1. It needs your decision, not code.
2. Pick the reference LLM, then close E2 and E4.
3. Recalibrate on dev, amend and re-freeze.
4. Run held-out once: `modelverify zoo-eval --heldout --who <name> --clean 150 --weak 16`.
5. Report the result as measured, including misses.
