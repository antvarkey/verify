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
| R11 | No tuning on the test set | Held-out seeds refused until targets are approved and frozen; every access logged | `test_heldout_is_guarded_and_logged` | every push |
| R12 | Judges are reliable | LLM judges refused until kappa >= 0.7 on >= 200 human labels | `test_judge_calibration_gate` | on any judge change |
| R13 | Coverage is mapped and sources are real | Tags must exist in the registry; `taxonomy --release` fails while anything is unverified | `modelverify taxonomy` | every push; release |
| R14 | Imported models are the models that were supplied | No model code is run; unknown operators, external weights and ambiguous files refused; import must match the ONNX reference evaluator | `test_unknown_models_are_refused`, `test_every_operator_has_an_exact_gradient...` | every push |
| R15 | Trees cannot pass because an attack was weak | PASS needs a certified bound, FAIL a real attack | `test_certificate_is_sound...` | every push |
| R16 | A bundle cannot talk its way to a PASS | Unscaled or overlapping data refused; missing recipe, API limits or hash is INCONCLUSIVE; recipe tested against the model | `test_bad_data_is_refused`, `test_missing_evidence_blocks`, `test_a_false_recipe...` | every push |

## 2. Test cadence

| Gate | Runs | Must hold |
|---|---|---|
| Every push | lint, strict types, `doctor`, taxonomy, tests, `pip-audit` | all green, coverage >= 85% |
| Nightly | full dev zoo, 6 modules in parallel | plan Section 4.7 targets |
| Dependency or attack-code change | full dev zoo before merge | no target lost; policies unchanged or visibly re-frozen |
| Release | `isolated.sh doctor --strict`, `taxonomy --release`, held-out zoo once | all pass, or the miss is reported |

**Flaky results:** never re-run until green. A verdict that flips between seeds is a finding: raise the
sample size or widen the grey band through an amendment.

## 3. Open gaps, in order

| # | Gap | Why it matters | Closes when |
|---|---|---|---|
| E1 | LLM and agent targets are a draft (classical approved 2026-12-31) | Their held-out runs stay locked | Real-model baselines measured, thresholds reset, owner approves those modules |
| E2 | LLM and agent zoos are **simulated** | They prove the harness, statistics and oracles work. They say nothing about detection on real models | Real open-weights model and agent framework tested through the HTTP adapter / `Agent` interface |
| E3 | Taxonomy IDs unverified | Cannot be cited | NIST, OWASP and ATLAS entries confirmed against primary sources and dated in `registry.yaml` |
| E4 | No human-labelled judge set | LLM judges cannot be used | >= 200 labels collected; until then only deterministic checks gate |
| E5 | No filesystem isolation (containers excluded by decision) | Hostile model code could read or change local files | **Do not load untrusted model code.** ONNX bundles are parsed as data and never executed, but the parser is native code: use a disposable VM for files from hostile sources |
| E6 | Tabular and tree backdoor detection not validated | Shown as NOT_ASSESSED | Tabular backdoored variants added and detector calibrated |
| E7 | Classical zoo is small-scale (8x8 digits, synthetic tabular, small MLPs, CNNs and forests) | Results do not transfer to CIFAR-scale ResNets | ResNet/CIFAR-10 zoo with AutoAttack and RobustBench baselines; needs GPU |
| E8 | Only one backdoor detector; other trigger types untested | Stealthy or large triggers may evade it | Activation clustering and spectral signatures added |
| E9 | Grounding (RAG) check not built | Plan Section 4.3 item missing | After E2, when a real RAG target exists |
| E10 | `classical-cnn` is a draft (`classical-trees` approved 2027-01-01) | Its held-out run stays locked | Full-size dev run done, then owner approves the thresholds |
| E11 | API limits and immutable features in a bundle are declared, not observed | A wrong declaration could hide extraction or evasion risk | Limits read from the deployed service |
| E12 | Trees missed the held-out detection target (74/80, all misses inconclusive on robustness) | Undefended forests near the 0.50 bar are blocked but not proven weak | Sharper tree check, then a new held-out seed range by amendment |

## 4. Path to the held-out evaluation

1. Close E1 and E3. These need your decisions and source checks, not code.
2. Pick the reference LLM, then close E2 and E4.
3. Recalibrate on dev, amend and re-freeze.
4. Run held-out once: `modelverify zoo-eval --heldout --who <name> --clean 150 --weak 16`.
5. Report the result as measured, including misses.
