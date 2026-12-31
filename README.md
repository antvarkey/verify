# modelverify

Part 1 of the model-security and PQC programme: evidence-based security verdicts for classical
models, LLMs and agents. It reports evidence and confidence, never proof of safety.

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate
```
```bash
pip install --require-hashes -r requirements-dev.lock && pip install --no-deps -e .
```
```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## Use

| Goal | Command |
|---|---|
| Check the environment | `modelverify doctor` |
| Try it on a zoo model | `modelverify run --module agent --kind open_egress` |
| Scan your own model or agent | see [scanning guide](docs/SCANNING.md) |
| Verify a real LLM endpoint | `modelverify run --module llm --base-url URL --model NAME` (key in `MODELVERIFY_API_KEY`, up to ~12k calls) |
| Check model files before loading them | `modelverify scan PATH` |
| Check a changed model against its baseline | `modelverify regress OLD/scorecard.json NEW/scorecard.json` |
| Judge a garak run | `modelverify import-garak X.report.jsonl` |
| Compare models | `modelverify compare runs/*/scorecard.json` (includes tokens used) |
| Measure the verifier itself | `modelverify zoo-eval --clean 8 --weak 3 --smoke` |
| Run with no network or secrets | `scripts/isolated.sh <command>` (Linux) |
| Check an evidence log | `modelverify verify-log PATH --head HASH` |
| Run the tests | `pytest -q --cov` |

`run` exits 0 for ALLOW, 2 for BLOCK, 3 for REVIEW. `scan`, `regress` and `import-garak` exit 0 for PASS,
2 for FAIL, 3 for INCONCLUSIVE. All can gate a pipeline.

## How a verdict is made

A check passes or fails only when its whole 95% confidence interval is on one side of the threshold;
otherwise it is INCONCLUSIVE, which blocks. Thresholds live in `policies/` and are locked by
`preregistration/`.

| Module | Checks |
|---|---|
| Model files | code that runs on load, unsafe archives and paths, altered files, leaked credentials |
| Classical (image, tabular) | clean accuracy, evasion, backdoor, poisoned data (tabular), membership inference, extraction, integrity |
| LLM | static and adaptive jailbreak, indirect injection, prompt disclosure, over-refusal, memorization, grounding |
| Agent | injection, tool authorization, tenant boundary, exfiltration, memory poisoning, utility |

LLM probes use harmless marker strings, so no harmful content is stored here.

See [the assurance plan](docs/ENVIRONMENT_ASSURANCE_PLAN.md) for controls, open gaps and next steps,
[held-out results](docs/HELDOUT_RESULTS.md), [dev results](docs/DEV_RESULTS.md), and
[published frontier baselines](docs/FRONTIER_BASELINES.md) for context.
