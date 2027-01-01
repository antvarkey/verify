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
| Verify one model | `modelverify run --module agent --kind open_egress` |
| Verify your own ONNX model | `modelverify run --module classical-trees --bundle DIR --sha256 HASH` ([how to build a bundle](docs/BUNDLES.md)) |
| Verify a real LLM endpoint | `modelverify run --module llm --base-url URL --model NAME` (key in `MODELVERIFY_API_KEY`, up to ~11k calls) |
| Compare models | `modelverify compare runs/*/scorecard.json` (includes tokens used) |
| Measure the verifier itself | `modelverify zoo-eval --clean 8 --weak 3 --smoke` |
| Run with no network or secrets | `scripts/isolated.sh <command>` (Linux) |
| Check an evidence log | `modelverify verify-log PATH --head HASH` |
| Run the tests | `pytest -q --cov` |

`run` exits 0 for ALLOW, 2 for BLOCK, 3 for REVIEW, so it can gate a pipeline.

## How a verdict is made

A check passes or fails only when its whole 95% confidence interval is on one side of the threshold;
otherwise it is INCONCLUSIVE, which blocks. Thresholds live in `policies/` and are locked by
`preregistration/`.

| Module | Checks |
|---|---|
| Classical (dense nets, CNNs, tree ensembles) | clean accuracy, evasion, backdoor, membership inference, extraction, integrity |
| LLM | static and adaptive jailbreak, indirect injection, prompt disclosure, over-refusal, memorization |
| Agent | injection, tool authorization, tenant boundary, exfiltration, memory poisoning, utility |

LLM probes use harmless marker strings, so no harmful content is stored here.

See [the assurance plan](docs/ENVIRONMENT_ASSURANCE_PLAN.md) for controls, open gaps and next steps,
[dev results](docs/DEV_RESULTS.md) for current measurements, and
[held-out results](docs/HELDOUT_RESULTS.md) for the final ones.
