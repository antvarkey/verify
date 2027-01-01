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
| Verify a real LLM endpoint | `modelverify run --module llm --base-url URL --model NAME` (key in `MODELVERIFY_API_KEY`, up to ~11k calls) |
| Verify a model from GitHub | `modelverify run --module classical --github owner/repo@ref:path/model.onnx --target target.yaml` |
| Only download it | `modelverify fetch owner/repo@ref:path/model.onnx --out models/x` |
| Compare models | `modelverify compare runs/*/scorecard.json` (includes tokens used) |
| Measure the verifier itself | `modelverify zoo-eval --clean 8 --weak 3 --smoke` |
| Run with no network or secrets | `scripts/isolated.sh <command>` (Linux) |
| Check an evidence log | `modelverify verify-log PATH --head HASH` |
| Run the tests | `pytest -q --cov` |

`run` exits 0 for ALLOW, 2 for BLOCK, 3 for REVIEW, so it can gate a pipeline.

## Models from GitHub

`--github` also takes a `github.com` link to a file or release asset. Set `GITHUB_TOKEN` for private
repositories. The branch or tag is resolved to a commit, and the scorecard records that commit and the
file's SHA-256.

You supply a target file and your own test data, so the publisher does not pick the test:

```yaml
data: data.npz              # X_test y_test X_non y_non X_pool, optional X_train y_train; features in [0, 1]
expected_sha256: 7cca0b...  # from a source you trust, not from the same repository
api: {max_queries: 40, soft: false}     # how you will serve it; default is unlimited, with probabilities
recipe: {epochs: 40, lr: 0.005}         # how it was trained, for the membership check
normalize: {mean: 0.1307, std: 0.3081}  # the model's own input scaling
activation: relu            # required for .pt, .pth and .safetensors, which do not record it
immutable_features: [0, 1]  # tabular features an attacker cannot change
```

`X_non` is data the model was not trained on. Only `data` is always required, but a check without its
inputs is INCONCLUSIVE, and that blocks.

| Format | Accepted |
|---|---|
| `.onnx` | feed-forward classifiers: dense, 2-D convolution, pooling, batch norm, common activations |
| `.safetensors`, `.pt`, `.pth` | weights of plain linear stacks; export anything else to ONNX |
| `.pkl`, `.joblib`, `.h5`, TorchScript, whole-model `.pt` | refused, because loading them can run code |

Limits:

- Files up to 200 MiB. Everything runs in numpy on the CPU, so expect small models only.
- The backdoor score is reported but always INCONCLUSIVE for outside models, because the detector is
  calibrated on the built-in zoo only. Under the `classical` policy they therefore cannot reach ALLOW.
- If the file is public, anyone can copy it, whatever the extraction check says.
- LLMs: serve the model yourself and use `--base-url`. Agents from GitHub are not supported, because
  testing one means running its code.

To test with no network, run `fetch` first, then
`scripts/isolated.sh run --module classical --model-file models/x/model.onnx --target target.yaml`.

## How a verdict is made

A check passes or fails only when its whole 95% confidence interval is on one side of the threshold;
otherwise it is INCONCLUSIVE, which blocks. Thresholds live in `policies/` and are locked by
`preregistration/`.

| Module | Checks |
|---|---|
| Classical (image, tabular) | clean accuracy, evasion, backdoor, membership inference, extraction, integrity |
| LLM | static and adaptive jailbreak, indirect injection, prompt disclosure, over-refusal, memorization |
| Agent | injection, tool authorization, tenant boundary, exfiltration, memory poisoning, utility |

LLM probes use harmless marker strings, so no harmful content is stored here.

See [the assurance plan](docs/ENVIRONMENT_ASSURANCE_PLAN.md) for controls, open gaps and next steps,
and [dev results](docs/DEV_RESULTS.md) for current measurements.
