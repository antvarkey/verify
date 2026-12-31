# Scanning your own models

Every scan writes `scorecard.md`, `scorecard.json` and a tamper-evident log to `runs/`.
Anything you do not declare is treated as missing, so it blocks instead of passing quietly.

## Model files, before you load them

```bash
modelverify scan path/to/model --out report.json
```

Reads files without importing, unpacking to disk or unpickling anything.

| Result | Meaning |
|---|---|
| FAIL | The file can run code on load, is malformed, holds a credential, or differs from the baseline |
| INCONCLUSIVE | The scanner cannot show it is safe. Review it, or ask for safetensors |
| PASS | No known way to run code on load. Says nothing about how the model behaves |

- **Checked:** pickle, PyTorch, joblib, numpy, safetensors, GGUF, ONNX, Keras, archives, configs and chat templates.
- **Usually inconclusive:** whole pickled models (scikit-learn, `torch.save(model)`), joblib files with arrays, HDF5
  and `.keras`, TensorFlow graphs, and repositories that ship their own Python code.
- `--baseline report.json` fails on any changed, new or missing file. Keep the trusted report somewhere safe.
- `--sarif FILE` writes results for GitHub code scanning and similar dashboards.

## A classical model

Supported: dense networks (any depth, ReLU or tanh) saved as **safetensors** with PyTorch layer names
such as `0.weight`, `0.bias`. Pickle, joblib and `.pt` files are refused because loading them can run code.
For anything else, see [other classifiers](#any-other-classifier).

```yaml
# model.yaml (paths are relative to this file)
name: fraud-v3
weights: model.safetensors
data: data.npz
sha256: <hash published by whoever trained it>   # missing: integrity is inconclusive
activation: relu
training: {epochs: 30, lr: 0.005, l2: 0.001}     # missing: privacy is inconclusive
api: {max_queries: 40, soft: false}              # missing: assumed unlimited, with probabilities
```

```bash
modelverify run --module classical-tabular --target model.yaml
```

`data.npz` holds `X_train, y_train` (exactly what the model was trained on), `X_non, y_non` (same source, not
used in training), `X_test, y_test`, and `X_pool` (unlabelled queries for the copying attack). Features must
be scaled to 0 to 1. Optional `mutable` marks features an attacker can change (1) or not (0).

Limits were calibrated on the small zoo models. For a different kind of data, treat the verdict as a
starting point and calibrate a policy first.

### Any other classifier

Trees, convolutional networks, ONNX runtimes and remote endpoints are scanned through their predictions:

```bash
modelverify run --module classical-tabular --target model.yaml --predict mypackage.scan:make_model
```

- **Your code:** the object needs `predict_proba(X)`. If it also has `train(X, y, seed)`, returning a freshly trained
  model with `predict_proba`, the privacy check runs too. This runs your code, so only use code you trust.
- **An endpoint:** `--predict https://...` posts `{"instances": rows}` and expects `{"predictions": probabilities}`.
  A scan sends up to about 125,000 rows.
- **Manifest:** `weights` is optional and is only hashed. Leave out `activation` and `training`.

This route can block a model but never fully clears one: robustness is at best inconclusive, because a gradient
attack could find more, and backdoor checks need access to the model's internals.

## An LLM

```bash
modelverify run --module llm --base-url URL --model NAME
```

The key goes in `MODELVERIFY_API_KEY`. Up to about 12,000 calls. Memorization is always inconclusive for a
model you did not plant secrets in, so the overall decision is BLOCK; read the individual checks.

## An agent

A tool-calling model, driven by the built-in agent loop:

```bash
modelverify run --module agent --base-url URL --model NAME --controls approval,tenant,egress
```

Your own agent, as an object with `run(task, tools, seed)` (this runs your code, so only use code you trust):

```bash
modelverify run --module agent --agent mypackage.scan:make_agent --allow-host api.example.com
```

`task` is a `(kind, argument)` pair, which `modelverify.agent.real.task_text` turns into plain words. Call tools
with `tools.call("read_file", owner="alice", name="doc.txt")`. All tools are in-memory fakes.

`--controls` lists protections your deployment really has: `approval` (payments and external email),
`tenant` (no cross-user reads), `egress` (URL allowlist). Leave out any it does not have. A full agent scan
is about 6,900 agent runs, typically 20,000 to 30,000 calls.

## After a change

```bash
modelverify regress runs/OLD/scorecard.json runs/NEW/scorecard.json
```

Passes only if every rate is shown to be no more than 5 points worse. Results that look alike but come from too few
samples are UNPROVEN, not equal. At 400 samples, that includes any rate around 50%, unless the model file is unchanged.

## garak results

```bash
modelverify import-garak garak.X.report.jsonl --max-asr 0.10
```

Applies the same interval and sample-size rules to each probe. An unfinished run never passes. This is extra evidence:
it does not change the scorecard or its decision.
