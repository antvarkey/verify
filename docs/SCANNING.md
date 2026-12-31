# Scanning your own models

Every scan writes `scorecard.md`, `scorecard.json` and a tamper-evident log to `runs/`.
Anything you do not declare is treated as missing, so it blocks instead of passing quietly.

## A classical model

Supported: dense networks (any depth, ReLU or tanh) saved as **safetensors** with PyTorch layer names
such as `0.weight`, `0.bias`. Pickle, joblib and `.pt` files are refused because loading them can run code.
Convolutional networks, tree models and ONNX are not supported yet.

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
