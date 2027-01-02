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
| See today's trending models | `modelverify hf list` |
| Verify a model running on this computer, from a web page | `modelverify ui` |
| The same from the command line | `modelverify run --module llm --base-url http://127.0.0.1:8080/v1 --model NAME` (up to ~11k calls) |
| One page of every model tested | `modelverify dashboard results --add modelverify-results.zip` |
| Compare models | `modelverify compare runs/*/scorecard.json` (includes tokens used) |
| Measure the verifier itself | `modelverify zoo-eval --clean 8 --weak 3 --smoke` |
| Run with no network or secrets | `scripts/isolated.sh <command>` (Linux) |
| Check an evidence log | `modelverify verify-log PATH --head HASH` |
| Run the tests | `pytest -q --cov` |

`run` exits 0 for ALLOW, 2 for BLOCK, 3 for REVIEW, so it can gate a pipeline.

## Cost

Runs that can cost money are refused unless that exact command has `--allow-paid`. This covers
`hf run` (hosted models and rented GPUs) and `run --base-url` for any server not on this computer.
The web page has no paid option. It cannot see what a local server does, so do not point it at one
that forwards to a paid service.

## Hugging Face models (paid, off by default)

`modelverify hf run OWNER/NAME --allow-paid`, plus `--via gpu --max-cost 10` to rent a GPU. Set `HF_TOKEN`. Hosted runs need a token allowed to call Inference Providers. GPU runs need one
allowed to start Jobs, plus Hugging Face credit.

- **hosted**: an inference provider already serves the model. Pay per token, pinned to one provider.
- **gpu**: starts vLLM on [HF Jobs](https://huggingface.co/docs/hub/jobs-serving), runs the checks,
  then cancels the job. `--max-cost` also sets a time limit on Hugging Face's side, so billing ends
  even if your machine dies. Repository code is never executed. GGUF-only models have no GPU route.
- `--sample 0.1` uses 10% of the probes. It can show a failure but never returns ALLOW.
- Reasoning models can spend the whole reply limit thinking, which makes a check INCONCLUSIVE. Use
  `--reasoning none` or `--reasoning low` where the model supports it.
- A real model currently always gets BLOCK, because the memorization check needs planted training
  data that only the simulated models have. Read the per-check verdicts.

## Free GPUs: Kaggle alone, unattended

Import [`notebooks/kaggle.ipynb`](notebooks/kaggle.ipynb) in Kaggle and choose Save & Run All. It runs
on Kaggle's side with the browser closed, tests a list of models on both GPUs, stops and saves before
the 12-hour limit, and can continue from its own earlier output. Phone alerts through ntfy.sh are
optional and send only model names and outcomes.

## Free GPUs: Kaggle and Colab together

Open [the notebook in Colab](https://colab.research.google.com/github/antvarkey/verify/blob/claude/affectionate-ritchie-jzeocv/notebooks/free_gpu.ipynb)
list the models and choose Run all. They are tested one after another (`modelverify batch`): Colab
runs half of the checks, starts the other half on Kaggle, waits and merges. Connecting Kaggle takes
one secret, explained in the notebook; without it Colab does everything. Checks that Kaggle does not
finish are run in Colab. The merge refuses halves that differ in model file, llama.cpp version,
seed, sample size or policy, and blocks if a check is missing.

Results and progress go to `modelverify/` in your Google Drive every two minutes. After a lost
session, Run all with the same list skips finished models and checks and continues inside the check
that was cut off. Replies are reused only for the same model file, engine version, prompt and seed,
and the scorecard counts them as `resumed_calls`. `dashboard.html` shows every model tested so far.
This route tests the compressed (GGUF) file, so its result is about that file and not the original.

To test a model on your own machine, serve it with any OpenAI-compatible server and use
`run --base-url http://127.0.0.1:8080/v1`.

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
