# Verifying your own model

A **bundle** is a directory with three files. Nothing in it is executed.

| File | Contents |
|---|---|
| `model.onnx` | A single ONNX file with its weights inside |
| `data.npz` | `X_train`, `y_train`, `X_non`, `y_non`, `X_test`, `y_test`, `X_pool`, optional `mutable` |
| `bundle.yaml` | Settings, below |

```bash
modelverify run --module classical-trees --bundle path/to/bundle --sha256 TRUSTED_HASH
```

Take the hash from the training job, not from the bundle: whoever can swap the model could also edit a
hash stored beside it.

| Model | `--module` |
|---|---|
| Convolutional net, image input | `classical-cnn` |
| Dense net, tabular input | `classical-tabular` |
| Random forest, extra trees, boosted trees | `classical-trees` |

## bundle.yaml

```yaml
model: model.onnx
data: data.npz
api: {max_queries: 40, soft: false}  # what outsiders can do; null = no limit, soft = returns probabilities
recipe:                              # neural net: how it was trained
  {epochs: 30, lr: 0.005, batch: 64, l2: 0.001, adv_eps: 0.12}
```

For trees, the recipe names an estimator: `random_forest`, `extra_trees`, `gradient_boosting`,
`hist_gradient_boosting`, `xgboost` or `lightgbm`. The last two need `pip install -e ".[boosting]"`:

```yaml
recipe: {estimator: random_forest, params: {n_estimators: 40, max_depth: 5}, noise_copies: 10, noise_eps: 0.12}
```

### XGBoost and LightGBM

Export with `onnxmltools` (`convert_xgboost`, `convert_lightgbm`). Tested with XGBoost 3.5, LightGBM 4.7 and
onnxmltools 1.17, for 2 and 4 classes, including DART, LightGBM random-forest mode and one-vs-all.

Default settings are expected to BLOCK: about 35% of inputs could be proven robust, against the 50% bar.
This hardened XGBoost recipe was allowed:

```yaml
recipe:
  estimator: xgboost
  params: {max_depth: 2, n_estimators: 30, learning_rate: 0.1, subsample: 0.5, colsample_bytree: 0.3}
  noise_copies: 10
  noise_eps: 0.12
```

For LightGBM, the same settings with `subsample_freq: 1` and `noise_eps: 0.18` were allowed on both data splits
tried. Missing values (NaN) and categorical
splits are refused.

## Data rules

- Scale every feature to span 0 to 1. The attack size is a fraction of that range, so unscaled data would
  make the robustness check meaningless and is refused.
- `X_non` is data the model never saw, from the same source and about the same size as `X_train`.
- `X_test` needs about 400 rows, or 3,000 for trees, where the pass margin is thinner.
- `X_pool` is unlabelled data an attacker could query with, at least 500 distinct rows.
- `mutable` is 1 for features an attacker can change and 0 for the rest. It is taken on trust.

## What blocks a model

| Missing or wrong | Result |
|---|---|
| No `recipe`, or the model memorises more than its recipe explains | Privacy INCONCLUSIVE, so BLOCK |
| No `api` | Extraction INCONCLUSIVE, so BLOCK |
| No `--sha256` | Integrity INCONCLUSIVE, so BLOCK |
| Unsupported or ambiguous ONNX | Refused before any check runs |

Supported network operators: Conv (2-D), Gemm, MatMul, Add, Sub, Mul, Div, BatchNormalization, Relu,
LeakyRelu, Sigmoid, Tanh, Clip, MaxPool, AveragePool, GlobalAveragePool, ReduceMean, Flatten, Reshape,
Dropout, Softmax (last). Networks that keep BatchNormalization can be attacked but not retrained, so
privacy stays INCONCLUSIVE; PyTorch normally folds it away on export.

## How each family is judged

- **Networks** get exact gradients, so the same attacks run as for the built-in MLP.
- **Trees** have no gradients, and a weak attack could pass for robustness. A PASS therefore needs a proof
  that no input within the attack size changes the answer, and a FAIL needs a successful attack. Samples that
  neither settles go to an exact search, until the rest cannot change the verdict. Tree backdoors are **not assessed**, and the scorecard says so.
- Checks retrain the model 16 times on one CPU core. Small models take seconds to about two minutes;
  ImageNet-scale networks are out of reach.
