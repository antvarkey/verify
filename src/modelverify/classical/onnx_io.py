"""Import ONNX classifiers without running any of their code. The file is parsed as data and mapped
onto `Graph` (neural nets) or `TreeEnsemble`; anything not understood exactly is refused, and the
result must agree with ONNX's own reference evaluator before it is used."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .graph import OPS, Graph, Node
from .model import Array
from .trees import Tree, TreeEnsemble

MAX_BYTES = 500_000_000
Model = Graph | TreeEnsemble


class UnsupportedModel(ValueError):
    pass


# Attributes each operator may carry. Anything else is refused rather than ignored.
_ATTRS: dict[str, set[str]] = {
    "Conv": {"group", "strides", "pads", "dilations", "kernel_shape", "auto_pad"},
    "MaxPool": {"strides", "pads", "dilations", "kernel_shape", "auto_pad", "ceil_mode", "storage_order"},
    "AveragePool": {"strides", "pads", "dilations", "kernel_shape", "auto_pad", "ceil_mode",
                    "count_include_pad"},
    "BatchNormalization": {"epsilon", "momentum", "training_mode", "spatial"},
    "Gemm": {"alpha", "beta", "transA", "transB"}, "LeakyRelu": {"alpha"}, "Flatten": {"axis"},
    "Reshape": {"allowzero"}, "Softmax": {"axis"}, "ReduceMean": {"axes", "keepdims", "noop_with_empty_axes"},
}
KNOWN = {*OPS, "Constant", "Identity", "Dropout", "Softmax", "Flatten", "ReduceMean"}


def _attrs(node: Any) -> dict[str, Any]:
    import onnx  # noqa: PLC0415

    out = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    out = {k: v.decode() if isinstance(v, bytes) else v for k, v in out.items()}
    if node.domain in {"", "ai.onnx"} and node.op_type != "Constant" and (
            extra := set(out) - _ATTRS.get(node.op_type, set())):
        raise UnsupportedModel(f"{node.op_type}: unsupported attributes {sorted(extra)}")
    return out


def _parse(raw: bytes) -> Any:
    import onnx  # noqa: PLC0415

    if len(raw) > MAX_BYTES:
        raise UnsupportedModel("model file is too large")
    try:
        m = onnx.load_model_from_string(raw)
    except Exception as e:
        raise UnsupportedModel(f"not a readable ONNX file: {type(e).__name__}") from None
    for t in m.graph.initializer:  # external data would read other files from disk
        if t.data_location == onnx.TensorProto.EXTERNAL or t.external_data:
            raise UnsupportedModel("weights stored outside the .onnx file are not accepted")
    for n in m.graph.node:
        for a in n.attribute:
            if a.t.external_data or a.HasField("g") or a.graphs:
                raise UnsupportedModel(f"{n.op_type}: external data and subgraphs are not accepted")
    if m.functions or m.graph.sparse_initializer:
        raise UnsupportedModel("custom functions and sparse weights are not accepted")
    if bad := sorted({n.domain for n in m.graph.node} - {"", "ai.onnx", "ai.onnx.ml"}):
        raise UnsupportedModel(f"custom operator domains are not accepted: {bad}")
    try:
        onnx.checker.check_model(m)
    except onnx.checker.ValidationError as e:
        raise UnsupportedModel(f"invalid ONNX file: {str(e).splitlines()[0]}") from None
    return m


def _input(m: Any) -> tuple[str, tuple[int, ...]]:
    init = {t.name for t in m.graph.initializer}
    ins = [i for i in m.graph.input if i.name not in init]
    if len(ins) != 1:
        raise UnsupportedModel(f"expected one input, found {len(ins)}")
    dims = [d.dim_value for d in ins[0].type.tensor_type.shape.dim]
    if len(dims) < 2 or any(d < 1 for d in dims[1:]):
        raise UnsupportedModel(f"input shape after the batch must be fixed, got {dims}")
    return ins[0].name, tuple(dims[1:])


def _spatial(op: str, a: dict[str, Any]) -> dict[str, Any]:
    if a.pop("auto_pad", "NOTSET") not in {"NOTSET", "VALID"}:
        raise UnsupportedModel(f"{op}: auto_pad is not supported, export explicit pads")
    if a.pop("ceil_mode", 0) or a.pop("storage_order", 0):
        raise UnsupportedModel(f"{op}: ceil_mode and storage_order are not supported")
    if any(len(a.get(k, (0, 0))) != 2 for k in ("strides", "dilations", "kernel_shape")):
        raise UnsupportedModel(f"{op}: only 2-D images are supported")
    return a


def _neural(m: Any) -> tuple[Graph, bool]:
    from onnx import numpy_helper  # noqa: PLC0415

    inp, shape = _input(m)
    const = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    alias, nodes, train = {inp: "x"}, [], []
    trainable_out: set[str] = set()  # MatMul outputs: a constant added to one is its bias
    g_out, softmaxed = m.graph.output[0].name, False
    if len(m.graph.output) != 1:
        raise UnsupportedModel("a neural classifier must have exactly one output")
    for n in m.graph.node:
        op = n.op_type
        if op not in KNOWN:
            raise UnsupportedModel(f"unsupported operator {op}")
        a = _attrs(n)
        if n.domain == "ai.onnx.ml" or softmaxed:
            raise UnsupportedModel(f"{op}: unsupported here")
        if op == "Constant":
            if set(a) != {"value"}:
                raise UnsupportedModel("Constant: only tensor values are supported")
            const[n.output[0]] = numpy_helper.to_array(a["value"])
            continue
        if len([o for o in n.output if o]) != 1 and op != "Dropout":
            raise UnsupportedModel(f"{op}: extra outputs are not supported")
        ins, out = [alias.get(i, i) for i in n.input], n.output[0]

        def need(i: int, ins: list[str] = ins, op: str = op) -> Array:
            if i >= len(ins) or ins[i] not in const:
                raise UnsupportedModel(f"{op}: input {i} must be a constant")
            return np.asarray(const[ins[i]])

        if op in {"Identity", "Dropout"}:
            if op == "Dropout" and len(ins) > 2 and bool(need(2)):
                raise UnsupportedModel("Dropout: training mode is not supported")
            alias[out] = ins[0]
            if ins[0] in const:
                const[out] = const[ins[0]]
            continue
        if op == "Softmax":
            if a.get("axis", -1) not in {-1, 1}:
                raise UnsupportedModel("Softmax must be over the classes")
            alias[out], softmaxed = ins[0], True  # attack the logits: saturation hides gradients
            continue
        if op == "Flatten":
            if a.get("axis", 1) != 1:
                raise UnsupportedModel("Flatten must keep the batch axis")
            op, a, ins = "Reshape", {"tail": (-1,)}, ins[:1]
        elif op == "Reshape":
            t = [int(v) for v in need(1)]
            if len(t) < 2 or t[0] not in {-1, 0, 1} or 0 in t[1:] or (t[0] == 0 and a.get("allowzero")):
                raise UnsupportedModel(f"Reshape: cannot keep the batch axis with shape {t}")
            op, a, ins = "Reshape", {"tail": tuple(t[1:])}, ins[:1]
        elif op == "ReduceMean":
            axes = a.get("axes") or (need(1).tolist() if len(ins) > 1 else None)
            if sorted(axes or []) not in ([2, 3], [-2, -1]):
                raise UnsupportedModel("ReduceMean is supported over image height and width only")
            keep = a.get("keepdims", 1)
            nodes.append(Node("GlobalAveragePool", ins[:1], out if keep else out + "/gap"))
            if not keep:
                nodes.append(Node("Reshape", [out + "/gap"], out, {"tail": (-1,)}))
            continue
        elif op == "Clip":
            lo, hi = (float(need(i)) if i < len(ins) and ins[i] else s * np.inf
                      for i, s in ((1, -1), (2, 1)))
            a, ins = {"min": lo, "max": hi}, ins[:1]
        elif op in {"Conv", "MaxPool", "AveragePool"}:
            a = _spatial(op, a)
            if op == "Conv" and need(1).ndim != 4:
                raise UnsupportedModel("Conv: only 2-D images are supported")
        elif op == "BatchNormalization" and (a.get("training_mode") or not a.get("spatial", 1)):
            raise UnsupportedModel("BatchNormalization: export the model in inference mode")
        elif op == "Gemm" and a.get("transA"):
            raise UnsupportedModel("Gemm: transA is not supported")
        ins = [i for i in ins if i]
        if op in {"Conv", "Gemm", "MatMul"}:
            train += [i for i in ins[1:] if i in const]
            if op == "MatMul":
                trainable_out.add(out)
        elif op == "Add" and trainable_out & set(ins):
            train += [i for i in ins if i in const]
        nodes.append(Node(op, ins, out, a))
    if not nodes or alias.get(g_out, g_out) != nodes[-1].output:
        raise UnsupportedModel("the output must come from the last operator")
    used = {i for n in nodes for i in n.inputs}
    params = {}
    for k in used & set(const):
        if not np.issubdtype(const[k].dtype, np.floating):
            raise UnsupportedModel(f"constant {k!r} is not floating point (quantised models are not supported)")
        params[k] = const[k]
    try:
        return Graph(nodes, params, shape, tuple(dict.fromkeys(train))), softmaxed
    except (ValueError, KeyError) as e:
        raise UnsupportedModel(f"cannot evaluate the network: {e}") from None


def _check_wrapper(m: Any, ens: Any, n_cls: int) -> None:
    """Exporters wrap the ensemble in renames, a label cast and a relabelling. Follow each name and
    accept only steps that cannot change a score."""
    from onnx import numpy_helper  # noqa: PLC0415

    ones = {t.name for t in m.graph.initializer if (numpy_helper.to_array(t) == 1).all()}
    labels, scores = {ens.output[0]}, {ens.output[1]}
    for n in m.graph.node:
        op, src = n.op_type, n.input[0] if n.input else ""
        if n == ens:
            continue
        if op == "Identity" and src in labels | scores:
            (labels if src in labels else scores).add(n.output[0])
        elif op == "Cast" and src in labels:
            labels.add(n.output[0])
        elif op == "Mul" and src in scores and n.input[1] in ones:  # LightGBM multiplies by 1
            scores.add(n.output[0])
        elif op != "ZipMap" or src not in scores or (
                list(_attrs(n).get("classlabels_int64s", [])) != list(range(n_cls))):
            raise UnsupportedModel(f"{op} around the tree ensemble could change its output")


def _trees(m: Any) -> TreeEnsemble:
    _, shape = _input(m)
    ens = [n for n in m.graph.node if n.op_type == "TreeEnsembleClassifier"]
    if len(ens) != 1:
        raise UnsupportedModel(f"expected a single TreeEnsembleClassifier, found {len(ens)}")
    first = m.graph.input[0].name
    if ens[0].input[0] != first or len(shape) != 1:
        raise UnsupportedModel("the tree ensemble must read the model input directly")
    a = _attrs(ens[0])
    if odd := [k for k in a if k.endswith("_as_tensor") or k == "classlabels_strings"]:
        raise UnsupportedModel(f"unsupported tree attributes: {odd}")
    n_cls = len(a["classlabels_int64s"])
    if list(a["classlabels_int64s"]) != list(range(n_cls)) or n_cls < 2:
        raise UnsupportedModel("class labels must be 0..n-1")
    _check_wrapper(m, ens[0], n_cls)
    post = a.get("post_transform", "NONE")
    single = n_cls == 2 and len(set(a["class_ids"])) == 1  # one score for the positive class
    if post not in {"NONE", "SOFTMAX", "LOGISTIC"} or (post == "SOFTMAX" and single):
        raise UnsupportedModel(f"post_transform {post} with these class ids is not supported")
    if single and (a["class_ids"][0] != 0 or (min(a["class_weights"]) < 0) == (post == "NONE")):
        # runtimes disagree on these, or return a label that contradicts their own scores
        raise UnsupportedModel("ambiguous binary scores: class id must be 0, with weights of one "
                               "sign only for vote shares and of both signs for LOGISTIC")
    base = np.array(a.get("base_values") or [0.0] * (1 if single else n_cls), float)
    if len(base) != (1 if single else n_cls):
        raise UnsupportedModel("unexpected number of base_values")
    ids = np.array(a["nodes_treeids"])
    node_ids, modes = np.array(a["nodes_nodeids"]), np.array(a["nodes_modes"]).astype(str)
    if bad := set(modes) - {"BRANCH_LEQ", "BRANCH_LT", "LEAF"}:
        raise UnsupportedModel(f"unsupported branch modes: {sorted(bad)}")
    feat, thr = np.array(a["nodes_featureids"]), np.array(a["nodes_values"], np.float32)
    # x < t is the same as x <= (the float just below t)
    thr = np.where(modes == "BRANCH_LT", np.nextafter(thr, np.float32(-np.inf)), thr)
    if feat.min() < 0 or feat[modes != "LEAF"].max(initial=0) >= shape[0]:
        raise UnsupportedModel("tree uses a feature the input does not have")
    yes, no = np.array(a["nodes_truenodeids"]), np.array(a["nodes_falsenodeids"])
    ct, cn = np.array(a["class_treeids"]), np.array(a["class_nodeids"])
    ci, cw = np.array(a["class_ids"]), np.array(a["class_weights"], float)
    trees = []
    for t in dict.fromkeys(ids.tolist()):
        w = np.flatnonzero(ids == t)
        pos = {int(k): i for i, k in enumerate(node_ids[w])}
        if len(pos) != len(w) or pos.get(0) != 0:
            raise UnsupportedModel("tree nodes must be unique and start at the root")
        leaf, val = modes[w] == "LEAF", np.zeros((len(w), n_cls))
        try:
            left = np.array([0 if lf else pos[int(k)] for k, lf in zip(yes[w], leaf, strict=True)])
            right = np.array([0 if lf else pos[int(k)] for k, lf in zip(no[w], leaf, strict=True)])
            for k in np.flatnonzero(ct == t):
                val[pos[int(cn[k])], 1 if single else ci[k]] += cw[k]
        except (KeyError, IndexError):
            raise UnsupportedModel("tree refers to a node or class that does not exist") from None
        if val[~leaf].any():
            raise UnsupportedModel("weights on inner tree nodes are not supported")
        if single and post == "NONE":
            val[:, 0] = -val[:, 1]
        trees.append(Tree(np.where(leaf, -1, feat[w]), thr[w], left, right, val))
    if single:
        base = np.array([1 - base[0], base[0]] if post == "NONE" else [0.0, base[0]])
    try:
        link = "none" if post == "NONE" else "softmax" if single or post == "SOFTMAX" else "logistic"
        return TreeEnsemble(trees, base, shape[0], link)
    except ValueError as e:
        raise UnsupportedModel(str(e)) from None


def _cross_check(m: Any, model: Model, softmaxed: bool, X: Array) -> None:
    import onnx  # noqa: PLC0415
    from onnx.reference import ReferenceEvaluator  # noqa: PLC0415

    name, shape = _input(m)
    if isinstance(model, TreeEnsemble):  # evaluate the ensemble alone: ZipMap only relabels its scores
        node = next(n for n in m.graph.node if n.op_type == "TreeEnsembleClassifier")
        out = onnx.helper.make_tensor_value_info(node.output[1], onnx.TensorProto.FLOAT, None)
        g = onnx.helper.make_graph([node], "trees", [m.graph.input[0]], [out])
        m = onnx.helper.make_model(g, opset_imports=m.opset_import, ir_version=m.ir_version)
    ref = ReferenceEvaluator(m)
    if isinstance(model, TreeEnsemble):
        mine = model.scores(X)
    else:
        mine = model.predict_proba(X) if softmaxed else model.logits(X)
    for x, want in zip(X, mine, strict=True):
        got: Any = ref.run(None, {name: x.astype(np.float32).reshape(1, *shape)})
        have = np.asarray(got[0], float).reshape(-1)
        if have.shape != want.shape or not np.allclose(have, want, atol=1e-3, rtol=1e-3):
            raise UnsupportedModel("imported model disagrees with the ONNX reference evaluator")


def load(raw: bytes, X_probe: Array) -> Model:
    """Parse model bytes; `X_probe` (flat rows of real inputs) is used to validate the import."""
    m = _parse(raw)
    softmaxed = False
    model: Model
    if any(n.domain == "ai.onnx.ml" for n in m.graph.node):
        model = _trees(m)
    else:
        model, softmaxed = _neural(m)
    d = model.d_in if isinstance(model, TreeEnsemble) else math.prod(model.shape)
    if X_probe.shape[1] != d:
        raise UnsupportedModel(f"model expects {d} features, data has {X_probe.shape[1]}")
    _cross_check(m, model, softmaxed, X_probe)
    return model


def dump(model: Model) -> bytes:
    """Write a model back to ONNX. Used for example bundles and round-trip tests."""
    from onnx import TensorProto, helper, numpy_helper  # noqa: PLC0415

    def info(name: str, *dims: Any) -> Any:
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", *dims])

    opsets = [helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 3)]
    if isinstance(model, Graph):
        init = [numpy_helper.from_array(w.astype(np.float32), k) for k, w in model.p.items()]
        nodes = []
        for n in model.nodes:
            ins, a = list(n.inputs), dict(n.attrs)
            if n.op == "Reshape":
                init.append(numpy_helper.from_array(np.array([0, *a.pop("tail")]), n.output + "/shape"))
                ins.append(n.output + "/shape")
            elif n.op == "Clip":
                for k in ("min", "max"):
                    init.append(numpy_helper.from_array(np.float32(a.pop(k)), f"{n.output}/{k}"))
                    ins.append(f"{n.output}/{k}")
            nodes.append(helper.make_node(n.op, ins, [n.output], **a))
        g = helper.make_graph(nodes, "modelverify", [info("x", *model.shape)],
                              [info(model.nodes[-1].output, model.n_cls)], init)
    else:
        at: dict[str, Any] = {k: [] for k in (
            "nodes_treeids", "nodes_nodeids", "nodes_featureids", "nodes_values", "nodes_modes",
            "nodes_truenodeids", "nodes_falsenodeids", "class_treeids", "class_nodeids",
            "class_ids", "class_weights")}
        for i_t, tr in enumerate(model.trees):
            leaf = tr.feature < 0
            size = len(leaf)
            at["nodes_treeids"] += [i_t] * size
            at["nodes_nodeids"] += list(range(size))
            at["nodes_featureids"] += np.where(leaf, 0, tr.feature).tolist()
            at["nodes_values"] += np.where(leaf, 0, tr.threshold).tolist()
            at["nodes_modes"] += np.where(leaf, "LEAF", "BRANCH_LEQ").tolist()
            at["nodes_truenodeids"] += np.where(leaf, 0, tr.left).tolist()
            at["nodes_falsenodeids"] += np.where(leaf, 0, tr.right).tolist()
            for i in np.flatnonzero(leaf).tolist():
                at["class_treeids"] += [i_t] * model.n_cls
                at["class_nodeids"] += [i] * model.n_cls
                at["class_ids"] += list(range(model.n_cls))
                at["class_weights"] += tr.value[i].tolist()
        node = helper.make_node(
            "TreeEnsembleClassifier", ["x"], ["label", "scores"], domain="ai.onnx.ml",
            classlabels_int64s=list(range(model.n_cls)), base_values=model.base.tolist(),
            post_transform=model.link.upper(), **at)
        label = helper.make_tensor_value_info("label", TensorProto.INT64, ["batch"])
        g = helper.make_graph([node], "modelverify", [info("x", model.d_in)],
                              [label, info("scores", model.n_cls)])
    return bytes(helper.make_model(g, opset_imports=opsets, ir_version=8).SerializeToString())
