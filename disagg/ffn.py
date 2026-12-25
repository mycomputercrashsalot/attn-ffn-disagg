"""The FFN support: mainstream decoder FFN styles, detected structurally
and verified numerically — no family lists, no attribute-name tables.

Detection walks the layer's module tree for a candidate whose weighted
children satisfy the FFN shape algebra:
    gated:  two (I, H) matrices (gate, up) + one (H, I) (down)
    dense:  one (I, H) (up) + one (H, I) (down)
H is the residual width, I the intermediate width. Any module with 2-D
weights counts as a projection (nn.Linear, FalconLinear, gpt-2's
Conv1D — transposed into Linear layout). Names are only a hint for
telling gate from up; the arbiter is a numeric check that the composed
formula reproduces the module's own forward (both gate/up orders are
tried if needed).

The activation is identified by probing the module's own activation
module on a grid and matching the curve against the registry — the
class name is irrelevant. mpt/bloom-style blocks that fold the residual
add into the ffn (forward(x, residual)) are detected from the forward
signature and handled by the bridge shims.

Extension: ffn_register_activation() adds an activation with a
few lines — an mlx forward + derivative for the worker, an optional
onnx composition for the ort worker, and a probe curve for detection.
A new FFN shape needs a branch in the workers (the spec dict returned
here is the interface); unknown shapes or unmatched activations are
refused with the reason rather than mis-computed.
"""

import numpy as np


# ── the activation registry ─────────────────────────────────────────────────
#
# name -> {"mlx": (act, act_prime) over mlx arrays,
#         "onnx": callable(nodes, z, out, tag, inits) or None,
#         "probe": callable(z) -> numpy curve for detection}
#
# mlx pair is required; onnx is optional (the ort worker refuses the
# activation with a reason when absent); probe is required for
# detection but defaults to the mlx pair evaluated through numpy.

ACTIVATIONS = {}


def ffn_register_activation(name, mlx_act, mlx_act_prime, probe=None,
                        onnx=None):
    """Add an activation. mlx_act / mlx_act_prime map one
    mlx array to another (forward and derivative); probe maps a numpy
    array to the activation curve used for detection (defaults to the
    mlx pair); onnx, when given, appends the activation's ONNX nodes
    to a graph (see ort_worker.build_ffn_graph)."""
    if probe is None:
        def probe(z):
            import mlx.core as mx
            return np.asarray(mlx_act(mx.array(z)))
    ACTIVATIONS[name] = {"mlx": (mlx_act, mlx_act_prime),
                         "onnx": onnx, "probe": probe}
    return name


def _mlx_silu(z):
    import mlx.core as mx
    return z * (1.0 / (1.0 + mx.exp(-z)))


def _mlx_silu_prime(z):
    import mlx.core as mx
    sig = 1.0 / (1.0 + mx.exp(-z))
    return sig * (1.0 + z * (1.0 - sig))


_SQRT_HALF = 0.7071067811865476
_SQRT_2_OVER_PI = 0.7978845608028654
_GELU_C = 0.044715
_INV_SQRT_2PI = 0.3989422804014327


def _mlx_gelu(z):
    import mlx.core as mx
    return 0.5 * z * (1.0 + mx.erf(z * _SQRT_HALF))


def _mlx_gelu_prime(z):
    import mlx.core as mx
    cdf = 0.5 * (1.0 + mx.erf(z * _SQRT_HALF))
    pdf = _INV_SQRT_2PI * mx.exp(-0.5 * z * z)
    return cdf + z * pdf


def _mlx_gelu_tanh(z):
    import mlx.core as mx
    t = _SQRT_2_OVER_PI * (z + _GELU_C * z * z * z)
    return 0.5 * z * (1.0 + mx.tanh(t))


def _mlx_gelu_tanh_prime(z):
    import mlx.core as mx
    t = _SQRT_2_OVER_PI * (z + _GELU_C * z * z * z)
    dt = _SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_C * z * z)
    th = mx.tanh(t)
    return 0.5 * (1.0 + th) + 0.5 * z * (1.0 - th * th) * dt


def _mlx_relu(z):
    return z * (z > 0)


def _mlx_relu_prime(z):
    return (z > 0).astype(z.dtype)


def _np_silu(z):
    return z / (1.0 + np.exp(-z))


def _np_gelu(z):
    import math
    erf = np.vectorize(math.erf)
    return 0.5 * z * (1.0 + erf(z * _SQRT_HALF))


def _np_gelu_tanh(z):
    t = _SQRT_2_OVER_PI * (z + _GELU_C * z * z * z)
    return 0.5 * z * (1.0 + np.tanh(t))


def _np_relu(z):
    return np.maximum(z, 0.0)


def _onnx_silu(nodes, z, out, tag, inits):
    from onnx import helper
    nodes.append(helper.make_node("Sigmoid", [z], [f"sig_{tag}"]))
    nodes.append(helper.make_node("Mul", [z, f"sig_{tag}"], [out]))


def _onnx_gelu(nodes, z, out, tag, inits):
    from onnx import TensorProto, helper
    import numpy as _np

    def const(name, value):
        inits.append(helper.make_tensor(
            name, TensorProto.FLOAT, [],
            _np.array(value, dtype=np.float32).tobytes(), raw=True))
    for n, v in (("half", 0.5), ("one", 1.0),
                 ("sqrt_half", _SQRT_HALF)):
        if n not in [i.name for i in inits]:
            const(n, v)
    nodes.append(helper.make_node("Mul", [z, "sqrt_half"], [f"e1_{tag}"]))
    nodes.append(helper.make_node("Erf", [f"e1_{tag}"], [f"e2_{tag}"]))
    nodes.append(helper.make_node("Add", [f"e2_{tag}", "one"], [f"e3_{tag}"]))
    nodes.append(helper.make_node("Mul", [z, "half"], [f"e4_{tag}"]))
    nodes.append(helper.make_node("Mul", [f"e4_{tag}", f"e3_{tag}"], [out]))


def _onnx_gelu_tanh(nodes, z, out, tag, inits):
    from onnx import TensorProto, helper
    import numpy as _np

    def const(name, value):
        inits.append(helper.make_tensor(
            name, TensorProto.FLOAT, [],
            _np.array(value, dtype=np.float32).tobytes(), raw=True))
    for n, v in (("half", 0.5), ("one", 1.0), ("K", _SQRT_2_OVER_PI),
                 ("C", _GELU_C)):
        if n not in [i.name for i in inits]:
            const(n, v)
    nodes.append(helper.make_node("Mul", [z, z], [f"t1_{tag}"]))
    nodes.append(helper.make_node("Mul", [f"t1_{tag}", z], [f"t2_{tag}"]))
    nodes.append(helper.make_node("Mul", [f"t2_{tag}", "C"], [f"t3_{tag}"]))
    nodes.append(helper.make_node("Add", [z, f"t3_{tag}"], [f"t4_{tag}"]))
    nodes.append(helper.make_node("Mul", [f"t4_{tag}", "K"], [f"t5_{tag}"]))
    nodes.append(helper.make_node("Tanh", [f"t5_{tag}"], [f"t6_{tag}"]))
    nodes.append(helper.make_node("Add", [f"t6_{tag}", "one"], [f"t7_{tag}"]))
    nodes.append(helper.make_node("Mul", [z, "half"], [f"t8_{tag}"]))
    nodes.append(helper.make_node("Mul", [f"t8_{tag}", f"t7_{tag}"], [out]))


def _onnx_relu(nodes, z, out, tag, inits):
    from onnx import helper
    nodes.append(helper.make_node("Relu", [z], [out]))


ffn_register_activation("silu", _mlx_silu, _mlx_silu_prime,
                    probe=_np_silu, onnx=_onnx_silu)
ffn_register_activation("gelu", _mlx_gelu, _mlx_gelu_prime,
                    probe=_np_gelu, onnx=_onnx_gelu)
ffn_register_activation("gelu_tanh", _mlx_gelu_tanh, _mlx_gelu_tanh_prime,
                    probe=_np_gelu_tanh, onnx=_onnx_gelu_tanh)
ffn_register_activation("relu", _mlx_relu, _mlx_relu_prime,
                    probe=_np_relu, onnx=_onnx_relu)

# detection grid: spans the nonlinear region of every mainstream
# activation; matched to each registry probe curve
_PROBE_GRID = np.array([[-4.0, -2.0, -0.5, 0.0, 0.5, 2.0, 4.0]])


def identify_activation(act_modules):
    """-> (registry name, module) of the activation, by curve matching
    over the parameterless children (the class name is irrelevant —
    dropout matches no curve and is skipped). None when nothing
    matches."""
    import torch
    for act_module in act_modules:
        with torch.no_grad():
            z = torch.tensor(_PROBE_GRID)
            try:
                got = act_module(z).numpy().reshape(-1)
            except Exception:
                continue
        best, best_d = None, 1e9
        for name, entry in ACTIVATIONS.items():
            want = np.asarray(entry["probe"](_PROBE_GRID)).reshape(-1)
            d = float(np.abs(got - want).max())
            if d < best_d:
                best, best_d = name, d
        if best_d < 1e-5:
            return best, act_module
    return None


# ── structural detection ────────────────────────────────────────────────────

def is_conv1d(module) -> bool:
    """transformers' Conv1D (gpt-2): weight is (in, out), Linear layout
    is (out, in)."""
    return type(module).__name__ == "Conv1D"


def linear_weight_np(module):
    """Weight as float32 numpy in Linear layout (out, in); Conv1D
    stored transposed."""
    w = module.weight.detach().cpu().numpy().astype(np.float32)
    if is_conv1d(module):
        w = w.T
    return np.ascontiguousarray(w)


def _proj_shape(mod):
    """(out, in) of a weighted child, Conv1D transposed; None when the
    child is not a 2-D projection."""
    w = getattr(mod, "weight", None)
    if w is None or w.dim() != 2:
        return None
    if is_conv1d(mod):
        return (w.shape[1], w.shape[0])  # Conv1D stores (in, out)
    return (w.shape[0], w.shape[1])


def _act_children(mod):
    """Parameterless callable children — the activation lives among
    these (so does dropout; curve identification tells them apart)."""
    return [child for _, child in mod.named_children()
            if sum(1 for _ in child.parameters()) == 0 and callable(child)]


def _residual_arg(mod):
    """mpt/bloom convention: forward(x, residual) folds the residual
    add into the FFN."""
    import inspect
    try:
        params = list(inspect.signature(mod.forward).parameters)
        return len(params) >= 2 and params[1] == "residual"
    except (TypeError, ValueError):
        return False


def load_extra(path: str):
    """Load a user file (from --extra): a python file that
    calls ffn_register_activation(...) to add activations before the
    checkpoint is loaded and detected."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("extra_ffn", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _layer_candidates(layer):
    """Direct children of the layer that could be the FFN (the FFN
    lives one attribute deep in every mainstream family; the returned
    attr must be settable on the layer to bridge it)."""
    return [(child, name) for name, child in layer.named_children()]


def _classify(mod):
    """Every shape-algebra reading of one candidate module: each
    non-square projection anchors a reading as the down, with the
    transposed-shape projections as its up(/gate). The algebra is
    symmetric — the reversed anchoring also validates — so detection
    returns ALL readings and the numeric verification picks the one
    that reproduces the module's own forward.
    -> {"readings": [...], "act_modules": [...]} or None."""
    weighted = [(n, c) for n, c in mod.named_children()
                if _proj_shape(c) is not None]
    if len(weighted) < 2:
        return None
    acts = _act_children(mod)
    if not acts:
        return None  # attention and norms never have one
    shapes = {n: _proj_shape(c) for n, c in weighted}
    readings = []
    for dname, (dh, di) in shapes.items():
        if dh == di:
            continue
        ups = [n for n, s in shapes.items()
               if n != dname and s == (di, dh)]
        if len(ups) >= 2:
            readings.append({"shape": "gated", "down": dname,
                             "ups": ups})
        elif len(ups) == 1:
            readings.append({"shape": "dense", "down": dname,
                             "ups": ups})
    if not readings:
        return None
    return {"readings": readings, "act_modules": acts}


def _gate_hint(names):
    """Prefer a name containing 'gate'; else definition order (HF
    modules define gate before up)."""
    for n in names:
        if "gate" in n.lower():
            return n, [m for m in names if m != n]
    return names[0], names[1:]


def _compose_torch(mod, spec, x):
    """The FFN formula in torch, from the module's own weights — the
    verification reference."""
    import torch

    def w(name):
        m = getattr(mod, name)
        w = m.weight
        if is_conv1d(m):
            w = w.T
        return w

    def b(name):
        m = getattr(mod, name)
        if getattr(m, "bias", None) is None:
            return None
        return m.bias

    u = x @ w(spec["up"]).T
    if b(spec["up"]) is not None:
        u = u + b(spec["up"])
    if spec["shape"] == "gated":
        g = x @ w(spec["gate"]).T
        if b(spec["gate"]) is not None:
            g = g + b(spec["gate"])
        h = spec["act_module"](g) * u
    else:
        h = spec["act_module"](u)
    y = h @ w(spec["down"]).T
    if b(spec["down"]) is not None:
        y = y + b(spec["down"])
    return y


def detect_ffn(mod, config=None) -> dict:
    """Detect and VERIFY one FFN module. Returns the spec dict (shape,
    act, projection names, biases, conv1d, residual_arg, keys) or
    raises SystemExit with the reason. Every shape reading and gate/up
    order is composed and compared against the module's own forward —
    the reading that reproduces it wins; none does -> refused, not
    mis-computed."""
    import torch

    cls = _classify(mod)
    if cls is None:
        raise SystemExit(
            f"ERROR: {type(mod).__name__} has no FFN shape algebra "
            f"(weighted children do not form up/down(+gate) "
            f"projections with an activation) — refusing rather than "
            f"mis-computing")
    found = identify_activation(cls["act_modules"])
    if found is None:
        raise SystemExit(
            f"ERROR: {type(mod).__name__}'s activation matched no "
            f"registered curve (registry: {sorted(ACTIVATIONS)}) — "
            f"register it with ffn.register_activation to "
            f"support it")
    act, act_module = found

    for reading in cls["readings"]:
        if reading["shape"] == "gated":
            gate, rest = _gate_hint(reading["ups"])
            orders = [(gate, rest[0]),
                      (rest[0], gate)]  # the swap, if the hint lies
        else:
            orders = [(None, reading["ups"][0])]
        for gate, up in orders:
            spec = {"shape": reading["shape"], "act": act,
                    "act_module": act_module, "down": reading["down"],
                    "gate": gate, "up": up, "conv1d": False,
                    "residual_arg": _residual_arg(mod)}
            h = _proj_shape(getattr(mod, up))[1]
            g = torch.Generator().manual_seed(0)
            x = torch.randn(2, 3, h, generator=g)
            try:
                with torch.no_grad():
                    want = mod(x, torch.zeros_like(x)) \
                        if spec["residual_arg"] else mod(x)
                    got = _compose_torch(mod, spec, x)
                    if spec["residual_arg"]:
                        got = torch.zeros_like(x) + got
            except RuntimeError:
                continue  # shape mismatch in this reading
            if torch.allclose(got, want, atol=1e-4, rtol=1e-4):
                for k in ("gate", "up", "down"):
                    if spec[k] is not None and is_conv1d(
                            getattr(mod, spec[k])):
                        spec["conv1d"] = True
                keys = ["gate", "up", "down"] \
                    if spec["shape"] == "gated" else ["up", "down"]
                keys += [f"b_{k}" for k in list(keys)
                         if getattr(getattr(mod, spec[k]), "bias",
                                    None) is not None]
                spec["keys"] = keys
                spec.pop("act_module")  # torch-side only
                return spec
    tried = "+".join(r["shape"] for r in cls["readings"])
    raise SystemExit(
        f"ERROR: no composed reading ({tried}, act {act}) reproduces "
        f"{type(mod).__name__}'s forward — refusing rather than "
        f"mis-computing")


def find_ffn(layer):
    """The FFN module of one decoder layer and the attribute it lives
    under, found structurally (shallowest candidate whose children
    satisfy the FFN algebra). Returns (module, attr) or None."""
    for mod, attr in _layer_candidates(layer):
        if _classify(mod) is not None:
            return mod, attr
    return None


# ── attention detection (the rope convention) ───────────────────────────────
#
# q/k/v/o projections with the head algebra, called as
# attn(x, position_embeddings=(cos, sin)) by the block — the llama/
# mistral/qwen/gemma/phi/stablelm/olmo convention. the bridge ships
# cos/sin with the hidden states, so the worker never recomputes
# rotary. fused-qkv blocks (gpt-2's c_attn) and internal-rotary or
# alibi conventions are refused with the reason.

_ATTN_ATTRS = ("self_attn", "attention", "attn")


def _attn_named_projs(mod):
    return {n: _proj_shape(c) for n, c in mod.named_children()
            if _proj_shape(c) is not None}


def detect_attn(mod, config=None):
    """-> {"q": attr, "k": attr, "v": attr, "o": attr, keys: [...],
    n_heads, n_kv, head_dim, hidden, rope: bool, fused: attr|None} for
    a mainstream attention module — separate q/k/v/o projections or a
    FUSED qkv matrix plus o (gpt-neox, gpt-2). rope=True when the block
    passes position_embeddings (cos/sin); gpt-2-style absolute-position
    attention has no rope and the worker skips it. raises SystemExit
    with the reason for anything else."""
    import inspect

    projs = _attn_named_projs(mod)
    if len(projs) < 2:
        raise SystemExit(
            f"ERROR: {type(mod).__name__} has {len(projs)} weighted "
            f"children — non-standard attention is refused rather "
            f"than mis-computed")
    try:
        params = list(inspect.signature(mod.forward).parameters)
    except (TypeError, ValueError):
        params = []
    rope = "position_embeddings" in params

    heads = getattr(config, "num_attention_heads", None)
    kv_heads = getattr(config, "num_key_value_heads", heads)
    hidden = getattr(config, "hidden_size", None) \
        or getattr(config, "n_embd", None) \
        or getattr(config, "d_model", None)
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None and heads and hidden:
        head_dim = hidden // heads
    if not (heads and kv_heads and head_dim and hidden):
        raise SystemExit(
            f"ERROR: {type(mod).__name__}: could not derive head "
            f"counts from the config — refusing rather than "
            f"mis-computing")
    q_out = heads * head_dim
    kv_out = kv_heads * head_dim

    # the output projection: named first (q_proj can share its shape
    # when head_dim * heads == hidden), shape as the fallback
    o = None
    for hint in ("o_proj", "out_proj", "c_proj", "dense", "output"):
        for n, (out, inp) in projs.items():
            if n == hint and inp == q_out and out == hidden:
                o = n
                break
        if o is not None:
            break
    if o is None:
        for n, (out, inp) in projs.items():
            if inp == q_out and out == hidden:
                o = n
                break
    if o is None:
        raise SystemExit(
            f"ERROR: {type(mod).__name__}: no output projection with "
            f"input width {q_out} and output width {hidden} "
            f"(weighted children: {sorted(projs)}) — refusing rather "
            f"than mis-computing")

    taken = [o]
    spec = {"o": o, "n_heads": heads, "n_kv": kv_heads,
            "head_dim": head_dim, "hidden": hidden, "rope": rope}

    # fused qkv: one matrix of (q_out + 2*kv_out, hidden)
    fused_out = q_out + 2 * kv_out
    fused = None
    for n, (out, inp) in projs.items():
        if n not in taken and out == fused_out and inp == hidden:
            fused = n
            break
    if fused is not None:
        taken.append(fused)
        spec["fused"] = fused
        spec["q"] = spec["k"] = spec["v"] = fused
    else:
        spec["fused"] = None
        if len(projs) < 4:
            raise SystemExit(
                f"ERROR: {type(mod).__name__} has {len(projs)} "
                f"weighted children and no fused qkv matrix "
                f"(looked for out width {fused_out}) — fused-mixed "
                f"and non-standard attention are refused rather than "
                f"mis-computed")

        def _pick(hints):
            for h in hints:
                for n in projs:
                    if n not in taken and n == h:
                        return n
            for h in hints:
                for n in projs:
                    if n not in taken and h in n:
                        return n
            return None

        for role, hints in (("q", ("q_proj", "query", "Wq")),
                            ("k", ("k_proj", "key", "Wk")),
                            ("v", ("v_proj", "value", "Wv"))):
            n = _pick(hints)
            if n is None:
                raise SystemExit(
                    f"ERROR: could not identify the {role} projection "
                    f"in {type(mod).__name__} (weighted children: "
                    f"{sorted(projs)}) — refusing rather than "
                    f"mis-computing")
            want = q_out if role == "q" else kv_out
            if projs[n][0] != want:
                raise SystemExit(
                    f"ERROR: {type(mod).__name__}'s {role} projection "
                    f"{n} has out width {projs[n][0]}, expected "
                    f"{want} — refusing rather than mis-computing")
            spec[role] = n
            taken.append(n)

    keys = ["q", "k", "v", "o"]
    mods = [getattr(mod, spec[r]) for r in keys]
    if spec["fused"] is not None:
        mods = [getattr(mod, spec["fused"])] * 3 + \
            [getattr(mod, spec["o"])]
    keys += [f"b_{k}" for k in list(keys)
             if getattr(mods[keys.index(k)], "bias", None) is not None]
    return spec


def compose_attn_torch(w, spec, x, cos=None, sin=None):
    """The attention forward in torch, from extracted Linear-layout
    weights — mirrors the worker's math exactly and is the verification
    reference: if this does not reproduce the module's own forward, the
    family is refused rather than mis-computed."""
    import math

    import torch

    B, S, H = x.shape
    nh, nkv, hd = spec["n_heads"], spec["n_kv"], spec["head_dim"]

    def proj(name):
        y = x @ w[name].T
        if f"b_{name}" in w:
            y = y + w[f"b_{name}"]
        return y

    q = proj("q").reshape(B, S, nh, hd).transpose(1, 2)
    k = proj("k").reshape(B, S, nkv, hd).transpose(1, 2)
    v = proj("v").reshape(B, S, nkv, hd).transpose(1, 2)
    if cos is not None:
        # partial rope (gpt-neox rotary_pct): only the first ndims of
        # each head rotate; the tail passes through untouched
        nd = cos.shape[-1]
        c = cos.reshape(-1, S, nd)
        c = c.reshape(1 if c.shape[0] == 1 else B, 1, S, nd)
        sn = sin.reshape(-1, S, nd)
        sn = sn.reshape(1 if sn.shape[0] == 1 else B, 1, S, nd)

        def rope(z):
            z_rot, z_pass = z[..., :nd], z[..., nd:]
            half = nd // 2
            r = torch.cat((-z_rot[..., half:], z_rot[..., :half]),
                          dim=-1)
            return torch.cat((z_rot * c + r * sn, z_pass), dim=-1)

        q = rope(q)
        k = rope(k)
    rep = nh // nkv
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    scores = q @ k.transpose(-1, -2) / math.sqrt(hd)
    causal = torch.triu(torch.ones(S, S, dtype=torch.bool), 1)
    scores = scores.masked_fill(causal, float("-inf"))
    p = scores.softmax(-1)
    out = (p @ v).transpose(1, 2).reshape(B, S, nh * hd)
    y = out @ w["o"].T
    if "b_o" in w:
        y = y + w["b_o"]
    return y


def find_attn(layer):
    """The attention module of one decoder layer and its attribute, for
    the conventions detect_attn supports. Returns (module, attr) or
    None. Named attributes win (every family names its attention);
    the structural fallback is strict so a dense FFN (also 2 weighted
    children) can never be mistaken for fused-qkv attention."""
    for attr in _ATTN_ATTRS:
        if hasattr(layer, attr):
            return getattr(layer, attr), attr
    for mod, attr in _layer_candidates(layer):
        projs = _attn_named_projs(mod)
        if len(projs) >= 4:
            return mod, attr
        if len(projs) == 2:
            outs = sorted(p[0] for p in projs.values())
            if outs[1] == 3 * outs[0]:  # fused (3H, H) + o (H, H)
                return mod, attr
    return None
