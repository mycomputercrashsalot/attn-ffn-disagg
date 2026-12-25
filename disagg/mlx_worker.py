"""Serve a model's FFN layers over a socket or shared memory, computed by
MLX — inference AND training.

Inference: one request per mlp call, hidden states in and out (the
original disagg behavior; a header without "op" is a forward).

Training: forward saves the intermediates, backward returns the input
gradient while accumulating weight gradients on the worker, step applies
an AdamW update to the worker-owned FFN weights (same formula and
defaults as torch.optim.AdamW: wd 0.01, betas 0.9/0.999, eps 1e-8), and
get ships the weights back. the torch side (disagg.mlx_bridge) drives
all of it through an autograd function, so a model with its FFNs bridged
here trains with a split optimizer — torch owns everything except the
FFN weights, this worker owns those — and the selftest proves the loss
curve and final weights match a monolithic torch run.

The backward is analytic (silu' included), not autograd-of-a-graph:
down(silu(gate(x)) * up(x)) has a three-line vjp, and the selftest
checks its dgrad against torch.autograd on the same weights.

Protocol: see disagg.serve (JSON header + float32 bytes; ops fwd/bwd/
step/get/ping; socket or shm carrier). the FFN support lives in
disagg.ffn: gated (llama lineage) and dense (neox lineage) shapes,
silu/gelu/gelu_tanh activations, biases where the family has them
(dense families do), gpt-2's Conv1D loaded in Linear layout. unknown
shapes or activations are refused with the reason rather than
mis-computed.

    python3 -m disagg.mlx_worker --model ./ckpt --port 8940
"""

import argparse
import json
import socket


def log(msg: str):
    print(f"[mlx_worker] {msg}", flush=True)


def _silu(x):
    import mlx.core as mx
    return x * (1.0 / (1.0 + mx.exp(-x)))


def _act(name, z):
    """The activation, from the registry (ffn_register_activation
    extends it)."""
    from .ffn import ACTIVATIONS
    if name not in ACTIVATIONS:
        raise ValueError(f"activation {name!r} is not registered")
    return ACTIVATIONS[name]["mlx"][0](z)


def _act_prime(name, z):
    """d/dz of the activation, from the registry — used by the
    analytic backward."""
    from .ffn import ACTIVATIONS
    if name not in ACTIVATIONS:
        raise ValueError(f"activation {name!r} is not registered")
    return ACTIVATIONS[name]["mlx"][1](z)


def load_ffn_weights(model_path: str, fmt: str):
    """layer_idx -> FFN weights as float32 numpy arrays in torch Linear
    layout (out_features, in_features), applied as x @ W^T. keys per
    family from disagg.ffn (weights first, then biases); gated
    families carry gate/up/down, dense families up/down, and gpt-2's
    Conv1D weights arrive transposed into Linear layout."""
    import numpy as np

    from .ffn import detect_ffn, find_ffn, linear_weight_np

    def _bias_np(mod):
        b = getattr(mod, "bias", None)
        if b is None:
            return None
        return b.detach().cpu().numpy().astype(np.float32)

    if fmt == "torch":
        import torch
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float32,
            trust_remote_code=True)
        from .split import find_decoder_layers
        layers = find_decoder_layers(model)
        ffns = _ffns_from_torch_model(model, layers)
        del model
    else:
        ffns = {}
        import numpy as np
        from mlx_lm import load
        model, _ = load(model_path)
        layers = model.model.layers
        for i, layer in enumerate(layers):
            mlp = layer.mlp
            if not all(hasattr(mlp, n) for n in
                       ("gate_proj", "up_proj", "down_proj")):
                raise SystemExit(
                    "ERROR: mlx-format loading covers the llama family "
                    "(gate/up/down); save the checkpoint in torch "
                    "format for the other families")
            ffns[i] = {
                "spec": {"shape": "gated", "act": "silu",
                         "conv1d": False,
                         "keys": ["gate", "up", "down"]},
                "gate": np.asarray(mlp.gate_proj.weight,
                                   dtype=np.float32),
                "up": np.asarray(mlp.up_proj.weight, dtype=np.float32),
                "down": np.asarray(mlp.down_proj.weight,
                                   dtype=np.float32),
            }
    return ffns


def _ffns_from_torch_model(model, layers):
    """The per-layer FFN extraction from a loaded torch model."""
    import numpy as np

    from .ffn import detect_ffn, find_ffn, linear_weight_np

    def _bias_np(mod):
        b = getattr(mod, "bias", None)
        if b is None:
            return None
        return b.detach().cpu().numpy().astype(np.float32)

    ffns = {}
    for i, layer in enumerate(layers):
        found = find_ffn(layer)
        if found is None:
            raise SystemExit(
                f"ERROR: layer {i} has no mainstream FFN module — "
                f"refusing rather than mis-computing")
        mlp, _ = found
        spec = detect_ffn(mlp, model.config)
        names = ([spec["gate"], spec["up"], spec["down"]]
                 if spec["shape"] == "gated"
                 else [spec["up"], spec["down"]])
        keys = ["gate", "up", "down"] if spec["shape"] == "gated" \
            else ["up", "down"]
        entry = {"spec": spec}
        for ffn_key, attr in zip(keys, names):
            mod = getattr(mlp, attr)
            entry[ffn_key] = linear_weight_np(mod)
            if f"b_{ffn_key}" in spec["keys"]:
                entry[f"b_{ffn_key}"] = _bias_np(mod)
        ffns[i] = entry
    return ffns


def load_attn_weights(model, layers):
    """layer_idx -> attention weights in Linear layout + head counts,
    from the rope-convention families (see ffn.detect_attn)."""
    import numpy as np

    from .ffn import detect_attn, linear_weight_np

    def _bias_np(mod):
        b = getattr(mod, "bias", None)
        if b is None:
            return None
        return b.detach().cpu().numpy().astype(np.float32)

    attns = {}
    for i, layer in enumerate(layers):
        found = None
        for attr in ("self_attn", "attention", "attn"):
            if hasattr(layer, attr):
                found = (getattr(layer, attr), attr)
                break
        if found is None:
            raise SystemExit(
                f"ERROR: layer {i} has no recognizable attention "
                f"module — refusing rather than mis-computing")
        mod, _ = found
        spec = detect_attn(mod, model.config)
        entry = {"spec": spec}
        for role in ("q", "k", "v", "o"):
            proj = getattr(mod, spec[role])
            entry[role] = linear_weight_np(proj)
            if f"b_{role}" in spec["keys"]:
                entry[f"b_{role}"] = _bias_np(proj)
        attns[i] = entry
    return attns


class Worker:
    """The mlx compute core: owns the FFN weights, their gradients, and
    their optimizer state. fwd/bwd/step/get are the protocol ops."""

    def __init__(self, ffns_np: dict, attns_np: dict = None):
        import mlx.core as mx
        self.mx = mx
        self.spec = {i: d["spec"] for i, d in ffns_np.items()}
        self.w = {i: {k: mx.array(v) for k, v in d.items()
                      if k != "spec"}
                  for i, d in ffns_np.items()}
        self.attn = {}
        if attns_np:
            self.attn = {i: dict(d, spec=d["spec"],
                                 **{k: mx.array(v) for k, v in
                                    d.items() if k != "spec"})
                         for i, d in attns_np.items()}
        self.fwd_cache = {}
        self.wgrad = {i: {} for i in self.w}
        self.m = {i: {} for i in self.w}
        self.v = {i: {} for i in self.w}
        self.t = 0

    def fwd(self, layer: int, x_np):
        mx = self.mx
        w = self.w[layer]
        spec = self.spec[layer]
        x = mx.array(x_np)
        if spec["shape"] == "gated":
            g = mx.matmul(x, w["gate"].T)
            u = mx.matmul(x, w["up"].T)
            if "b_gate" in w:
                g = g + w["b_gate"]
            if "b_up" in w:
                u = u + w["b_up"]
            h = _act(spec["act"], g) * u
            self.fwd_cache[layer] = (x, g, u, h)
        else:
            u = mx.matmul(x, w["up"].T)
            if "b_up" in w:
                u = u + w["b_up"]
            g = None
            h = _act(spec["act"], u)
            self.fwd_cache[layer] = (x, g, u, h)
        y = mx.matmul(h, w["down"].T)
        if "b_down" in w:
            y = y + w["b_down"]
        import numpy as np
        return np.asarray(y).astype(np.float32, copy=False)

    def bwd(self, layer: int, dy_np):
        """dx back to the client; dW (and biases) accumulated here.
        Analytic vjp of the layer's FFN style using the cached
        forward."""
        mx = self.mx
        w = self.w[layer]
        spec = self.spec[layer]
        x, g, u, h = self.fwd_cache[layer]
        dy = mx.array(dy_np)

        dh = mx.matmul(dy, w["down"])
        if spec["shape"] == "gated":
            du = dh * _act(spec["act"], g)
            dg = dh * u * _act_prime(spec["act"], g)
            dx = mx.matmul(dg, w["gate"]) + mx.matmul(du, w["up"])
        else:
            du = dh * _act_prime(spec["act"], u)
            dx = mx.matmul(du, w["up"])

        # weight gradients over the flattened (N, features) view
        dyf = dy.reshape(-1, dy.shape[-1])
        hf = h.reshape(-1, h.shape[-1])
        duf = du.reshape(-1, du.shape[-1])
        xf = x.reshape(-1, x.shape[-1])
        grads = {"down": mx.matmul(dyf.T, hf),
                 "up": mx.matmul(duf.T, xf)}
        if spec["shape"] == "gated":
            dgf = dg.reshape(-1, dg.shape[-1])
            grads["gate"] = mx.matmul(dgf.T, xf)
        if "b_down" in w:
            grads["b_down"] = mx.sum(dyf, axis=0)
        if "b_up" in w:
            grads["b_up"] = mx.sum(duf, axis=0)
        if spec["shape"] == "gated" and "b_gate" in w:
            grads["b_gate"] = mx.sum(dgf, axis=0)
        for k, dW in grads.items():
            prev = self.wgrad[layer].get(k)  # None = nothing accumulated
            self.wgrad[layer][k] = dW if prev is None else prev + dW

        import numpy as np
        return np.asarray(dx).astype(np.float32, copy=False)

    def step(self, lr: float, wd: float = 0.01):
        """AdamW, mirroring torch.optim.AdamW's defaults and formula
        (decoupled weight decay, bias-corrected moments)."""
        mx = self.mx
        self.t += 1
        for i in self.w:
            for k, W in self.w[i].items():
                dW = self.wgrad[i].get(k)
                if dW is None:
                    continue
                if k not in self.m[i]:
                    self.m[i][k] = mx.zeros_like(W)
                    self.v[i][k] = mx.zeros_like(W)
                m = self.m[i][k] * 0.9 + dW * 0.1
                v = self.v[i][k] * 0.999 + dW * dW * 0.001
                self.m[i][k] = m
                self.v[i][k] = v
                mhat = m / (1.0 - 0.9 ** self.t)
                vhat = v / (1.0 - 0.999 ** self.t)
                self.w[i][k] = W * (1.0 - lr * wd) \
                    - lr * (mhat / (mx.sqrt(vhat) + 1e-8))
                self.wgrad[i][k] = None  # zero the accumulator

    def zero(self):
        """Drop accumulated weight gradients (before any step)."""
        self.wgrad = {i: {} for i in self.w}

    def get(self, layer: int):
        import numpy as np
        return {k: np.asarray(v).astype(np.float32, copy=False)
                for k, v in self.w[layer].items()}

    def attn_fwd(self, layer: int, x_np, cos_np, sin_np):
        """One rope-convention attention forward in mlx: q/k/v/o
        projections, rotary applied with the SHIPPED cos/sin (the
        worker never recomputes rotary — what the block computed is
        what gets applied), GQA broadcast, causal softmax attention.
        Inference only."""
        import math

        import numpy as np

        mx = self.mx
        w = self.attn[layer]
        spec = w["spec"]
        x = mx.array(x_np)
        cos = mx.array(cos_np)
        sin = mx.array(sin_np)
        B, S, H = x.shape
        nh, nkv, hd = spec["n_heads"], spec["n_kv"], spec["head_dim"]

        def proj(name, bname):
            y = mx.matmul(x, w[name].T)
            if bname in w:
                y = y + w[bname]
            return y

        q = proj("q", "b_q").reshape(B, S, nh, hd).transpose(0, 2, 1, 3)
        k = proj("k", "b_k").reshape(B, S, nkv, hd).transpose(0, 2, 1, 3)
        v = proj("v", "b_v").reshape(B, S, nkv, hd).transpose(0, 2, 1, 3)

        # cos/sin arrive as (B, S, hd) or (S, hd); broadcast across
        # heads: (x, 1, S, hd)
        cos = cos.reshape(-1, S, hd)
        cos = cos.reshape(1 if cos.shape[0] == 1 else B, 1, S, hd)
        sin = sin.reshape(-1, S, hd)
        sin = sin.reshape(1 if sin.shape[0] == 1 else B, 1, S, hd)

        def rot_half(z):
            half = hd // 2
            return mx.concatenate([-z[..., half:], z[..., :half]],
                                  axis=-1)

        q = q * cos + rot_half(q) * sin
        k = k * cos + rot_half(k) * sin

        rep = nh // nkv
        if rep > 1:  # GQA: broadcast the kv heads
            k = mx.broadcast_to(
                k[:, :, None, :, :], (B, nkv, rep, S, hd)) \
                .reshape(B, nh, S, hd)
            v = mx.broadcast_to(
                v[:, :, None, :, :], (B, nkv, rep, S, hd)) \
                .reshape(B, nh, S, hd)

        scores = mx.matmul(q, k.transpose(0, 1, 3, 2)) \
            * (1.0 / math.sqrt(hd))
        pos = mx.arange(S)
        causal = pos[None, :] > pos[:, None]  # j > i: masked
        scores = mx.where(causal, mx.array(-1e9, dtype=scores.dtype),
                          scores)
        p = mx.softmax(scores, axis=-1)
        out = mx.matmul(p, v).transpose(0, 2, 1, 3) \
            .reshape(B, S, nh * hd)
        y = mx.matmul(out, w["o"].T)
        if "b_o" in w:
            y = y + w["b_o"]
        return np.asarray(y).astype(np.float32, copy=False)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--format", choices=["torch", "mlx"], default="torch",
                    help="checkpoint format: torch (HF dir) or mlx "
                         "(mlx_lm convert output)")
    ap.add_argument("--extra", default=None,
                    help="python file loaded at startup; call "
                         "disagg.ffn.register_activation(...) in "
                         "it to add activations before detection")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8940)
    args = ap.parse_args()

    if args.extra:
        from .ffn import load_extra
        load_extra(args.extra)
    # one checkpoint load feeds both loaders
    attns = {}
    if args.format == "torch":
        import torch
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float32,
            trust_remote_code=True)
        from .split import find_decoder_layers
        layers = find_decoder_layers(model)
        ffns = _ffns_from_torch_model(model, layers)
        try:
            attns = load_attn_weights(model, layers)
            log(f"attention bridging available for {len(attns)} "
                f"layers (rope convention)")
        except SystemExit as e:
            log(f"attention stays in torch ({e})")
        del model
    else:
        ffns = load_ffn_weights(args.model, args.format)
    worker = Worker(ffns, attns)
    n_params = sum(w.size for d in ffns.values()
                   for k, w in d.items() if k != "spec")
    log(f"serving {len(ffns)} FFN layers ({n_params/1e6:.1f}M params, "
        f"trainable) on {args.host}:{args.port}")

    import threading

    from .serve import serve_connection

    def _serve(conn, addr):
        try:
            serve_connection(conn, worker)
        except (ConnectionError, BrokenPipeError,
                json.JSONDecodeError) as e:
            log(f"connection from {addr[0]}:{addr[1]} ended: {e}")
        finally:
            conn.close()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(8)
    # connections are served concurrently: the pipelined forward keeps
    # several in flight so one chunk's attention overlaps another's FFN
    # round trips. fwd is safe under concurrency; the training flow
    # (bwd/step) uses one connection at a time by design.
    while True:
        conn, addr = srv.accept()
        log(f"connection from {addr[0]}:{addr[1]}")
        threading.Thread(target=_serve, args=(conn, addr),
                         daemon=True).start()


if __name__ == "__main__":
    main()
