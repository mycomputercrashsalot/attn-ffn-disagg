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
    verified: one real forward of the model is captured with a hook,
    and the composed-from-extracted-weights forward must reproduce the
    module's own output before anything is served. fused qkv matrices
    (gpt-neox, gpt-2) are split into q/k/v at load; rope is applied
    only when the block passes position_embeddings."""
    import numpy as np
    import torch

    from .ffn import (compose_attn_torch, detect_attn, find_attn,
                      linear_weight_np)

    attns = {}
    for i, layer in enumerate(layers):
        found = find_attn(layer)
        if found is None:
            raise SystemExit(
                f"ERROR: layer {i} has no recognizable attention "
                f"module — refusing rather than mis-computing")
        mod, _ = found
        spec = detect_attn(mod, model.config)
        entry = {"spec": spec}
        if spec["fused"] is not None:
            # fused qkv, kept whole here: the split layout differs by
            # family (gpt-2 rows q|k|v; gpt-neox interleaves per head),
            # so the split is decided by the numeric verification below
            entry["_fused_w"] = linear_weight_np(
                getattr(mod, spec["fused"]))
            fb = getattr(getattr(mod, spec["fused"]), "bias", None)
            if fb is not None:
                entry["_fused_b"] = \
                    fb.detach().cpu().numpy().astype(np.float32)
        else:
            for role in ("q", "k", "v"):
                proj = getattr(mod, spec[role])
                entry[role] = linear_weight_np(proj)
                b = getattr(proj, "bias", None)
                if b is not None:
                    entry[f"b_{role}"] = \
                        b.detach().cpu().numpy().astype(np.float32)
        proj = getattr(mod, spec["o"])
        entry["o"] = linear_weight_np(proj)
        b = getattr(proj, "bias", None)
        if b is not None:
            entry["b_o"] = b.detach().cpu().numpy().astype(np.float32)
        attns[i] = entry

    # verification: capture one real forward of layer 0's attention
    # (inputs, position embeddings, output) with a hook, then reproduce
    # it from the extracted weights. alibi attention, odd rope
    # conventions or a different fused split land here and are refused
    mod0, _ = find_attn(layers[0])
    spec0 = attns[0]["spec"]
    captured = {}

    def _hook(module, args, kwargs, output):
        x = kwargs.get("hidden_states")
        if x is None and args:
            x = args[0]
        captured["x"] = x.detach()
        captured["pe"] = kwargs.get("position_embeddings")
        captured["mask"] = kwargs.get("attention_mask")
        out = output[0] if isinstance(output, tuple) else output
        captured["y"] = out.detach()

    handle = mod0.register_forward_hook(_hook, with_kwargs=True)
    try:
        with torch.no_grad():
            model(input_ids=torch.randint(
                0, model.config.vocab_size, (1, 8)))
    finally:
        handle.remove()
    if captured.get("mask") is not None:
        raise SystemExit(
            "ERROR: attention verification saw a non-trivial "
            "attention_mask in a plain forward — cannot verify this "
            "family's attention, refusing rather than mis-computing")
    cos = sin = None
    if captured.get("pe") is not None:
        cos, sin = captured["pe"]
        cos = cos.detach()
        sin = sin.detach()

    def _split_fused(entry, mode):
        """Split a fused qkv matrix into q/k/v (Linear layout).
        'block': rows are q | k | v (gpt-2). 'per-head': q|k|v
        interleaved per head (gpt-neox)."""
        fw = entry["_fused_w"]
        fb = entry.get("_fused_b")
        spec = entry["spec"]
        nh, nkv, hd = spec["n_heads"], spec["n_kv"], spec["head_dim"]
        q_out, kv_out = nh * hd, nkv * hd
        if mode == "block":
            parts = [fw[:q_out], fw[q_out:q_out + kv_out],
                     fw[q_out + kv_out:]]
            bparts = None
            if fb is not None:
                bparts = [fb[:q_out], fb[q_out:q_out + kv_out],
                          fb[q_out + kv_out:]]
        else:  # per-head interleave: (nh, 3, hd, in)
            fw4 = fw.reshape(nh, 3, hd, -1)
            parts = [np.ascontiguousarray(fw4[:, j].reshape(-1,
                                                            fw.shape[1]))
                     for j in range(3)]
            bparts = None
            if fb is not None:
                fb3 = fb.reshape(nh, 3, hd)
                bparts = [np.ascontiguousarray(fb3[:, j].reshape(-1))
                          for j in range(3)]
        out = {"q": parts[0], "k": parts[1], "v": parts[2]}
        if bparts is not None:
            out.update({"b_q": bparts[0], "b_k": bparts[1],
                        "b_v": bparts[2]})
        return out

    if attns[0].get("_fused_w") is not None:
        modes = ["block", "per-head"] if spec0["n_kv"] \
            == spec0["n_heads"] else ["block"]
        chosen = None
        for mode in modes:
            split = _split_fused(attns[0], mode)
            w_try = {k: torch.from_numpy(v)
                     for k, v in {**{
                         k2: v2 for k2, v2 in attns[0].items()
                         if k2 not in ("spec", "_fused_w", "_fused_b")},
                         **split}.items()}
            got = compose_attn_torch(w_try, spec0, captured["x"],
                                     cos, sin)
            d = (got - captured["y"]).abs().max().item()
            if d < 1e-4:
                chosen = mode
                break
        if chosen is None:
            raise SystemExit(
                f"ERROR: no fused-qkv split (tried {modes}) "
                f"reproduces {type(mod0).__name__}'s forward — "
                f"refusing rather than mis-computing")
        for i, entry in attns.items():
            entry.update(_split_fused(entry, chosen))
            entry.pop("_fused_w", None)
            entry.pop("_fused_b", None)
    else:
        chosen = None

    w0 = {k: torch.from_numpy(v) for k, v in attns[0].items()
          if k != "spec"}
    got = compose_attn_torch(w0, spec0, captured["x"], cos, sin)
    dmax = (got - captured["y"]).abs().max().item()
    if dmax > 1e-4:
        raise SystemExit(
            f"ERROR: composed attention does not reproduce "
            f"{type(mod0).__name__}'s forward (max diff {dmax:.2e} — "
            f"alibi or a non-standard rope convention) — refusing "
            f"rather than mis-computing")
    return attns


class Worker:
    """The mlx compute core: owns the FFN weights, their gradients, and
    their optimizer state. fwd/bwd/step/get are the protocol ops."""

    def __init__(self, ffns_np: dict, attns_np: dict = None):
        import queue
        import threading

        import mlx.core as mx
        self.mx = mx
        # all mlx ops run on one dedicated compute thread: metal
        # streams are thread-local and die with the connection threads
        # that made them (a new connection then aborts with
        # "There is no Stream(gpu, 0) in current thread"), so compute
        # must outlive any connection. sockets still serve
        # concurrently — only the mlx compute serializes
        self._q = queue.Queue()
        self._compute = threading.Thread(
            target=self._compute_loop, daemon=True)
        self._compute.start()
        # generation sessions: session id -> layer -> (k, v) roped,
        # (B, nkv, S, hd). keyed by the caller's cache object identity
        # (the client assigns ids); capped so dead sessions cannot
        # grow without bound
        self.sessions = {}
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
        self.attn_state = {}
        self.m = {i: {} for i in self.w}
        self.v = {i: {} for i in self.w}
        self.t = 0

    def _fwd_unlocked(self, layer: int, x_np):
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

    def _bwd_unlocked(self, layer: int, dy_np):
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

    def _step_unlocked(self, lr: float, wd: float = 0.01):
        """AdamW, mirroring torch.optim.AdamW's defaults and formula
        (decoupled weight decay, bias-corrected moments)."""
        mx = self.mx
        self.t += 1
        # trainable parameters: FFN weights plus attention weights
        # when the family bridged them (keys never collide)
        for i in set(self.w) | set(self.attn):
            params = dict(self.w.get(i, {}))
            params.update({k: v for k, v in self.attn.get(i,
                                                          {}).items()
                           if k != "spec"})
            for k, W in params.items():
                dW = self.wgrad.get(i, {}).get(k)
                if dW is None:
                    continue
                if i not in self.m:
                    self.m[i] = {}
                    self.v[i] = {}
                if k not in self.m[i]:
                    self.m[i][k] = mx.zeros_like(W)
                    self.v[i][k] = mx.zeros_like(W)
                m = self.m[i][k] * 0.9 + dW * 0.1
                v = self.v[i][k] * 0.999 + dW * dW * 0.001
                self.m[i][k] = m
                self.v[i][k] = v
                mhat = m / (1.0 - 0.9 ** self.t)
                vhat = v / (1.0 - 0.999 ** self.t)
                new = W * (1.0 - lr * wd) \
                    - lr * (mhat / (mx.sqrt(vhat) + 1e-8))
                if i in self.w and k in self.w[i]:
                    self.w[i][k] = new
                else:
                    self.attn[i][k] = new
                self.wgrad[i][k] = None  # zero the accumulator

    def _zero_unlocked(self):
        """Drop accumulated weight gradients (before any step)."""
        self.wgrad = {i: {} for i in set(self.w) | set(self.attn)}

    def _get_unlocked(self, layer: int):
        import numpy as np
        return {k: np.asarray(v).astype(np.float32, copy=False)
                for k, v in self.w[layer].items()}

    def _get_attn_unlocked(self, layer: int):
        import numpy as np
        return {k: np.asarray(v).astype(np.float32, copy=False)
                for k, v in self.attn[layer].items() if k != "spec"}

    def _attn_fwd_unlocked(self, layer: int, x_np, cos_np, sin_np):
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
        cos = mx.array(cos_np) if cos_np is not None else None
        sin = mx.array(sin_np) if sin_np is not None else None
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

        if cos is not None:  # rope: gpt-2-style absolute positions
            # have none and the worker skips it. partial rope
            # (gpt-neox rotary_pct): only the first nd dims of each
            # head rotate, the tail passes through
            nd = cos.shape[-1]
            cos = cos.reshape(-1, S, nd)
            cos = cos.reshape(1 if cos.shape[0] == 1 else B, 1, S, nd)
            sin = sin.reshape(-1, S, nd)
            sin = sin.reshape(1 if sin.shape[0] == 1 else B, 1, S, nd)

            def rope(z):
                z_rot, z_pass = z[..., :nd], z[..., nd:]
                half = nd // 2
                r = mx.concatenate([-z_rot[..., half:],
                                    z_rot[..., :half]], axis=-1)
                return mx.concatenate(
                    [z_rot * cos + r * sin, z_pass], axis=-1)

            q = rope(q)
            k = rope(k)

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
        # save the stateless forward for the analytic backward
        self.attn_state[layer] = (x, q, k, v, p, out, cos, sin)
        y = mx.matmul(out, w["o"].T)
        if "b_o" in w:
            y = y + w["b_o"]
        return np.asarray(y).astype(np.float32, copy=False)

    def _attn_bwd_unlocked(self, layer: int, dy_np):
        """dx back to the client; attention weight gradients accumulate
        here. Analytic vjp of the attention forward (projections, rope,
        GQA, causal softmax) using the cached stateless forward."""
        import math

        import numpy as np

        mx = self.mx
        w = self.attn[layer]
        spec = w["spec"]
        x, q, k, v, p, out, cos, sin = self.attn_state[layer]
        B, S, H = x.shape
        nh, nkv, hd = spec["n_heads"], spec["n_kv"], spec["head_dim"]
        dy = mx.array(dy_np)

        # o projection
        do = mx.matmul(dy, w["o"]).reshape(B, S, nh, hd) \
            .transpose(0, 2, 1, 3)  # (B, nh, S, hd)
        dyf = dy.reshape(-1, H)
        outf = out.reshape(-1, nh * hd)
        grads = {"o": mx.matmul(dyf.T, outf)}
        if "b_o" in w:
            grads["b_o"] = mx.sum(dyf, axis=0)

        # attention core
        dv_r = mx.matmul(p.transpose(0, 1, 3, 2), do)
        dp = mx.matmul(do, v.transpose(0, 1, 3, 2))
        # softmax backward; masked positions have p == 0 there, so
        # their gradient is already zero
        ds = p * (dp - mx.sum(dp * p, axis=-1, keepdims=True))
        ds = ds * (1.0 / math.sqrt(hd))
        dq_r = mx.matmul(ds, k)
        dk_r = mx.matmul(ds.transpose(0, 1, 3, 2), q)
        # GQA: the broadcast copies' gradients sum over each group
        if nh != nkv:
            rep = nh // nkv
            dv = dv_r.reshape(B, nkv, rep, S, hd).sum(axis=2)
            dk = dk_r.reshape(B, nkv, rep, S, hd).sum(axis=2)
        else:
            dv, dk = dv_r, dk_r
        # rope backward: the rotation is orthogonal, so the vjp is the
        # opposite rotation — the sin term flips sign (R(theta)^T =
        # R(-theta); partial rope leaves the tail untouched)
        if cos is not None:
            nd = cos.shape[-1]
            half = nd // 2

            def unrope(dz_r):
                d_rot, d_pass = dz_r[..., :nd], dz_r[..., nd:]
                r = mx.concatenate([-d_rot[..., half:],
                                    d_rot[..., :half]], axis=-1)
                return mx.concatenate([d_rot * cos - r * sin, d_pass],
                                      axis=-1)

            dq, dk = unrope(dq_r), unrope(dk)
        else:
            dq, dk = dq_r, dk_r
        dq = dq.transpose(0, 2, 1, 3).reshape(B, S, nh * hd)
        dk = dk.transpose(0, 2, 1, 3).reshape(B, S, nkv * hd)
        dv = dv.transpose(0, 2, 1, 3).reshape(B, S, nkv * hd)
        xf = x.reshape(-1, H)
        dqf = dq.reshape(-1, nh * hd)
        dkf = dk.reshape(-1, nkv * hd)
        dvf = dv.reshape(-1, nkv * hd)
        grads["q"] = mx.matmul(dqf.T, xf)
        grads["k"] = mx.matmul(dkf.T, xf)
        grads["v"] = mx.matmul(dvf.T, xf)
        if "b_q" in w:
            grads["b_q"] = mx.sum(dqf, axis=0)
        if "b_k" in w:
            grads["b_k"] = mx.sum(dkf, axis=0)
        if "b_v" in w:
            grads["b_v"] = mx.sum(dvf, axis=0)
        for kk, dW in grads.items():
            prev = self.wgrad[layer].get(kk)
            self.wgrad[layer][kk] = dW if prev is None else prev + dW

        dx = mx.matmul(dq, w["q"]) + mx.matmul(dk, w["k"]) \
            + mx.matmul(dv, w["v"])
        return np.asarray(dx).astype(np.float32, copy=False)


    def _attn_fwd_cached_unlocked(self, layer: int,
                                  session: int, offset: int,
                        x_np, cos_np, sin_np):
        """Attention with a worker-side kv cache: the caller states how
        many positions it already has (offset) and ships only the new
        ones. The worker appends the new roped k/v, attends new queries
        against [cached + new] (everything cached is visible, causal
        within the new block), and returns y plus the new k/v for the
        caller's own cache bookkeeping. A caller that trims its cache
        is followed (the worker truncates); a caller ahead of the
        worker is an error the client falls back from."""
        import math

        import numpy as np

        mx = self.mx
        w = self.attn[layer]
        spec = w["spec"]
        x = mx.array(x_np)
        cos = mx.array(cos_np) if cos_np is not None else None
        sin = mx.array(sin_np) if sin_np is not None else None
        B, S, H = x.shape
        nh, nkv, hd = spec["n_heads"], spec["n_kv"], spec["head_dim"]

        def proj(name, bname):
            y = mx.matmul(x, w[name].T)
            if bname in w:
                y = y + w[bname]
            return y

        q = proj("q", "b_q").reshape(B, S, nh, hd).transpose(0, 2, 1, 3)
        k_new = proj("k", "b_k").reshape(B, S, nkv, hd) \
            .transpose(0, 2, 1, 3)
        v_new = proj("v", "b_v").reshape(B, S, nkv, hd) \
            .transpose(0, 2, 1, 3)

        if cos is not None:
            nd = cos.shape[-1]
            cos = cos.reshape(-1, S, nd)
            cos = cos.reshape(1 if cos.shape[0] == 1 else B, 1, S, nd)
            sin = sin.reshape(-1, S, nd)
            sin = sin.reshape(1 if sin.shape[0] == 1 else B, 1, S, nd)

            def rope(z):
                z_rot, z_pass = z[..., :nd], z[..., nd:]
                half = nd // 2
                r = mx.concatenate([-z_rot[..., half:],
                                    z_rot[..., :half]], axis=-1)
                return mx.concatenate(
                    [z_rot * cos + r * sin, z_pass], axis=-1)

            q = rope(q)
            k_new = rope(k_new)

        sess = self.sessions.get(session)
        if sess is None:
            if len(self.sessions) >= 64:  # drop the oldest session
                self.sessions.pop(next(iter(self.sessions)))
            sess = self.sessions[session] = {}
        cached = sess.get(layer)
        if cached is None:
            if offset != 0:
                raise RuntimeError(
                    f"session {session} has no layer-{layer} cache "
                    f"but the caller reports {offset} positions")
            k_full, v_full = k_new, v_new
        else:
            k_old, v_old = cached
            have = k_old.shape[2]
            if have > offset:  # the caller trimmed: follow it
                k_old = k_old[:, :, :offset]
                v_old = v_old[:, :, :offset]
            elif have < offset:
                raise RuntimeError(
                    f"session {session} layer {layer} has {have} "
                    f"positions cached but the caller reports "
                    f"{offset} — cannot reconstruct the prefix")
            k_full = mx.concatenate([k_old, k_new], axis=2)
            v_full = mx.concatenate([v_old, v_new], axis=2)
        sess[layer] = (k_full, v_full)

        rep = nh // nkv
        if rep > 1:
            k_attn = mx.broadcast_to(
                k_full[:, :, None, :, :], (B, nkv, rep, k_full.shape[2],
                                           hd)).reshape(B, nh, -1, hd)
            v_attn = mx.broadcast_to(
                v_full[:, :, None, :, :], (B, nkv, rep, v_full.shape[2],
                                           hd)).reshape(B, nh, -1, hd)
        else:
            k_attn, v_attn = k_full, v_full

        scores = mx.matmul(q, k_attn.transpose(0, 1, 3, 2)) \
            * (1.0 / math.sqrt(hd))
        # query i sits at absolute position offset+i: it sees every
        # cached position and causal within the new block
        pos_q = mx.arange(offset, offset + S)
        pos_k = mx.arange(k_full.shape[2])
        mask = pos_k[None, :] > pos_q[:, None]
        scores = mx.where(mask, mx.array(-1e9, dtype=scores.dtype),
                          scores)
        p = mx.softmax(scores, axis=-1)
        out = mx.matmul(p, v_attn).transpose(0, 2, 1, 3) \
            .reshape(B, S, nh * hd)
        y = mx.matmul(out, w["o"].T)
        if "b_o" in w:
            y = y + w["b_o"]
        # one synchronization for all three (lazy eval would otherwise
        # pay the sync cost three times)
        mx.eval(y, k_new, v_new)
        return (np.asarray(y).astype(np.float32, copy=False),
                np.asarray(k_new).astype(np.float32, copy=False),
                np.asarray(v_new).astype(np.float32, copy=False))

    def _compute_loop(self):
        import queue
        while True:
            fn, a, kw, rq = self._q.get()
            try:
                rq.put((True, fn(*a, **kw)))
            except BaseException as e:
                rq.put((False, e))

    def _submit(self, fn, *a, **kw):
        import queue
        rq = queue.Queue()
        self._q.put((fn, a, kw, rq))
        ok, val = rq.get()
        if not ok:
            raise val
        return val

    def fwd(self, *a, **kw):
        return self._submit(self._fwd_unlocked, *a, **kw)

    def bwd(self, *a, **kw):
        return self._submit(self._bwd_unlocked, *a, **kw)

    def attn_fwd(self, *a, **kw):
        return self._submit(self._attn_fwd_unlocked, *a, **kw)

    def attn_bwd(self, *a, **kw):
        return self._submit(self._attn_bwd_unlocked, *a, **kw)

    def step(self, *a, **kw):
        return self._submit(self._step_unlocked, *a, **kw)

    def zero(self, *a, **kw):
        return self._submit(self._zero_unlocked, *a, **kw)

    def get(self, *a, **kw):
        return self._submit(self._get_unlocked, *a, **kw)

    def get_attn(self, *a, **kw):
        return self._submit(self._get_attn_unlocked, *a, **kw)

    def attn_fwd_cached(self, *a, **kw):
        return self._submit(self._attn_fwd_cached_unlocked, *a, **kw)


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
    ap.add_argument("--layers", default=None,
                    help="serve only this layer range, FIRST:LAST "
                         "(exclusive last) — a stage in layer-staged "
                         "serving; default serves every layer")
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
    if args.layers:
        first, last = (int(x) for x in args.layers.split(":"))
        ffns = {li: d for li, d in ffns.items()
                if first <= li < last}
        attns = {li: d for li, d in attns.items()
                 if first <= li < last}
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
