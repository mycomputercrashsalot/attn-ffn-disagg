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
step/get/ping; socket or shm carrier). llama-family FFNs only
(gate_proj/up_proj/down_proj); other families are refused with the
reason rather than mis-computed.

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


def load_ffn_weights(model_path: str, fmt: str):
    """layer_idx -> {gate, up, down} as float32 numpy arrays, torch
    Linear layout (out_features, in_features), applied as x @ W^T."""
    import numpy as np

    ffns = {}
    if fmt == "torch":
        import torch
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float32,
            trust_remote_code=True)
        from .split import find_decoder_layers
        layers = find_decoder_layers(model)
        for i, layer in enumerate(layers):
            mlp = layer.mlp
            if not all(hasattr(mlp, n) for n in
                       ("gate_proj", "up_proj", "down_proj")):
                raise SystemExit(
                    f"ERROR: layer {i}'s mlp is not llama-family "
                    f"(no gate_proj/up_proj/down_proj) — refusing rather "
                    f"than mis-computing")
            ffns[i] = {
                "gate": mlp.gate_proj.weight.detach().cpu().numpy()
                            .astype(np.float32),
                "up": mlp.up_proj.weight.detach().cpu().numpy()
                          .astype(np.float32),
                "down": mlp.down_proj.weight.detach().cpu().numpy()
                            .astype(np.float32),
            }
        del model
    else:
        from mlx_lm import load
        model, _ = load(model_path)
        layers = model.model.layers
        for i, layer in enumerate(layers):
            mlp = layer.mlp
            ffns[i] = {
                "gate": np.asarray(mlp.gate_proj.weight, dtype=np.float32),
                "up": np.asarray(mlp.up_proj.weight, dtype=np.float32),
                "down": np.asarray(mlp.down_proj.weight, dtype=np.float32),
            }
    return ffns


class Worker:
    """The mlx compute core: owns the FFN weights, their gradients, and
    their optimizer state. fwd/bwd/step/get are the protocol ops."""

    def __init__(self, ffns_np: dict):
        import mlx.core as mx
        self.mx = mx
        self.w = {i: {k: mx.array(v) for k, v in d.items()}
                  for i, d in ffns_np.items()}
        self.fwd_cache = {}
        self.wgrad = {i: {} for i in self.w}
        self.m = {i: {} for i in self.w}
        self.v = {i: {} for i in self.w}
        self.t = 0

    def fwd(self, layer: int, x_np):
        mx = self.mx
        w = self.w[layer]
        x = mx.array(x_np)
        g = mx.matmul(x, w["gate"].T)
        u = mx.matmul(x, w["up"].T)
        h = _silu(g) * u
        y = mx.matmul(h, w["down"].T)
        self.fwd_cache[layer] = (x, g, u, h)
        import numpy as np
        return np.asarray(y).astype(np.float32, copy=False)

    def bwd(self, layer: int, dy_np):
        """dx back to the client; dW accumulated here. Analytic vjp of
        down(silu(gate(x)) * up(x)) using the cached forward."""
        mx = self.mx
        w = self.w[layer]
        x, g, u, h = self.fwd_cache[layer]
        dy = mx.array(dy_np)

        sig = 1.0 / (1.0 + mx.exp(-g))
        silu_p = sig * (1.0 + g * (1.0 - sig))  # d/dz silu(z)
        dh = mx.matmul(dy, w["down"])
        du = dh * _silu(g)
        dg = dh * u * silu_p
        dx = mx.matmul(dg, w["gate"]) + mx.matmul(du, w["up"])

        # weight gradients over the flattened (N, features) view
        dyf = dy.reshape(-1, dy.shape[-1])
        hf = h.reshape(-1, h.shape[-1])
        dgf = dg.reshape(-1, dg.shape[-1])
        duf = du.reshape(-1, du.shape[-1])
        xf = x.reshape(-1, x.shape[-1])
        grads = {"down": mx.matmul(dyf.T, hf),
                 "gate": mx.matmul(dgf.T, xf),
                 "up": mx.matmul(duf.T, xf)}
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


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--format", choices=["torch", "mlx"], default="torch",
                    help="checkpoint format: torch (HF dir) or mlx "
                         "(mlx_lm convert output)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8940)
    args = ap.parse_args()

    ffns = load_ffn_weights(args.model, args.format)
    worker = Worker(ffns)
    n_params = sum(w.size for d in ffns.values() for w in d.values())
    log(f"serving {len(ffns)} FFN layers ({n_params/1e6:.1f}M params, "
        f"trainable) on {args.host}:{args.port}")

    from .serve import serve_connection
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(4)
    while True:
        conn, addr = srv.accept()
        log(f"connection from {addr[0]}:{addr[1]}")
        try:
            serve_connection(conn, worker)
        except (ConnectionError, BrokenPipeError,
                json.JSONDecodeError) as e:
            log(f"connection ended: {e}")
        finally:
            conn.close()


if __name__ == "__main__":
    main()
