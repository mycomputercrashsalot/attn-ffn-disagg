"""Serve a model's FFN layers through ONNX Runtime on the CoreML
execution provider — the apple-ANE-capable path.

ONNX Runtime's CoreML EP compiles the graph through CoreML, and CoreML
places ops on the neural engine where it can. placement is CoreML's
runtime decision; this worker reports the provider chain it ended up
with instead of claiming "on the ANE" it cannot verify. what it CAN
guarantee: the graph is static-shape (one compiled session per (layer,
shape) request, cached — static shapes are what the ANE wants, so the
worker does the shape bucketing), and the output matches the torch mlp
to fp tolerance (the selftest checks it).

The FFN graph is hand-built from MatMul/Sigmoid/Mul ops rather than
exported through torch.onnx — three GEMMs and a silu do not need an
exporter roulette, and a hand-built proto is deterministic:

    g = X @ Wg^T ;  u = X @ Wu^T ;  h = silu(g) * u ;  Y = h @ Wd^T

Inference only: the CoreML EP has no autograd, so bwd/step/get come back
over the wire as errors with that reason (use disagg.mlx_worker to
train). Same protocol (disagg.serve), so disagg.mlx_bridge talks to
either worker unchanged.

    python3 -m disagg.ort_worker --model ./ckpt --port 8941
"""

import argparse
import socket


def log(msg: str):
    print(f"[ort_worker] {msg}", flush=True)


def build_ffn_graph(wg, wu, wd, shape):
    """One static-shape ONNX model for a llama-family FFN. Weights arrive
    as numpy (out, in); initializers are pre-transposed for MatMul."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper

    B, S, H = shape
    I = wg.shape[0]
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [B, S, H])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [B, S, H])

    def init(name, arr):
        t = helper.make_tensor(name, TensorProto.FLOAT, list(arr.shape),
                               arr.astype(np.float32).tobytes(), raw=True)
        return t

    inits = [init("WgT", wg.T.copy()), init("WuT", wu.T.copy()),
             init("WdT", wd.T.copy())]

    def node(op, inputs, output):
        return helper.make_node(op, inputs, [output])

    nodes = [
        node("MatMul", ["X", "WgT"], "g"),
        node("MatMul", ["X", "WuT"], "u"),
        node("Sigmoid", ["g"], "sig"),
        node("Mul", ["g", "sig"], "silu"),
        node("Mul", ["silu", "u"], "h"),
        node("MatMul", ["h", "WdT"], "Y"),
    ]
    graph = helper.make_graph(nodes, "llama-ffn", [X], [Y], inits)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 16)],
        producer_name="attn-ffn-disagg")
    onnx.checker.check_model(model)
    return model.SerializeToString()


class Worker:
    """The ORT compute core: fwd only, one compiled session per
    (layer, shape) bucket, compiled lazily on first use."""

    def __init__(self, ffns_np: dict):
        import onnxruntime as ort
        self.ffns = ffns_np
        self.sessions = {}
        self.ort = ort
        # honest report of what this build can actually use
        available = ort.get_available_providers()
        self.providers = [p for p in ("CoreMLExecutionProvider",
                                      "CPUExecutionProvider")
                          if p in available]
        if "CoreMLExecutionProvider" not in self.providers:
            log("WARNING: CoreML EP not in this onnxruntime build; "
                "serving on CPU EP")

    def fwd(self, layer: int, x):
        key = (layer, tuple(x.shape))
        if key not in self.sessions:
            w = self.ffns[layer]
            self.sessions[key] = self.ort.InferenceSession(
                build_ffn_graph(w["gate"], w["up"], w["down"], x.shape),
                providers=self.providers)
        return self.sessions[key].run(["Y"], {"X": x})[0]

    def bwd(self, layer: int, dy):
        raise RuntimeError(
            "the ORT/CoreML worker is inference-only — the CoreML "
            "execution provider has no autograd; train against "
            "disagg.mlx_worker instead")

    def step(self, lr, wd=0.01):
        raise RuntimeError("inference-only worker: no weights to update")

    def get(self, layer: int):
        raise RuntimeError("inference-only worker: no weights to serve")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="torch-format checkpoint dir (HF)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8941)
    args = ap.parse_args()

    from .mlx_worker import load_ffn_weights
    ffns = load_ffn_weights(args.model, "torch")
    worker = Worker(ffns)

    n_params = sum(w.size for d in ffns.values() for w in d.values())
    log(f"serving {len(ffns)} FFN layers ({n_params/1e6:.1f}M params) on "
        f"{args.host}:{args.port}; provider chain: {worker.providers} "
        f"(CoreML decides ANE vs GPU vs CPU per op); static-shape "
        f"sessions compile per request shape")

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
        except (ConnectionError, BrokenPipeError) as e:
            log(f"connection ended: {e}")
        finally:
            conn.close()


if __name__ == "__main__":
    main()
