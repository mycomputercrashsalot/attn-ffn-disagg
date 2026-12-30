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

The FFN graph is hand-built from MatMul/Add/Sigmoid/Erf/Tanh/Mul ops
rather than exported through torch.onnx — a couple of GEMMs and an
activation do not need an exporter roulette, and a hand-built proto is
deterministic. disagg.ffn picks the shape and activation:

    g = X @ Wg^T ;  u = X @ Wu^T ;  h = silu(g) * u ;  Y = h @ Wd^T

for gated families (silu, gelu or gelu_tanh), or the dense
    u = X @ Wu^T ;  h = act(u) ;  Y = h @ Wd^T
for the neox/falcon/mpt/gpt-2 lineage, with biases where the family
has them.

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


def build_ffn_graph(entry, shape):
    """One static-shape ONNX model for an FFN. entry is the loaded
    layer dict (spec + weights); weights arrive as numpy (out, in),
    initializers are pre-transposed for MatMul."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper

    spec = entry["spec"]
    B, S, H = shape
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [B, S, H])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [B, S, H])

    def init(name, arr):
        t = helper.make_tensor(name, TensorProto.FLOAT, list(arr.shape),
                               arr.astype(np.float32).tobytes(), raw=True)
        return t

    inits = [init("WuT", entry["up"].T.copy()),
             init("WdT", entry["down"].T.copy())]
    if spec["shape"] == "gated":
        inits.append(init("WgT", entry["gate"].T.copy()))

    def node(op, inputs, output):
        return helper.make_node(op, inputs, [output])

    from .ffn import ACTIVATIONS
    onnx_act = ACTIVATIONS[spec["act"]].get("onnx")
    if onnx_act is None:
        raise SystemExit(
            f"ERROR: activation {spec['act']!r} has no onnx "
            f"composition registered — the ort worker refuses rather "
            f"than mis-computing")

    def act_nodes(z, out, tag):
        """z -> out through the spec's activation, composed from the
        registry's onnx builder (appends to nodes/inits directly)."""
        onnx_act(nodes, z, out, tag, inits)

    nodes = [node("MatMul", ["X", "WuT"], "u_raw")]
    if "b_up" in entry:
        inits.append(init("bu", entry["b_up"]))
        nodes.append(node("Add", ["u_raw", "bu"], "u"))
    else:
        nodes.append(node("Identity", ["u_raw"], "u"))

    if spec["shape"] == "gated":
        nodes.append(node("MatMul", ["X", "WgT"], "g_raw"))
        if "b_gate" in entry:
            inits.append(init("bg", entry["b_gate"]))
            nodes.append(node("Add", ["g_raw", "bg"], "g"))
        else:
            nodes.append(node("Identity", ["g_raw"], "g"))
        act_nodes("g", "ag", "g")
        nodes.append(node("Mul", ["ag", "u"], "h"))
    else:
        act_nodes("u", "h", "u")

    nodes.append(node("MatMul", ["h", "WdT"], "y_raw"))
    if "b_down" in entry:
        inits.append(init("bd", entry["b_down"]))
        nodes.append(node("Add", ["y_raw", "bd"], "Y"))
    else:
        nodes.append(node("Identity", ["y_raw"], "Y"))

    graph = helper.make_graph(nodes, "ffn", [X], [Y], inits)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 16)],
        producer_name="attn-ffn-disagg")
    onnx.checker.check_model(model)
    return model.SerializeToString()


class Worker:
    """The ORT compute core: fwd only, one compiled session per
    (layer, shape) bucket, compiled lazily on first use."""

    PROVIDERS = {"coreml": "CoreMLExecutionProvider",
                 "qnn": "QNNExecutionProvider",
                 "vitisai": "VitisAIExecutionProvider",
                 "cpu": "CPUExecutionProvider"}

    def __init__(self, ffns_np: dict, provider: str = "coreml"):
        import onnxruntime as ort
        self.ffns = ffns_np
        self.sessions = {}
        self.ort = ort
        # honest report of what this build can actually use: the chosen
        # provider must exist in this onnxruntime build, and the NPU-class
        # ones (qnn, vitisai) need their hardware too
        wanted = self.PROVIDERS[provider]
        available = ort.get_available_providers()
        if wanted not in available:
            raise SystemExit(
                f"ERROR: provider '{provider}' ({wanted}) not in this "
                f"onnxruntime build; available: {available}")
        self.providers = [wanted]
        if (wanted != "CPUExecutionProvider"
                and "CPUExecutionProvider" in available):
            self.providers.append("CPUExecutionProvider")
        if wanted != "CPUExecutionProvider":
            log(f"provider {wanted} active — placement beyond that is "
                f"the EP's runtime decision, reported not claimed")

    def fwd(self, layer: int, x):
        key = (layer, tuple(x.shape))
        if key not in self.sessions:
            w = self.ffns[layer]
            self.sessions[key] = self.ort.InferenceSession(
                build_ffn_graph(w, x.shape),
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
    ap.add_argument("--extra", default=None,
                    help="python file loaded at startup; call "
                         "disagg.ffn.register_activation(...) in "
                         "it to add activations before detection")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8941)
    ap.add_argument("--provider", default="coreml",
                    choices=sorted(Worker.PROVIDERS),
                    help="onnxruntime execution provider: coreml (apple, "
                    "ANE-capable), qnn (qualcomm hexagon), vitisai (amd "
                    "XDNA), cpu")
    args = ap.parse_args()

    if args.extra:
        from .ffn import load_extra
        load_extra(args.extra)
    from .mlx_worker import load_ffn_weights
    ffns = load_ffn_weights(args.model, "torch")
    worker = Worker(ffns, provider=args.provider)

    n_params = sum(w.size for d in ffns.values()
                   for k, w in d.items() if k != "spec")
    note = (" (CoreML decides ANE vs GPU vs CPU per op)"
            if "CoreMLExecutionProvider" in worker.providers else "")
    log(f"serving {len(ffns)} FFN layers ({n_params/1e6:.1f}M params) on "
        f"{args.host}:{args.port}; provider chain: {worker.providers}"
        f"{note}; static-shape sessions compile per request shape")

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
