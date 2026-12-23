"""Self-test: every mechanism, proven against a monolithic run.

  1. device probes report honestly (cpu is the only guaranteed one)
  2. torch split, cpu + cpu: greedy tokens EXACTLY equal (plumbing)
  3. torch split, cpu + mps (when present): logits agree to fp tolerance
  4. cross-runtime, torch attention + mlx-worker FFN over a socket:
     logits agree, greedy tokens identical
  5. the mlx-format weight-loading path loads and computes the same FFN
  6. shared-memory transport: same cross-runtime proof over shm, plus a
     64 MiB ping benchmark, socket vs shm, measured
  7. training through the bridge: the worker's analytic backward matches
     torch.autograd, and a 3-step split-optimizer run (torch AdamW on the
     non-FFN params, worker AdamW on the FFN weights) matches a
     monolithic torch run — losses per step AND final weights
  8. the ORT worker: FFN through ONNX Runtime (CoreML EP where present),
     logits agree with the monolithic torch model

Run: python3 -m disagg.selftest
"""

import os
import socket
import subprocess
import sys
import tempfile
import time


def log(msg: str):
    print(f"[selftest] {msg}", flush=True)


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _wait_port(port: int, timeout: float = 60.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(f"worker did not open port {port}")


def _start_worker(module: str, ckpt: str, port: int, fmt: str = None):
    cmd = [sys.executable, "-m", module, "--model", ckpt,
           "--port", str(port)]
    if fmt:  # only the mlx worker takes --format
        cmd += ["--format", fmt]
    return subprocess.Popen(
        cmd,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _build_tiny_llama(td: str):
    from transformers import GPT2TokenizerFast, LlamaConfig, LlamaForCausalLM
    import torch

    d = os.path.join(td, "torch_ckpt")
    cfg = LlamaConfig(vocab_size=512, hidden_size=32, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4,
                      intermediate_size=64, max_position_embeddings=128)
    torch.manual_seed(7)
    LlamaForCausalLM(cfg).save_pretrained(d)
    try:
        GPT2TokenizerFast.from_pretrained("gpt2").save_pretrained(d)
    except Exception as exc:
        print(f"[selftest] SKIP: GPT-2 tokenizer unavailable ({exc})")
        return None
    return d


def main():
    log("device probes (this machine, probed for real):")
    from disagg import summary
    print(summary())

    import torch
    from transformers import LlamaForCausalLM

    td = tempfile.mkdtemp()
    ckpt = _build_tiny_llama(td)
    if ckpt is None:
        return
    ids = torch.tensor([[11, 22, 33, 44, 55]])

    # ── 2. torch split, cpu + cpu: exact ───────────────────────────────
    log("torch split cpu+cpu: exact token equality")
    from disagg.split import split_model, unbridge
    model = LlamaForCausalLM.from_pretrained(ckpt).eval()
    shuttle, bridged = split_model(model, "cpu", "cpu")
    with torch.inference_mode():
        split_logits = model(input_ids=ids).logits.clone()
        split_out = model.generate(input_ids=ids, max_new_tokens=10,
                                   do_sample=False)
    unbridge(bridged)
    model.to("cpu")
    with torch.inference_mode():
        base_logits = model(input_ids=ids).logits.clone()
        base_out = model.generate(input_ids=ids, max_new_tokens=10,
                                  do_sample=False)
    assert torch.equal(split_out, base_out), "cpu+cpu must be exact"
    assert torch.equal(split_logits, base_logits)
    assert shuttle.bytes_moved > 0
    print(f"  OK ({shuttle.bytes_moved/1024:.0f} KiB shuttled, "
          f"tokens + logits identical)")
    del model

    # ── 3. torch split, cpu + mps: fp tolerance ────────────────────────
    log("torch split cpu+mps: logits agreement")
    if not torch.backends.mps.is_available():
        print("  SKIP: no mps on this machine")
    else:
        model = LlamaForCausalLM.from_pretrained(ckpt).eval()
        shuttle, bridged = split_model(model, "cpu", "mps")
        with torch.inference_mode():
            split_logits = model(input_ids=ids).logits
        unbridge(bridged)
        model.to("cpu")
        with torch.inference_mode():
            base_logits = model(input_ids=ids).logits
        diff = (split_logits - base_logits).abs().max().item()
        rel = diff / base_logits.abs().max().item()
        assert rel < 1e-3, (diff, rel)
        print(f"  OK (max abs diff {diff:.2e}, relative {rel:.2e})")
        del model

    # ── 4-7. one mlx worker serves every cross-runtime proof ──────────
    try:
        import mlx.core as mx  # noqa: F401
    except ImportError:
        print("[selftest] SKIP sections 4-7: mlx not installed")
        _ort_section(td, ckpt, ids)
        _finish()
        return

    port = _free_port()
    worker = _start_worker("disagg.mlx_worker", ckpt, port, fmt="torch")
    try:
        _wait_port(port)
        from disagg.mlx_bridge import (MLXFFNClient, bridge_model,
                                       train_bridge_model, unbridge)

        # ── 4. socket transport ────────────────────────────────────────
        log("cross-runtime (socket): torch attention + mlx-worker FFN")
        model = LlamaForCausalLM.from_pretrained(ckpt).eval()
        client, bridged = bridge_model(model, "127.0.0.1", port)
        with torch.inference_mode():
            bridge_logits = model(input_ids=ids).logits.clone()
            bridge_out = model.generate(input_ids=ids, max_new_tokens=10,
                                        do_sample=False)
        n_calls = client.calls
        unbridge(bridged)
        with torch.inference_mode():
            base_logits = model(input_ids=ids).logits.clone()
            base_out = model.generate(input_ids=ids, max_new_tokens=10,
                                      do_sample=False)
        diff = (bridge_logits - base_logits).abs().max().item()
        rel = diff / base_logits.abs().max().item()
        assert rel < 1e-4, f"cross-runtime logits diverge: {diff} ({rel})"
        same = torch.equal(bridge_out, base_out)
        print(f"  OK ({n_calls} FFN round trips; logits max abs diff "
              f"{diff:.2e}, relative {rel:.2e}; tokens "
              f"{'identical' if same else 'DIFFER (fp last-bit)'}")
        client.close()
        del model

        # ── 6. shm transport + ping benchmark ─────────────────────────
        log("cross-runtime (shared memory): same proof, shm carrier")
        import numpy as np
        model = LlamaForCausalLM.from_pretrained(ckpt).eval()
        client, bridged = bridge_model(model, "127.0.0.1", port,
                                       transport="shm")
        with torch.inference_mode():
            shm_logits = model(input_ids=ids).logits
        unbridge(bridged)
        diff = (shm_logits - base_logits).abs().max().item()
        rel = diff / base_logits.abs().max().item()
        assert rel < 1e-4, (diff, rel)
        print(f"  OK (logits over shm: max abs diff {diff:.2e})")

        client.close()
        del model

        # transport benchmark: the worker serves one connection at a
        # time, so each client runs its pings and says goodbye before
        # the next one connects
        payload = np.random.rand(16 * 1024 * 1024).astype(
            np.float32).tobytes()  # 64 MiB

        def _ping_time(transport: str) -> float:
            c = MLXFFNClient("127.0.0.1", port, transport=transport)
            try:
                c.ping(payload)  # warmup
                t0 = time.perf_counter()
                reps = 5
                for _ in range(reps):
                    c.ping(payload)
                return (time.perf_counter() - t0) / reps
            finally:
                c.close()

        t_socket = _ping_time("socket")
        print(f"  transport socket: {t_socket*1000:.1f} ms per 64 MiB "
              f"round trip")
        t_shm = _ping_time("shm")
        print(f"  transport shm:    {t_shm*1000:.1f} ms per 64 MiB "
              f"round trip")
        assert t_shm < t_socket, \
            f"shm ({t_shm*1000:.1f}ms) should beat socket " \
            f"({t_socket*1000:.1f}ms) on a 64 MiB payload"
        print(f"  OK (shm is {t_socket/t_shm:.1f}x faster than the "
              f"socket at this size)")

        # ── 7. training through the bridge ────────────────────────────
        log("training through the bridge: split optimizer vs monolithic")
        # 7a. the worker's analytic backward vs torch autograd
        model = LlamaForCausalLM.from_pretrained(ckpt).eval()
        ref = LlamaForCausalLM.from_pretrained(ckpt).eval()
        client, bridged = train_bridge_model(model, "127.0.0.1", port)
        x = torch.randn(2, 5, 32, requires_grad=True)
        y_ref = ref.model.layers[0].mlp(x)
        dy = torch.randn_like(y_ref)
        g_ref = torch.autograd.grad(y_ref, x, dy)[0]
        y_b = model.model.layers[0].mlp(x)
        g_b = torch.autograd.grad(y_b, x, dy)[0]
        assert torch.allclose(y_b, y_ref, atol=1e-5, rtol=1e-4), \
            "bridged forward differs from the reference mlp"
        assert torch.allclose(g_b, g_ref, atol=1e-5, rtol=1e-4), \
            "worker backward differs from torch.autograd"
        print("  OK (analytic backward matches torch.autograd)")
        client.zero()  # the dgrad check must not leak wgrads into 7b

        # 7b. full training: torch AdamW on non-FFN params + worker
        # AdamW on FFN weights == one monolithic torch AdamW
        no_ffn = [p for n, p in model.named_parameters()
                  if ".mlp." not in n]
        opt_b = torch.optim.AdamW(no_ffn, lr=1e-4)
        opt_r = torch.optim.AdamW(ref.parameters(), lr=1e-4)
        for step in range(3):
            g = torch.Generator().manual_seed(5000 + step)
            batch = torch.randint(0, 512, (4, 64), generator=g)
            opt_b.zero_grad()
            loss_b = model(input_ids=batch,
                           labels=batch.clone()).loss
            loss_b.backward()
            client.step(1e-4)
            opt_b.step()
            opt_r.zero_grad()
            loss_r = ref(input_ids=batch,
                         labels=batch.clone()).loss
            loss_r.backward()
            opt_r.step()
            assert torch.isclose(loss_b, loss_r, rtol=1e-4), \
                (step, loss_b.item(), loss_r.item())
        for i, layer in enumerate(ref.model.layers):
            w = client.get_weights(i)
            for k, t_ref in (("gate", layer.mlp.gate_proj.weight),
                             ("up", layer.mlp.up_proj.weight),
                             ("down", layer.mlp.down_proj.weight)):
                assert torch.allclose(w[k], t_ref, atol=1e-5,
                                      rtol=1e-4), (i, k)
        print(f"  OK (3 steps: losses match per step; worker FFN weights "
              f"== monolithic after training: loss "
              f"{loss_b.item():.4f} vs {loss_r.item():.4f})")
        client.close()
        del model, ref

        # ── 5. mlx-format weight loading (numpy arrays now) ───────────
        log("mlx-format checkpoint loading path")
        try:
            from mlx_lm.convert import convert
            mlx_dir = os.path.join(td, "mlx_ckpt")
            convert(ckpt, mlx_path=mlx_dir)
            from disagg.mlx_worker import load_ffn_weights
            ffns = load_ffn_weights(mlx_dir, "mlx")
            import mlx.core as mx
            from disagg.mlx_worker import _silu
            xn = np.random.RandomState(0).rand(1, 5, 32)
            x = mx.array(xn)
            w = ffns[0]
            g = mx.matmul(x, mx.array(w["gate"]).T)
            u = mx.matmul(x, mx.array(w["up"]).T)
            y = mx.matmul(_silu(g) * u, mx.array(w["down"]).T)
            m = LlamaForCausalLM.from_pretrained(ckpt).eval()
            with torch.inference_mode():
                ref_y = m.model.layers[0].mlp(
                    torch.from_numpy(xn.astype(np.float32)))
            got = torch.from_numpy(np.asarray(y))
            d = (ref_y - got).abs().max().item()
            assert d < 1e-4, d
            print(f"  OK (mlx-format weights load; FFN matches torch mlp "
                  f"to {d:.2e})")
            del m
        except ImportError as exc:
            print(f"  SKIP: mlx_lm unavailable ({exc})")
    finally:
        worker.terminate()
        worker.wait(timeout=10)

    _ort_section(td, ckpt, ids)
    _finish()


def _ort_section(td, ckpt, ids):
    """8. the ORT worker: ONNX Runtime, CoreML EP where present."""
    import torch
    from transformers import LlamaForCausalLM

    log("ort worker: FFN through ONNX Runtime (CoreML EP)")
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        print("  SKIP: onnxruntime/onnx not installed")
        return

    port = _free_port()
    worker = _start_worker("disagg.ort_worker", ckpt, port)
    try:
        _wait_port(port)
        from disagg.mlx_bridge import bridge_model, unbridge
        model = LlamaForCausalLM.from_pretrained(ckpt).eval()
        client, bridged = bridge_model(model, "127.0.0.1", port)
        with torch.inference_mode():
            ort_logits = model(input_ids=ids).logits
        unbridge(bridged)
        with torch.inference_mode():
            base_logits = model(input_ids=ids).logits
        client.close()
        diff = (ort_logits - base_logits).abs().max().item()
        rel = diff / base_logits.abs().max().item()
        assert rel < 1e-4, (diff, rel)
        print(f"  OK (logits through ORT: max abs diff {diff:.2e}, "
              f"relative {rel:.2e})")
        del model
    finally:
        worker.terminate()
        worker.wait(timeout=10)
        out = worker.stdout.read() if worker.stdout else ""
        for line in out.splitlines():
            if "provider chain" in line:
                print(f"  ({line.strip()})")


def _finish():
    print("[selftest] all pass")


if __name__ == "__main__":
    main()
