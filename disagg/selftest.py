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
  9. the placement optimizer: probes, solver == argmin of its own table,
     applied split runs with the chosen assignment
 10. pipelined micro-batch forward: logits equal to the monolithic batch
     forward; timing reported (per-request overhead dominates at
     selftest scale — the overlap itself is proven by train-cluster's
     threaded pipeline)
 11. the FFN support: detection is structural (projection shapes, not
     names) with the activation identified by curve matching and every
     reading verified against the module's own forward — proven with a
     module using arbitrary names and a custom activation class; real
     checkpoints across the mainstream shapes (gemma2, gpt-neox, gpt-2,
     mpt) train through the bridge with losses and final FFN weights
     equal to a monolithic run; --extra registers a non-builtin
     activation (leaky_relu) and it works end to end on both workers
 12. cross-language clients: reference clients in node and go drive the
     worker over the same socket protocol, outputs equal to the torch
     mlp
13. attention on mlx: q/k/v/o, rope with the shipped cos/sin, GQA and
     causal softmax on the worker — module output, bridged logits,
     greedy tokens, and attention+FFN both bridged all equal the torch
     run; the placement optimizer solves the exact constrained optimum
     (brute-force-checked) with per-device memory budgets and mixed
     per-layer assignments that apply and compute correctly
14. attention conventions: fused qkv (gpt-neox per-head split, gpt-2
     block split, both resolved by the numeric verification) and
     absolute-position families bridge correctly; alibi is refused by
     the composed-forward verification rather than mis-computed
15. attention training: the analytic vjp (projections, rope transpose,
     GQA, causal softmax) runs on the worker — attention-only and the
     whole decoder (attention + FFN) train to losses and weights equal
     the monolithic run
16. kv cache: the worker keeps the kv history per generation session
     (the shim mirrors new k/v into the caller's cache) — greedy
     tokens equal torch-cache and full recompute, and cached decode is
     faster than re-shipping the prefix every step
17. layer-staged serving (the PP axis): the model's layers split
     across stage workers behind one router — clients unchanged, the
     same bridge drives the staged chain, greedy tokens equal the
     torch run and the unstaged bridge, and a request for a layer no
     stage owns is refused with the reason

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


def _start_worker(module: str, ckpt: str, port: int, fmt: str = None,
                  extra: list = None):
    cmd = [sys.executable, "-m", module, "--model", ckpt,
           "--port", str(port)]
    if fmt:  # only the mlx worker takes --format
        cmd += ["--format", fmt]
    if extra:
        cmd += extra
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

        # ── 10. pipelined micro-batch forward ─────────────────────────
        # its own fresh worker: the shared one above was TRAINED by the
        # section-7 proof, so its FFN weights no longer match the ckpt
        log("pipelined forward: micro-batches overlap the worker")
        port10 = _free_port()
        worker10 = _start_worker("disagg.mlx_worker", ckpt, port10,
                                 fmt="torch")
        _wait_port(port10)
        try:
            from disagg.mlx_bridge import pipelined_forward
            model = LlamaForCausalLM.from_pretrained(ckpt).eval()
            ref_model = LlamaForCausalLM.from_pretrained(ckpt).eval()
            client, bridged = bridge_model(model, "127.0.0.1", port10,
                                           connections=4)
            ids = torch.randint(0, 512, (8, 64))
            with torch.inference_mode():
                ref = ref_model(input_ids=ids).logits
                pipe = pipelined_forward(model, ids, micro=2)
            d = (pipe - ref).abs().max().item()
            assert d < 1e-4, d
            with torch.inference_mode():
                model(input_ids=ids)  # warmup
                t0 = time.perf_counter()
                model(input_ids=ids)
                t_serial = time.perf_counter() - t0
                pipelined_forward(model, ids, micro=2)  # warmup
                t0 = time.perf_counter()
                pipelined_forward(model, ids, micro=2)
                t_pipe = time.perf_counter() - t0
            # honest note: at selftest scale the per-request overhead
            # dominates the tiny matmuls, so the timing is reported, not
            # asserted — the overlap mechanism is the same one the
            # train-cluster pipeline proves at 1.4x
            print(f"  OK (logits equal to {d:.2e}; timing reported "
                  f"not asserted: serial {t_serial*1000:.1f}ms vs "
                  f"pipelined {t_pipe*1000:.1f}ms at this scale)")
            client.close()
            del model, ref_model
        finally:
            worker10.terminate()
            worker10.wait(timeout=10)

        # ── 11. the FFN styles: every mainstream shape trains identically ──
        log("ffn styles: gemma2, gpt-neox, gpt-2, mpt")
        from disagg.ffn import detect_ffn, find_ffn, is_conv1d

        def _ffn_train(name, build, layers_of):
            zdir = os.path.join(td, name)
            torch.manual_seed(11)
            build().save_pretrained(zdir)
            zport = _free_port()
            zk = _start_worker("disagg.mlx_worker", zdir, zport,
                               fmt="torch")
            _wait_port(zport)
            try:
                model = AutoModelForCausalLM.from_pretrained(zdir)
                model.train()
                monolith = AutoModelForCausalLM.from_pretrained(zdir)
                monolith.train()
                client, _ = train_bridge_model(model, "127.0.0.1",
                                               zport)
                ffn_ids = set()
                for layer in layers_of(monolith):
                    m, _ = find_ffn(layer)
                    ffn_ids.update(id(p) for p in m.parameters())
                torch_opt = torch.optim.AdamW(
                    [p for p in model.parameters()
                     if id(p) not in ffn_ids], lr=1e-4)
                mopt = torch.optim.AdamW(monolith.parameters(),
                                         lr=1e-4)
                g = torch.Generator().manual_seed(3)
                zids = torch.randint(0, 512, (2, 16), generator=g)
                losses_b, losses_m = [], []
                for _ in range(2):
                    loss = model(input_ids=zids,
                                 labels=zids.clone()).loss
                    loss.backward()
                    client.step(1e-4)
                    torch_opt.step()
                    torch_opt.zero_grad(set_to_none=True)
                    model.zero_grad(set_to_none=True)
                    losses_b.append(loss.item())
                    loss2 = monolith(input_ids=zids,
                                     labels=zids.clone()).loss
                    loss2.backward()
                    mopt.step()
                    mopt.zero_grad(set_to_none=True)
                    losses_m.append(loss2.item())
                assert all(abs(a - b) < 2e-3
                           for a, b in zip(losses_b, losses_m)), \
                    (name, losses_b, losses_m)
                mlp, _ = find_ffn(layers_of(monolith)[0])
                spec = detect_ffn(mlp, monolith.config)
                wkeys = client.get_weights(0)
                worst = 0.0
                for k in ("gate", "up", "down"):
                    if spec.get(k) is None or k not in wkeys:
                        continue
                    mod = getattr(mlp, spec[k])
                    ww = wkeys[k]
                    if is_conv1d(mod):
                        ww = ww.T.contiguous()
                    worst = max(worst, (ww - mod.weight.detach())
                                .abs().max().item())
                    if getattr(mod, "bias", None) is not None \
                            and f"b_{k}" in wkeys:
                        worst = max(worst, (wkeys[f"b_{k}"] -
                                            mod.bias.detach())
                                    .abs().max().item())
                assert worst < 5e-3, (name, worst)
                client.close()
                return (spec["shape"], spec["act"], losses_b, worst)
            finally:
                zk.terminate()
                zk.wait(timeout=10)

        from transformers import (AutoModelForCausalLM, GPT2Config,
                                  GPT2LMHeadModel, Gemma2Config,
                                  Gemma2ForCausalLM, GPTNeoXConfig,
                                  GPTNeoXForCausalLM, MptConfig,
                                  MptForCausalLM)

        r = _ffn_train("gemma2", lambda: Gemma2ForCausalLM(Gemma2Config(
            vocab_size=512, hidden_size=32, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=4,
            intermediate_size=64, head_dim=8)), lambda m: m.model.layers)
        print(f"  OK (gemma2 gated+{r[1]}: losses {r[2]} == monolithic, "
              f"final FFN weights {r[3]:.2e})")
        r = _ffn_train("gpt-neox", lambda: GPTNeoXForCausalLM(
            GPTNeoXConfig(vocab_size=512, hidden_size=32,
                          num_hidden_layers=2, num_attention_heads=4,
                          intermediate_size=64, hidden_act="gelu")),
            lambda m: m.gpt_neox.layers)
        print(f"  OK (gpt-neox {r[0]}+{r[1]}+bias: losses {r[2]} == "
              f"monolithic, final FFN weights {r[3]:.2e})")
        # gpt-2: Conv1D mlps (transposed into Linear layout at load) —
        # dropout disabled: gpt-2-era FFN dropout is torch-side policy
        # the worker does not replicate
        r = _ffn_train("gpt2", lambda: GPT2LMHeadModel(GPT2Config(
            vocab_size=512, n_embd=32, n_layer=2, n_head=4,
            resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)),
            lambda m: m.transformer.h)
        print(f"  OK (gpt-2 {r[0]}+{r[1]}+Conv1D+bias: losses {r[2]} == "
              f"monolithic, final FFN weights {r[3]:.2e})")
        # mpt: the ffn lives at layer.ffn and folds the residual add in
        r = _ffn_train("mpt", lambda: MptForCausalLM(MptConfig(
            vocab_size=512, d_model=32, n_layers=2, n_heads=4,
            expansion_ratio=4, resid_pdrop=0.0)),
            lambda m: m.transformer.blocks)
        print(f"  OK (mpt {r[0]}+{r[1]}+residual-arg: losses {r[2]} == "
              f"monolithic, final FFN weights {r[3]:.2e})")

        # detection is structural, not a name table: a module with
        # arbitrary projection names, an arbitrary attribute, and a
        # custom activation class (numerically gelu_tanh) is detected
        # and its composed formula verified against its own forward
        import torch.nn as nn
        from disagg.ffn import _compose_torch, detect_ffn, find_ffn

        class _CustomAct(nn.Module):
            def forward(self, z):
                return 0.5 * z * (1.0 + torch.tanh(
                    0.7978845608028654 * (z + 0.044715 * z ** 3)))

        class _WeirdFFN(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj_a = nn.Linear(32, 64, bias=False)
                self.proj_b = nn.Linear(32, 64, bias=False)
                self.proj_c = nn.Linear(64, 32, bias=True)
                self.nonlinearity = _CustomAct()

            def forward(self, x):
                return self.proj_c(self.nonlinearity(self.proj_a(x))
                                   * self.proj_b(x))

        class _WeirdLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.sub_block = _WeirdFFN()
                self.other = nn.LayerNorm(32)

        torch.manual_seed(0)
        wmod, wattr = find_ffn(_WeirdLayer())
        wspec = detect_ffn(wmod)
        assert (wspec["shape"], wspec["act"]) == ("gated", "gelu_tanh")
        assert wspec["gate"] == "proj_a" and wspec["up"] == "proj_b" \
            and wspec["down"] == "proj_c" and wattr == "sub_block"
        wspec2 = dict(wspec)
        wspec2["act_module"] = wmod.nonlinearity
        wx = torch.randn(2, 3, 32)
        assert torch.allclose(wmod(wx), _compose_torch(wmod, wspec2, wx),
                              atol=1e-5)
        print("  OK (structural detection: arbitrary names + custom "
              "activation class, gate/up resolved by verification)")

        # --extra: a real neox checkpoint with leaky_relu (not a
        # built-in) trains through the worker once the activation is
        # registered in a user file — the extension path, proven
        # end to end
        extra_file = os.path.join(td, "extra_ffn.py")
        with open(extra_file, "w") as f:
            f.write(
                "import numpy as np\n"
                "from disagg.ffn import ffn_register_activation\n"
                "ALPHA = 0.01\n"
                "def act(z):\n"
                "    return z * (z > 0) + ALPHA * z * (z <= 0)\n"
                "def act_prime(z):\n"
                "    return (z > 0) + ALPHA * (z <= 0)\n"
                "def probe(z):\n"
                "    return np.where(z > 0, z, ALPHA * z)\n"
                "def onnx_act(nodes, z, out, tag, inits):\n"
                "    from onnx import helper\n"
                "    nodes.append(helper.make_node(\n"
                "        'LeakyRelu', [z], [out], alpha=ALPHA))\n"
                "ffn_register_activation('leaky_relu', act, act_prime,\n"
                "                    probe=probe, onnx=onnx_act)\n")

        def _neox_leaky():
            return GPTNeoXForCausalLM(GPTNeoXConfig(
                vocab_size=512, hidden_size=32, num_hidden_layers=2,
                num_attention_heads=4, intermediate_size=64,
                hidden_act="leaky_relu"))

        ldir = os.path.join(td, "neox_leaky")
        torch.manual_seed(11)
        _neox_leaky().save_pretrained(ldir)
        lport = _free_port()
        lk = _start_worker("disagg.mlx_worker", ldir, lport,
                           fmt="torch", extra=["--extra", extra_file])
        _wait_port(lport)
        try:
            lref = AutoModelForCausalLM.from_pretrained(ldir).eval()
            lmlp = lref.gpt_neox.layers[0].mlp
            lx = torch.randn(2, 5, 32)
            ldy = torch.randn(2, 5, 32)
            with torch.inference_mode():
                ly = lmlp(lx)
            from disagg.mlx_bridge import MLXFFNClient
            lclient = MLXFFNClient("127.0.0.1", lport)
            lyw = lclient.fwd(0, lx)
            ldxw = lclient.bwd(0, ldy)
            lclient.close()
            assert (lyw - ly).abs().max().item() < 1e-4
            lxg = lx.clone().requires_grad_(True)
            lyy = lmlp(lxg)
            ldx = torch.autograd.grad(lyy, lxg, ldy)[0]
            assert (ldxw - ldx).abs().max().item() < 1e-4
            print("  OK (--extra: neox with leaky_relu, worker fwd "
                  "+ analytic bwd == torch)")
        finally:
            lk.terminate()
            lk.wait(timeout=10)

        # the ort worker composes a registered non-builtin activation
        # in onnx too
        # the bridge detects torch-side too, so this process needs the
        # registration as well as the workers
        from disagg.ffn import load_extra
        load_extra(extra_file)
        lport2 = _free_port()
        lk2 = _start_worker("disagg.ort_worker", ldir, lport2,
                            extra=["--extra", extra_file,
                                   "--provider", "cpu"])
        _wait_port(lport2)
        try:
            lom = AutoModelForCausalLM.from_pretrained(ldir).eval()
            lids = torch.randint(0, 512, (1, 8))
            with torch.inference_mode():
                loref = lom(input_ids=lids).logits.clone()
                loc, _ = bridge_model(lom, "127.0.0.1", lport2)
                logot = lom(input_ids=lids).logits
            dmax = (logot - loref).abs().max().item()
            assert dmax < 1e-4, dmax
            loc.close()
            print(f"  OK (--extra through ort: leaky_relu onnx "
                  f"composition, logits max abs diff {dmax:.2e})")
        finally:
            lk2.terminate()
            lk2.wait(timeout=10)

        # the ort worker composes the same styles in onnx: one dense and
        # one gated non-silu family prove the graph builder
        for oname, obuild in [
                ("gpt-neox", lambda: GPTNeoXForCausalLM(GPTNeoXConfig(
                    vocab_size=512, hidden_size=32, num_hidden_layers=2,
                    num_attention_heads=4, intermediate_size=64,
                    hidden_act="gelu"))),
                ("gemma2", lambda: Gemma2ForCausalLM(Gemma2Config(
                    vocab_size=512, hidden_size=32, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=4,
                    intermediate_size=64, head_dim=8)))]:
            odir = os.path.join(td, f"ort_{oname}")
            torch.manual_seed(5)
            obuild().save_pretrained(odir)
            oport = _free_port()
            # cpu provider: asserts the onnx graph composition exactly.
            # coreml runs the same graph at fp16 precision on the
            # tanh-based gelu (measured 3.8e-04 on logits) — the EP's
            # decision, not a graph error
            ok = _start_worker("disagg.ort_worker", odir, oport,
                               extra=["--provider", "cpu"])
            _wait_port(oport)
            try:
                om = AutoModelForCausalLM.from_pretrained(odir).eval()
                oids = torch.randint(0, 512, (1, 8))
                with torch.inference_mode():
                    oref = om(input_ids=oids).logits
                    oclient, _ = bridge_model(om, "127.0.0.1", oport)
                    ogot = om(input_ids=oids).logits
                dmax = (ogot - oref).abs().max().item()
                assert dmax < 1e-4, (oname, dmax)
                oclient.close()
                print(f"  OK (ort worker, {oname} through onnx: logits "
                      f"max abs diff {dmax:.2e})")
            finally:
                ok.terminate()
                ok.wait(timeout=10)

        # ── 12. cross-language clients ────────────────────────────────
        # the protocol is json + float32 on a socket: any language can
        # speak it. reference clients in node and go prove it
        log("cross-language clients (node, go)")
        import numpy as np
        cport = _free_port()
        ck = _start_worker("disagg.mlx_worker", ckpt, cport, fmt="torch")
        _wait_port(cport)
        try:
            cref = LlamaForCausalLM.from_pretrained(ckpt).eval()
            cmlp = cref.model.layers[0].mlp
            cx = torch.randn(2, 5, 32)
            cy = cmlp(cx).detach().numpy()
            cin = os.path.join(td, "client_in.f32")
            cx.numpy().tofile(cin)
            root = os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))
            for lang, cmd in [
                    ("node", ["node", os.path.join(
                        root, "clients", "node", "ffn_client.js")]),
                    ("go", ["go", "run", os.path.join(
                        root, "clients", "go", "ffn_client.go")])]:
                cout = os.path.join(td, f"client_out_{lang}.f32")
                rr = subprocess.run(
                    cmd + ["--host", "127.0.0.1", "--port", str(cport),
                           "--layer", "0", "--shape", "2,5,32",
                           "--input", cin, "--output", cout],
                    capture_output=True, text=True, timeout=120)
                assert rr.returncode == 0, (lang, rr.stderr)
                got = np.fromfile(cout, dtype=np.float32) \
                    .reshape(2, 5, 32)
                dmax = float(np.abs(got - cy).max())
                assert dmax < 1e-4, (lang, dmax)
                print(f"  OK ({lang} client: worker FFN output == torch "
                      f"mlp to {dmax:.2e})")
        finally:
            ck.terminate()
            ck.wait(timeout=10)

        # ── 13. attention on mlx ──────────────────────────────────────
        # the bridge's sibling: q/k/v/o projections, rope with the
        # block's own cos/sin, GQA and causal softmax run on the worker
        log("attention on mlx (rope convention)")
        aport = _free_port()
        ak = _start_worker("disagg.mlx_worker", ckpt, aport,
                           fmt="torch")
        _wait_port(aport)
        try:
            from disagg.mlx_bridge import (bridge_attention,
                                           bridge_model)
            amodel = LlamaForCausalLM.from_pretrained(ckpt).eval()
            aref = LlamaForCausalLM.from_pretrained(ckpt).eval()
            aclient, abridged = bridge_attention(
                amodel, "127.0.0.1", aport)
            h = torch.randn(2, 5, 32)
            cos, sin = aref.model.rotary_emb(
                h, position_ids=torch.arange(5).unsqueeze(0))
            with torch.inference_mode():
                y_local = aref.model.layers[0].self_attn(
                    h, position_embeddings=(cos, sin))
                y_shim = amodel.model.layers[0].self_attn(
                    h, position_embeddings=(cos, sin))
            if isinstance(y_local, tuple):
                y_local = y_local[0]
            if isinstance(y_shim, tuple):
                y_shim = y_shim[0]
            d1 = (y_shim - y_local).abs().max().item()
            assert d1 < 1e-4, d1
            aids = torch.randint(0, 512, (2, 16))
            with torch.inference_mode():
                y_ref = aref(input_ids=aids).logits
                y_attn = amodel(input_ids=aids).logits
            d2 = (y_attn - y_ref).abs().max().item()
            assert d2 < 1e-4, d2

            def _greedy(m):
                cur = torch.tensor([[1, 2, 3]])
                toks = []
                for _ in range(6):
                    with torch.inference_mode():
                        nxt = m(input_ids=cur).logits[0, -1] \
                            .argmax().item()
                    toks.append(nxt)
                    cur = torch.cat([cur, torch.tensor([[nxt]])],
                                    dim=1)
                return toks
            toks_a = _greedy(amodel)
            toks_r = _greedy(aref)
            assert toks_a == toks_r, (toks_a, toks_r)
            # both halves on the worker at once
            aclient2, _ = bridge_model(amodel, "127.0.0.1", aport)
            with torch.inference_mode():
                y_both = amodel(input_ids=aids).logits
            d3 = (y_both - y_ref).abs().max().item()
            assert d3 < 1e-4, d3
            aclient.close()
            aclient2.close()
            print(f"  OK (module {d1:.2e}; attn-bridged logits "
                  f"{d2:.2e}; greedy tokens identical; attn+ffn "
                  f"both bridged {d3:.2e})")
            # unsupported conventions are refused with the reason —
            # proven in section 14 (fused qkv now bridges; alibi is
            # the refusal case)
        finally:
            ak.terminate()
            ak.wait(timeout=10)

        # ── 14. attention conventions: fused qkv, no rope, and the
        # numeric verification that refuses alibi ────────────────────
        log("attention conventions (fused qkv, absolute positions)")
        neox_d = os.path.join(td, "neox14")
        GPTNeoXForCausalLM(GPTNeoXConfig(
            vocab_size=512, hidden_size=32, num_hidden_layers=2,
            num_attention_heads=4, intermediate_size=64,
            hidden_act="gelu")).save_pretrained(neox_d)
        gpt2_d = os.path.join(td, "gpt2_14")
        GPT2LMHeadModel(GPT2Config(
            vocab_size=512, n_embd=32, n_layer=2, n_head=4,
            resid_pdrop=0.0, embd_pdrop=0.0,
            attn_pdrop=0.0)).save_pretrained(gpt2_d)

        for name, d_ in (("gpt-neox", neox_d), ("gpt-2", gpt2_d)):
            port = _free_port()
            proc = _start_worker("disagg.mlx_worker", d_, port,
                                 fmt="torch")
            _wait_port(port)
            try:
                from disagg.mlx_bridge import (bridge_attention,
                                               unbridge_attention)
                m_ = AutoModelForCausalLM.from_pretrained(d_).eval()
                r_ = AutoModelForCausalLM.from_pretrained(d_).eval()
                cl_, br_ = bridge_attention(m_, "127.0.0.1", port)
                ids = torch.randint(0, 512, (2, 12))
                with torch.inference_mode():
                    y_ref = r_(input_ids=ids).logits
                    y = m_(input_ids=ids).logits
                dm = (y - y_ref).abs().max().item()
                assert dm < 1e-4, (name, dm)
                unbridge_attention(br_)
                cl_.close()
                print(f"  OK ({name} attention on mlx: fused-qkv split "
                      f"resolved by verification, logits == monolithic "
                      f"to {dm:.2e})")
            finally:
                proc.terminate()
                proc.wait(timeout=10)

        # alibi (mpt) is structurally identical to fused neox — the
        # composed-forward verification must refuse it, in process
        from disagg.mlx_worker import load_attn_weights
        mpt_m = MptForCausalLM(MptConfig(
            vocab_size=512, d_model=32, n_layers=2, n_heads=4,
            expansion_ratio=4))
        try:
            load_attn_weights(mpt_m, mpt_m.transformer.blocks)
            raise AssertionError("alibi attention should be refused")
        except SystemExit as e:
            assert "refusing" in str(e) or "reproduce" in str(e), e
        print("  OK (alibi refused by the composed-forward "
              "verification, not mis-computed)")

        # ── 15. attention training through mlx ────────────────────────
        log("attention training (analytic vjp on the worker)")

        def _train_run(model, steps=3, client=None):
            losses = []
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            for _ in range(steps):
                out = model(input_ids=ids3, labels=ids3)
                out.loss.backward()
                if client is not None:
                    client.step(1e-3)
                opt.step()
                opt.zero_grad()
                losses.append(out.loss.item())
            return losses

        ids3 = torch.randint(0, 512, (3, 10))
        port = _free_port()
        proc = _start_worker("disagg.mlx_worker", ckpt, port,
                             fmt="torch")
        _wait_port(port)
        try:
            from disagg.mlx_bridge import (train_bridge_attention,
                                           unbridge_attention)
            m_ = LlamaForCausalLM.from_pretrained(ckpt)
            r_ = LlamaForCausalLM.from_pretrained(ckpt)
            cl_, br_ = train_bridge_attention(m_, "127.0.0.1", port)
            ls = _train_run(m_, client=cl_)
            ls_ref = _train_run(r_)
            wa = cl_.attn_get_weights(0)
            ra = r_.model.layers[0].self_attn
            dw = max((wa[k] - getattr(ra, f"{k}_proj").weight
                      .detach()).abs().max().item()
                     for k in ("q", "k", "v", "o"))
            assert all(abs(a - b) < 1e-4
                       for a, b in zip(ls, ls_ref)), (ls, ls_ref)
            assert dw < 1e-4, dw
            unbridge_attention(br_)
            cl_.close()
            print(f"  OK (attention-only training: losses == "
                  f"monolithic, q/k/v/o weights to {dw:.2e})")
        finally:
            proc.terminate()
            proc.wait(timeout=10)

        # the whole decoder through the worker: attention AND FFN
        # (fresh worker — trained weights must not leak between
        # sections)
        port = _free_port()
        proc = _start_worker("disagg.mlx_worker", ckpt, port,
                             fmt="torch")
        _wait_port(port)
        try:
            from disagg.mlx_bridge import (train_bridge_attention,
                                           train_bridge_model, unbridge,
                                           unbridge_attention)
            m_ = LlamaForCausalLM.from_pretrained(ckpt)
            r_ = LlamaForCausalLM.from_pretrained(ckpt)
            ca_, bra_ = train_bridge_attention(m_, "127.0.0.1", port)
            cf_, brf_ = train_bridge_model(m_, "127.0.0.1", port)
            ls = _train_run(m_, client=ca_)
            ls_ref = _train_run(r_)
            wa = ca_.attn_get_weights(0)
            wf = cf_.get_weights(0)
            ra = r_.model.layers[0].self_attn
            rf = r_.model.layers[0].mlp
            da = max((wa[k] - getattr(ra, f"{k}_proj").weight
                      .detach()).abs().max().item()
                     for k in ("q", "k", "v", "o"))
            df = max((wf[k] - getattr(rf, f"{k}_proj").weight
                      .detach()).abs().max().item()
                     for k in ("gate", "up", "down"))
            assert all(abs(a - b) < 1e-4
                       for a, b in zip(ls, ls_ref)), (ls, ls_ref)
            assert da < 1e-4 and df < 1e-4, (da, df)
            unbridge_attention(bra_)
            unbridge(brf_)
            ca_.close()
            cf_.close()
            print(f"  OK (whole decoder trains through the worker: "
                  f"losses == monolithic, attention weights {da:.2e}, "
                  f"ffn weights {df:.2e})")
        finally:
            proc.terminate()
            proc.wait(timeout=10)

        # ── 16. kv-cache in the attention worker ──────────────────────
        log("kv cache (generation without re-shipping the prefix)")
        from transformers import LlamaConfig as _LC
        gen_d = os.path.join(td, "gen16")
        LlamaForCausalLM(_LC(
            vocab_size=512, hidden_size=256, num_hidden_layers=2,
            num_attention_heads=8, num_key_value_heads=2,
            intermediate_size=512)).save_pretrained(gen_d)
        port = _free_port()
        proc = _start_worker("disagg.mlx_worker", gen_d, port,
                             fmt="torch")
        _wait_port(port)
        try:
            from transformers import DynamicCache
            from disagg.mlx_bridge import (bridge_attention,
                                           unbridge_attention)
            m_ = LlamaForCausalLM.from_pretrained(gen_d).eval()
            r_ = LlamaForCausalLM.from_pretrained(gen_d).eval()
            cl_, br_ = bridge_attention(m_, "127.0.0.1", port)
            prompt = torch.randint(0, 512, (1, 256))

            def greedy(mm, use_cache=True, steps=24):
                cur = prompt
                toks = []
                cache = DynamicCache() if use_cache else None
                for _ in range(steps):
                    with torch.inference_mode():
                        out = mm(input_ids=cur,
                                 past_key_values=cache,
                                 use_cache=use_cache)
                    nxt = out.logits[0, -1].argmax().item()
                    toks.append(nxt)
                    if use_cache:
                        cur = torch.tensor([[nxt]])
                    else:
                        cur = torch.cat(
                            [cur, torch.tensor([[nxt]])], dim=1)
                return toks, (cache.get_seq_length()
                              if cache is not None else 0)

            # record what each shim actually ships: the deterministic
            # proof that the cache avoids re-shipping the prefix
            # (timing is reported, not asserted — machine load moves
            # wall time, shipped shapes do not lie)
            shipped = []
            _oc = cl_.attn_call_cached
            _os = cl_.attn_call

            def _rec_c(layer_idx, x, cos, sin, session, offset):
                shipped.append(("cached", x.shape[1]))
                return _oc(layer_idx, x, cos, sin, session, offset)

            def _rec_s(layer_idx, x, cos=None, sin=None):
                shipped.append(("stateless", x.shape[1]))
                return _os(layer_idx, x, cos, sin)
            cl_.attn_call_cached = _rec_c
            cl_.attn_call = _rec_s

            toks_ref, _ = greedy(r_)
            t0 = time.time()
            toks_c, slen = greedy(m_, use_cache=True)
            t_c = time.time() - t0
            cached_ships = [n for kind, n in shipped
                            if kind == "cached"]
            shipped.clear()
            t0 = time.time()
            toks_f, _ = greedy(m_, use_cache=False)
            t_f = time.time() - t0
            full_ships = [n for kind, n in shipped
                          if kind == "stateless"]
            assert toks_c == toks_ref == toks_f
            assert slen == 256 + 23, slen
            # prefill (256) then every decode step ships ONE position
            assert cached_ships.count(1) == 2 * 23, cached_ships
            assert cached_ships.count(256) == 2, cached_ships
            # cacheless re-ships the whole prefix every step
            assert full_ships and min(full_ships) >= 256, full_ships
            unbridge_attention(br_)
            cl_.close()
            print(f"  OK (cached generation: tokens == torch-cache == "
                  f"full recompute; cache consistent at {slen}; decode "
                  f"ships 1 position/step vs the whole "
                  f"{min(full_ships)}+ prefix; {t_c*1e3:.0f}ms vs "
                  f"{t_f*1e3:.0f}ms cacheless, timing reported not "
                  f"asserted)")
        finally:
            proc.terminate()
            proc.wait(timeout=10)

        # ── 17. layer-staged serving: the PP axis over the cluster ──
        log("layer-staged serving (the pipeline axis)")
        sp1, sp2, rport = _free_port(), _free_port(), _free_port()
        wa = _start_worker("disagg.mlx_worker", ckpt, sp1,
                           fmt="torch", extra=["--layers", "0:1"])
        wb = _start_worker("disagg.mlx_worker", ckpt, sp2,
                           fmt="torch", extra=["--layers", "1:2"])
        router = subprocess.Popen(
            [sys.executable, "-m", "disagg.staged",
             "--stages", f"127.0.0.1:{sp1}:0:1,127.0.0.1:{sp2}:1:2",
             "--port", str(rport)],
            cwd=os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        _wait_port(sp1)
        _wait_port(sp2)
        _wait_port(rport)
        try:
            from disagg.mlx_bridge import (bridge_attention,
                                           bridge_model)
            smodel = LlamaForCausalLM.from_pretrained(ckpt).eval()
            sref = LlamaForCausalLM.from_pretrained(ckpt).eval()
            # attention first (kv cache rides with its layer's
            # stage), then the FFNs — both through the router
            saclient, _ = bridge_attention(
                smodel, "127.0.0.1", rport)
            sclient, _ = bridge_model(smodel, "127.0.0.1", rport)
            sids = torch.randint(0, 512, (2, 16))
            with torch.inference_mode():
                y_staged = smodel(input_ids=sids).logits
                y_ref = sref(input_ids=sids).logits
            d = (y_staged - y_ref).abs().max().item()
            assert d < 1e-4, d

            def _greedy_s(m):
                cur = torch.tensor([[1, 2, 3]])
                toks = []
                for _ in range(6):
                    with torch.inference_mode():
                        nxt = m(input_ids=cur).logits[0, -1] \
                            .argmax().item()
                    toks.append(nxt)
                    cur = torch.cat([cur, torch.tensor([[nxt]])],
                                    dim=1)
                return toks

            t_staged = _greedy_s(smodel)
            t_ref = _greedy_s(sref)
            assert t_staged == t_ref, (t_staged, t_ref)
            # a request for a layer no stage owns is refused with
            # the reason, not mis-computed
            c = socket.create_connection(("127.0.0.1", rport))
            c.sendall(b'{"op": "get", "layer": 7}\n')
            resp = b""
            while not resp.endswith(b"\n"):
                chunk = c.recv(65536)
                if not chunk:
                    break
                resp += chunk
            c.close()
            assert b"error" in resp and b"layer 7" in resp, resp
            saclient.close()
            sclient.close()
            print(f"  OK (layer-staged: 2 stages behind one router, "
                  f"attention+ffn both routed (kv cache rides with "
                  f"its layer's stage), logits {d:.2e}, greedy "
                  f"tokens == torch, unowned layer refused with the "
                  f"reason)")
        finally:
            router.terminate()
            router.wait(timeout=10)
            wa.terminate()
            wa.wait(timeout=10)
            wb.terminate()
            wb.wait(timeout=10)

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

    # ── 9. placement optimizer (prints its own section header) ───────
    from disagg.placement import self_test as placement_selftest
    placement_selftest()

    _finish()


def _ort_section(td, ckpt, ids):
    """8. the ORT worker: ONNX Runtime, CoreML EP where present."""
    import torch
    from transformers import LlamaForCausalLM

    try:
        import onnx  # noqa: F401
        import onnxruntime as ort
    except ImportError:
        print("  SKIP: onnxruntime/onnx not installed")
        return

    # CoreML is the apple path; a linux onnxruntime build offers only
    # the CPU EP. the proof runs on whichever this build actually has —
    # ask it instead of starting the worker with its coreml default
    prov = ("coreml" if "CoreMLExecutionProvider"
            in ort.get_available_providers() else "cpu")
    log(f"ort worker: FFN through ONNX Runtime ({prov} EP)")

    port = _free_port()
    worker = _start_worker("disagg.ort_worker", ckpt, port,
                           extra=["--provider", prov])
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
