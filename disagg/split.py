"""Torch-to-torch attention/FFN disaggregation across devices.

Every transformer layer is `h += attn(norm1(h)); h += mlp(norm2(h))`. This
module keeps attention — and its KV cache, the memory-bound part of decode —
on `--attn-device`, and moves each layer's FFN (the bulk of the parameters,
the compute-bound matmuls) to `--ffn-device`, shuttling hidden states across
the boundary with forward hooks. Device names resolve through
`disagg.devices`, so cuda, rocm, mps, npu and cpu all route the same way
(wherever the local probe sees them).

    python3 -m disagg.split --model ./ckpt --attn-device cuda:0 \
        --ffn-device cuda:1 --prompt "hello" --max-new-tokens 32

The split is transparent to generate(): greedy output matches the
monolithic run — exactly when both devices are cpu, within fp tolerance
when the FFN device differs (device matmuls reorder reductions). The
shuttle's bytes and time are counted, so the disaggregation cost is a
measurement, not a guess.
"""

import argparse
import time


def log(msg: str):
    print(f"[split] {msg}", flush=True)


class Shuttle:
    """Per-module device bridge: pre-hook moves the input to `target`,
    post-hook moves the output back to `home`. Counts bytes and time."""

    def __init__(self, home: str, target: str):
        self.home = home
        self.target = target
        self.bytes_moved = 0
        self.time_s = 0.0

    def _move(self, t, dest):
        import torch
        if not isinstance(t, torch.Tensor):
            return t
        t0 = time.perf_counter()
        out = t.to(dest, non_blocking=False)
        self.time_s += time.perf_counter() - t0
        self.bytes_moved += t.numel() * t.element_size()
        return out

    def pre_hook(self, module, args):
        return tuple(self._move(a, self.target) for a in args)

    def post_hook(self, module, args, output):
        import torch
        if isinstance(output, torch.Tensor):
            return self._move(output, self.home)
        if isinstance(output, (tuple, list)):
            moved = tuple(self._move(o, self.home)
                          if isinstance(o, torch.Tensor) else o
                          for o in output)
            return moved if isinstance(output, tuple) else list(moved)
        return output


class _AggregateShuttle:
    """Sums the per-pair shuttles of a mixed (per-layer) assignment."""

    def __init__(self, shuttles):
        self.shuttles = shuttles

    @property
    def bytes_moved(self):
        return sum(s.bytes_moved for s in self.shuttles)

    @property
    def time_s(self):
        return sum(s.time_s for s in self.shuttles)


def find_decoder_layers(model):
    from .ffn import find_ffn

    for path in ("model.layers", "transformer.h", "gpt_neox.layers",
                 "transformer.blocks"):
        obj = model
        ok = True
        for attr in path.split("."):
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok:
            try:
                layers = list(obj)
            except TypeError:
                continue
            if layers and find_ffn(layers[0]) is not None:
                return layers
    raise SystemExit("ERROR: could not locate decoder layers with a "
                     "mainstream FFN on this model family")


def split_model(model, attn_device: str, ffn_device):
    """Place the residual stream (attention, norms, embeddings, lm_head) on
    attn_device and every layer's FFN on ffn_device — a single device
    string or a per-layer list (mixed assignments from the placement
    optimizer). Returns the shuttle and the bridged (layer, mlp) pairs
    — unbridge() restores them."""
    model.to(attn_device)
    layers = find_decoder_layers(model)
    pair_shuttles = []
    bridged = []
    for i, layer in enumerate(layers):
        from .ffn import find_ffn
        found = find_ffn(layer)
        if found is None:
            raise SystemExit(
                f"ERROR: {type(layer).__name__} has no mainstream FFN "
                f"module — refusing rather than mis-computing")
        mlp, _ = found
        target = ffn_device[i] if isinstance(ffn_device, list) \
            else ffn_device
        mlp.to(target)
        sh = Shuttle(attn_device, target)
        pair_shuttles.append(sh)
        mlp.register_forward_pre_hook(sh.pre_hook)
        mlp.register_forward_hook(sh.post_hook)
        bridged.append((layer, mlp))
    n_ffn = sum(p.numel() for _, m in bridged for p in m.parameters())
    n_total = sum(p.numel() for p in model.parameters())
    log(f"split: {len(bridged)} FFNs ({n_ffn/1e6:.1f}M params, "
        f"{100*n_ffn/max(n_total,1):.1f}% of the model) on {ffn_device}; "
        f"attention + residual stream on {attn_device}")
    if isinstance(ffn_device, list):
        return _AggregateShuttle(pair_shuttles), bridged
    return pair_shuttles[0], bridged


def unbridge(bridged):
    """Remove the hooks and leave the model whole (device placement stays
    wherever it is — callers move it)."""
    for _, mlp in bridged:
        for h in list(mlp._forward_hooks.keys()):
            mlp._forward_hooks.pop(h)
        for h in list(mlp._forward_pre_hooks.keys()):
            mlp._forward_pre_hooks.pop(h)


def greedy_generate(model, tokenizer, prompt: str, max_new: int, device: str):
    import torch
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(input_ids=ids, max_new_tokens=max_new,
                             do_sample=False)
    return out[0].tolist(), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="torch-format checkpoint")
    ap.add_argument("--attn-device", default="cpu",
                    help="attention, norms, embeddings, lm_head (residual "
                         "stream + KV cache)")
    ap.add_argument("--ffn-device", default="mps",
                    help="every layer's FFN")
    ap.add_argument("--prompt", default="the quick brown fox")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--no-baseline", action="store_true",
                    help="skip the monolithic comparison run")
    args = ap.parse_args()

    from .devices import resolve
    attn = resolve(args.attn_device)
    ffn = resolve(args.ffn_device)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model,
                                              trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32,
        trust_remote_code=True).eval()
    shuttle, bridged = split_model(model, attn, ffn)

    toks, wall = greedy_generate(model, tokenizer, args.prompt,
                                 args.max_new_tokens, attn)
    log(f"split generation: {len(toks)} tokens in {wall:.2f}s "
        f"({args.max_new_tokens/wall:.1f} tok/s)")
    log(f"shuttle: {shuttle.bytes_moved/2**20:.1f} MiB moved in "
        f"{shuttle.time_s*1000:.0f}ms ({100*shuttle.time_s/wall:.1f}% of "
        f"generation wall time)")
    log(f"text: {tokenizer.decode(toks)}")

    if not args.no_baseline:
        unbridge(bridged)
        model.to(attn)
        base_toks, base_wall = greedy_generate(
            model, tokenizer, args.prompt, args.max_new_tokens, attn)
        log(f"baseline (all on {attn}): {args.max_new_tokens/base_wall:.1f} "
            f"tok/s")
        if toks == base_toks:
            log("tokens: split == monolithic (exact)")
        else:
            n_diff = sum(1 for a, b in zip(toks, base_toks) if a != b)
            log(f"WARNING: {n_diff}/{len(toks)} tokens differ from the "
                f"monolithic run — different devices reorder fp reductions; "
                f"compare logits with a tolerance before trusting either")


if __name__ == "__main__":
    main()
