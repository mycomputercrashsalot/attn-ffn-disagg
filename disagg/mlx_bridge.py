"""The torch side of the split: route every mlp call to a worker process,
for inference and for training.

mlx is single-device within a process, so it cannot simply be one side of
a torch device split — instead each layer's `mlp` module is REPLACED by a
shim that serializes the hidden states, ships them to a worker
(disagg.mlx_worker, or disagg.ort_worker), and returns the FFN output
computed there. Attention, the residual stream and the KV cache stay in
torch, on whatever torch device you placed them.

Two shims:

  bridge_model        inference: plain calls, counts bytes and rpc time
  train_bridge_model  training: a torch autograd function — forward ships
                      x, backward ships dy and returns dx, so gradients
                      flow through the worker. weight gradients accumulate
                      ON the worker and its step() applies AdamW there:
                      torch optimizes everything except the FFN weights,
                      the worker optimizes those. the selftest proves the
                      split-optimizer run matches a monolithic one.

Transport: socket (default) or POSIX shared memory
(transport="shm") — same framing either way, see disagg.serve / disagg.shm.

    client, bridged = train_bridge_model(model, host, port)
    out = model(input_ids=ids, labels=ids)
    out.loss.backward()
    client.step(lr)                 # FFN weights, worker side
    torch_opt.step()                # everything else, torch side
    unbridge(bridged)               # restore the original torch mlps
"""

import itertools
import weakref
import json
import socket
import time

import torch


def log(msg: str):
    print(f"[mlx_bridge] {msg}", flush=True)


class MLXFFNClient:
    """A pool of connections to a worker (one by default; pass
    connections=k for the pipelined forward, so k chunks are in flight
    at once — each connection is used by one thread at a time).
    fwd/bwd/step/get/ping speak the disagg.serve protocol; call() is the
    inference fast path. Counts bytes and rpc time per call so the split
    cost stays a measurement."""

    def __init__(self, host: str, port: int, transport: str = "socket",
                 shm_size: int = 256 * 1024 * 1024, connections: int = 1):
        import threading

        self.host = host
        self.port = port
        self._transport = transport
        self._shm_size = shm_size
        self._cond = threading.Condition()
        self.bytes_moved = 0
        self.time_s = 0.0
        self.calls = 0
        self._conns = [self._connect_one() for _ in range(connections)]
        self._free = list(self._conns)

    def _connect_one(self) -> dict:
        sock = socket.create_connection((self.host, self.port),
                                        timeout=120)
        if self._transport == "shm":
            from .shm import ShmChannel
            channel = ShmChannel(self._shm_size).connect(sock)
        else:
            channel = None
        return {"sock": sock, "channel": channel}

    def _call_on(self, conn: dict, payload: bytes) -> bytes:
        t0 = time.perf_counter()
        if conn["channel"] is not None:
            resp = conn["channel"].call(payload)
        else:
            from .serve import ConnReader
            reader = conn.setdefault(
                "reader", ConnReader(conn["sock"]))
            conn["sock"].sendall(payload)
            line = reader.line()
            if line is None:
                raise ConnectionError("worker closed mid-header")
            req = json.loads(line)
            if "error" in req:
                raise RuntimeError(f"worker: {req['error']}")
            n = 0
            for shape in req.get("tensors", []):
                m = 1
                for d in shape:
                    m *= d
                n += m * 4
            body = reader.exact(n) if n else b""
            resp = line + body
        self.time_s += time.perf_counter() - t0
        self.bytes_moved += 2 * len(payload)
        self.calls += 1
        return resp

    def _call_raw(self, payload: bytes) -> bytes:
        with self._cond:
            while not self._free:
                self._cond.wait()
            conn = self._free.pop()
        try:
            return self._call_on(conn, payload)
        finally:
            with self._cond:
                self._free.append(conn)
                self._cond.notify()

    @staticmethod
    def _parse(resp: bytes):
        hdr, _, body = resp.partition(b"\n")
        req = json.loads(hdr)
        if "error" in req:
            raise RuntimeError(f"worker: {req['error']}")
        import numpy as np
        tensors = []
        off = 0
        for shape in req["tensors"]:
            m = 1
            for d in shape:
                m *= d
            n = m * 4
            tensors.append(torch.from_numpy(
                np.frombuffer(body, dtype="<f4", count=m,
                              offset=off).copy().reshape(shape)))
            off += n
        return tensors

    @staticmethod
    def _frame(req: dict, tensor=None) -> bytes:
        import numpy as np
        out = json.dumps(req).encode() + b"\n"
        if tensor is not None:
            out += tensor.detach().cpu().numpy().astype(
                np.float32, copy=False).tobytes()
        return out

    @staticmethod
    def _frame_multi(req: dict, tensors) -> bytes:
        """Header + several concatenated float32 tensors (attention
        ships x, cos, sin)."""
        import numpy as np
        body = b""
        for t in tensors:
            body += t.detach().cpu().numpy().astype(
                np.float32, copy=False).tobytes()
        return json.dumps(req).encode() + b"\n" + body

    # ── protocol ops ──────────────────────────────────────────────────

    def call(self, layer_idx: int, x):
        """Inference forward (legacy framing: no op key)."""
        payload = self._frame({"layer": layer_idx,
                               "shape": list(x.shape)}, x)
        return self._parse(self._call_raw(payload))[0].to(
            x.device, dtype=x.dtype)

    def fwd(self, layer_idx: int, x):
        return self.call(layer_idx, x)

    def attn_call(self, layer_idx: int, x, cos=None, sin=None):
        """One attention forward on the worker. rope families ship the
        block's own cos/sin; absolute-position families ship x only."""
        tensors = [x] + ([t for t in (cos, sin) if t is not None])
        payload = self._frame_multi(
            {"op": "fwd", "part": "attn", "layer": layer_idx,
             "shapes": [list(t.shape) for t in tensors]}, tensors)
        return self._parse(self._call_raw(payload))[0].to(
            x.device, dtype=x.dtype)

    def attn_call_cached(self, layer_idx: int, x, cos, sin, session,
                         offset):
        """Cached attention forward: ships only the new positions and
        the caller's cached length; returns (y, k_new, v_new) with the
        new roped k/v for the caller's cache."""
        tensors = [x] + ([t for t in (cos, sin) if t is not None])
        payload = self._frame_multi(
            {"op": "fwd", "part": "attn", "layer": layer_idx,
             "shapes": [list(t.shape) for t in tensors],
             "session": session, "offset": offset}, tensors)
        y, k, v = self._parse(self._call_raw(payload))[:3]
        return (y.to(x.device, dtype=x.dtype),
                k.to(x.device, dtype=x.dtype),
                v.to(x.device, dtype=x.dtype))

    def bwd(self, layer_idx: int, dy):
        payload = self._frame({"op": "bwd", "layer": layer_idx,
                               "shape": list(dy.shape)}, dy)
        return self._parse(self._call_raw(payload))[0].to(
            dy.device, dtype=dy.dtype)

    def attn_bwd(self, layer_idx: int, dy):
        payload = self._frame({"op": "bwd", "part": "attn",
                               "layer": layer_idx,
                               "shape": list(dy.shape)}, dy)
        return self._parse(self._call_raw(payload))[0].to(
            dy.device, dtype=dy.dtype)

    def step(self, lr: float, wd: float = 0.01):
        self._parse(self._call_raw(
            self._frame({"op": "step", "lr": lr, "wd": wd})))

    def zero(self):
        """Drop accumulated weight gradients on the worker."""
        self._parse(self._call_raw(self._frame({"op": "zero"})))

    def get_weights(self, layer_idx: int):
        payload = self._frame({"op": "get", "layer": layer_idx})
        resp = self._call_raw(payload)
        hdr, _, _ = resp.partition(b"\n")
        import json
        keys = json.loads(hdr).get("keys")
        tensors = self._parse(resp)
        if keys is None:  # older worker: llama layout
            keys = ["gate", "up", "down"]
        return {k: t for k, t in zip(keys, tensors)}

    def attn_get_weights(self, layer_idx: int):
        payload = self._frame({"op": "get", "part": "attn",
                               "layer": layer_idx})
        resp = self._call_raw(payload)
        hdr, _, _ = resp.partition(b"\n")
        import json
        keys = json.loads(hdr).get("keys")
        tensors = self._parse(resp)
        if keys is None:
            raise RuntimeError("worker did not report attention keys")
        return {k: t for k, t in zip(keys, tensors)}

    def ping(self, payload: bytes) -> bytes:
        """Echo op: measures the transport with no compute."""
        req = json.dumps({"op": "ping", "shape": [len(payload) // 4]}) \
            .encode() + b"\n" + payload
        resp = self._call_raw(req)
        hdr, _, body = resp.partition(b"\n")
        got = json.loads(hdr)
        if "error" in got:
            raise RuntimeError(f"worker: {got['error']}")
        return body

    def close(self):
        for conn in self._conns:
            if conn["channel"] is not None:
                conn["channel"].close()
            conn["sock"].close()


class MLXFFNShim(torch.nn.Module):
    """Stands in for one layer's mlp on the inference path: forward() is
    one worker round trip. An nn.Module because torch refuses to assign
    a non-module as a child of one."""

    def __init__(self, client: MLXFFNClient, layer_idx: int):
        super().__init__()
        self.client = client
        self.layer_idx = layer_idx

    def forward(self, x):
        return self.client.call(self.layer_idx, x)


class MLXResidualShim(MLXFFNShim):
    """The mpt/bloom convention: the block calls ffn(x, residual) and
    the module adds the residual itself. the worker stays a pure FFN;
    the residual add happens torch-side."""

    def forward(self, x, residual):
        return residual + self.client.call(self.layer_idx, x)


class _FFNFunction(torch.autograd.Function):
    """Training forward/backward through the worker. Weight gradients
    accumulate on the worker; only dx comes back through autograd."""

    @staticmethod
    def forward(ctx, client, layer_idx, x, residual=None):
        ctx.client = client
        ctx.layer_idx = layer_idx
        out = client.fwd(layer_idx, x)
        ctx.has_residual = residual is not None
        return out + residual if ctx.has_residual else out

    @staticmethod
    def backward(ctx, dy):
        dx = ctx.client.bwd(ctx.layer_idx, dy)
        if ctx.has_residual:
            return None, None, dx, dy
        return None, None, dx


class MLXTrainShim(torch.nn.Module):
    """The training stand-in: forward and backward are worker round
    trips wrapped in an autograd function."""

    def __init__(self, client: MLXFFNClient, layer_idx: int):
        super().__init__()
        self.client = client
        self.layer_idx = layer_idx

    def forward(self, x):
        return _FFNFunction.apply(self.client, self.layer_idx, x)


class MLXTrainResidualShim(MLXTrainShim):
    """Training stand-in for the mpt/bloom convention (see
    MLXResidualShim)."""

    def forward(self, x, residual):
        return _FFNFunction.apply(self.client, self.layer_idx, x,
                                  residual)


_attn_sessions = weakref.WeakKeyDictionary()
_attn_session_ids = itertools.count(1)


def _attn_session_for(cache) -> int:
    """One session id per cache OBJECT: a fresh cache is a fresh
    generation, a dead cache frees its id (weakref)."""
    sid = _attn_sessions.get(cache)
    if sid is None:
        sid = next(_attn_session_ids)
        _attn_sessions[cache] = sid
    return sid


class MLXAttnShim(torch.nn.Module):
    """Stands in for one layer's attention module on the inference
    path: q/k/v/o projections, rope with the block's own cos/sin, GQA
    and causal softmax all run on the worker. With a cache object in
    play the worker keeps the kv history itself (the shim ships only
    new positions and mirrors the new k/v into the caller's cache), so
    generation does not re-ship the prefix every step. A non-trivial
    attention mask, or a cache the worker cannot follow, falls back to
    the original torch module."""

    def __init__(self, client: MLXFFNClient, layer_idx: int,
                 original: torch.nn.Module):
        super().__init__()
        self.client = client
        self.layer_idx = layer_idx
        self.original = original
        self._warned = False

    def forward(self, x=None, hidden_states=None,
                position_embeddings=None, attention_mask=None,
                **kwargs):
        # transformers 5.x passes hidden_states positionally or by
        # keyword depending on the family; accept both
        if x is None:
            x = hidden_states
        if attention_mask is not None:
            if not self._warned:
                log("attention shim fell back to torch (attention "
                    "mask in play)")
                self._warned = True
            return self.original(
                x, position_embeddings=position_embeddings,
                attention_mask=attention_mask, **kwargs)
        cos = sin = None
        if position_embeddings is not None:
            cos, sin = position_embeddings
        pkv = kwargs.get("past_key_values")
        if pkv is None or not hasattr(pkv, "get_seq_length") \
                or not hasattr(pkv, "update"):
            # stateless: no usable cache object, full prefix per call
            y = self.client.attn_call(self.layer_idx, x, cos, sin)
            return (y, None)
        session = _attn_session_for(pkv)
        # the per-layer length: the cache's global length reflects
        # layers that already ran this step
        offset = pkv.get_seq_length(self.layer_idx)
        try:
            y, k, v = self.client.attn_call_cached(
                self.layer_idx, x, cos, sin, session, offset)
            # transformers 5.x signature: update(key, value, layer_idx,
            # cache_kwargs) — the cache object is mutated in place
            pkv.update(k, v, self.layer_idx, {})
        except RuntimeError as e:
            # the worker cannot follow this cache (or the cache
            # refuses the update): the original module computes from
            # the caller's own cache state, which stays correct
            if not self._warned:
                import traceback
                log(f"attention shim fell back to torch:\n"
                    f"{traceback.format_exc()}")
                self._warned = True
            return self.original(
                x, position_embeddings=position_embeddings,
                attention_mask=attention_mask, **kwargs)
        # the causal-lm attention interface returns (output, weights)
        return (y, None)


class _AttnFunction(torch.autograd.Function):
    """Training forward/backward through the worker. Weight gradients
    accumulate on the worker; only dx comes back through autograd."""

    @staticmethod
    def forward(ctx, client, layer_idx, x, cos, sin):
        ctx.client = client
        ctx.layer_idx = layer_idx
        out = client.attn_call(layer_idx, x, cos, sin)
        return out

    @staticmethod
    def backward(ctx, dy):
        dx = ctx.client.attn_bwd(ctx.layer_idx, dy)
        return None, None, dx, None, None


class MLXTrainAttnShim(torch.nn.Module):
    """The training stand-in for one layer's attention: the forward
    and the analytic backward are worker round trips wrapped in an
    autograd function. A non-trivial attention mask falls back to the
    original torch module (masked training is not bridged)."""

    def __init__(self, client: MLXFFNClient, layer_idx: int,
                 original: torch.nn.Module):
        super().__init__()
        self.client = client
        self.layer_idx = layer_idx
        self.original = original

    def forward(self, x=None, hidden_states=None,
                position_embeddings=None, attention_mask=None,
                **kwargs):
        if x is None:
            x = hidden_states
        if attention_mask is not None:
            return self.original(
                x, position_embeddings=position_embeddings,
                attention_mask=attention_mask, **kwargs)
        cos = sin = None
        if position_embeddings is not None:
            cos, sin = position_embeddings
        y = _AttnFunction.apply(self.client, self.layer_idx, x,
                                cos, sin)
        return (y, None)


def bridge_attention(model, host: str, port: int,
                     transport: str = "socket", connections: int = 1):
    """Attention bridge: replace every rope-convention attention module
    with a shim routed to the worker — the FFN bridge's sibling, so
    attention can run on mlx too. Combine with bridge_model to put both
    halves on the worker."""
    from .ffn import find_attn
    from .split import find_decoder_layers

    client = MLXFFNClient(host, port, transport=transport,
                          connections=connections)
    layers = find_decoder_layers(model)
    bridged = []
    for i, layer in enumerate(layers):
        found = find_attn(layer)
        if found is None:
            raise SystemExit(
                f"ERROR: {type(layer).__name__} has no recognizable "
                f"attention module — refusing rather than "
                f"mis-computing")
        original, attr = found
        shim = MLXAttnShim(client, i, original)
        setattr(layer, attr, shim)
        bridged.append((layer, attr, original, shim))
    n_moved = sum(p.numel() for _, _, o, _ in bridged
                  for p in o.parameters())
    log(f"attn-bridged {len(bridged)} attention modules "
        f"({n_moved/1e6:.1f}M params) to {host}:{port} ({transport}); "
        f"FFNs stay in torch")
    return client, bridged


def unbridge_attention(bridged):
    """Put the original torch attention modules back."""
    for layer, attr, original, shim in bridged:
        if getattr(layer, attr, None) is shim:
            setattr(layer, attr, original)


def train_bridge_attention(model, host: str, port: int,
                           transport: str = "socket"):
    """Training bridge for attention: replace every attention module
    with an autograd-connected shim. After loss.backward(), one
    client.step(lr) updates the worker's FFN and attention weights
    together (bridge the FFNs with train_bridge_model on the same
    worker to train the whole decoder through it)."""
    from .ffn import find_attn
    from .split import find_decoder_layers

    client = MLXFFNClient(host, port, transport=transport)
    layers = find_decoder_layers(model)
    bridged = []
    for i, layer in enumerate(layers):
        found = find_attn(layer)
        if found is None:
            raise SystemExit(
                f"ERROR: {type(layer).__name__} has no recognizable "
                f"attention module — refusing rather than "
                f"mis-computing")
        original, attr = found
        shim = MLXTrainAttnShim(client, i, original)
        setattr(layer, attr, shim)
        bridged.append((layer, attr, original, shim))
    n_moved = sum(p.numel() for _, _, o, _ in bridged
                  for p in o.parameters())
    log(f"train-bridged {len(bridged)} attention modules "
        f"({n_moved/1e6:.1f}M params) to {host}:{port} ({transport}); "
        f"gradients flow both ways, attention weights optimize "
        f"worker-side")
    return client, bridged


def _replace_mlps(model, shim_factory):
    from .ffn import detect_ffn, find_ffn
    from .split import find_decoder_layers

    layers = find_decoder_layers(model)
    bridged = []
    for i, layer in enumerate(layers):
        found = find_ffn(layer)
        if found is None:
            raise SystemExit(
                f"ERROR: {type(layer).__name__} has no mainstream FFN "
                f"module — refusing rather than mis-computing")
        original, ffn_attr = found
        residual = detect_ffn(original,
                              model.config).get("residual_arg", False)
        shim = shim_factory(i, residual=residual)
        setattr(layer, ffn_attr, shim)
        bridged.append((layer, original, shim))
    return bridged


def bridge_model(model, host: str, port: int, transport: str = "socket",
                 connections: int = 1):
    """Inference bridge: replace every decoder layer's mlp with a shim
    routed to the worker. connections>1 pools connections for
    pipelined_forward."""
    client = MLXFFNClient(host, port, transport=transport,
                          connections=connections)
    bridged = _replace_mlps(
        model, lambda i, residual=False:
        (MLXResidualShim if residual else MLXFFNShim)(client, i))
    n_moved = sum(p.numel() for _, m, _ in bridged for p in m.parameters())
    log(f"bridged {len(bridged)} FFNs ({n_moved/1e6:.1f}M params) to "
        f"{host}:{port} ({transport}); attention stays in torch")
    return client, bridged


def train_bridge_model(model, host: str, port: int,
                       transport: str = "socket"):
    """Training bridge: same replacement, autograd-connected. After
    loss.backward(), call client.step(lr) for the FFN weights and step a
    torch optimizer over the remaining parameters."""
    client = MLXFFNClient(host, port, transport=transport)
    bridged = _replace_mlps(
        model, lambda i, residual=False:
        (MLXTrainResidualShim if residual else MLXTrainShim)(client, i))
    n_moved = sum(p.numel() for _, m, _ in bridged for p in m.parameters())
    log(f"train-bridged {len(bridged)} FFNs ({n_moved/1e6:.1f}M params) "
        f"to {host}:{port} ({transport}); gradients flow both ways, FFN "
        f"weights optimize worker-side")
    return client, bridged


def unbridge(bridged):
    """Put the original torch mlps back."""
    for layer, original, shim in bridged:
        # the shim sits on whichever attribute the family keeps its
        # FFN under (mlp, or ffn on mpt-style blocks)
        for attr in ("mlp", "ffn"):
            if getattr(layer, attr, None) is shim:
                setattr(layer, attr, original)
                break


def pipelined_forward(model, input_ids, micro: int = 2):
    """Micro-batch the batch dimension through a bridged model: while
    the worker computes one chunk's FFNs, torch computes another chunk's
    attention — the double-buffered shuttle, made real for batched
    forward. Bridge the model with connections>=micro so every in-flight
    chunk owns a connection. Returns logits equal to
    model(input_ids).logits, concatenated over the batch."""
    import threading

    import torch

    batch = input_ids.shape[0]
    if batch <= micro:
        with torch.inference_mode():
            return model(input_ids=input_ids).logits
    chunks = [input_ids[i:i + micro]
              for i in range(0, batch, micro)]
    results = [None] * len(chunks)

    def run(k):
        with torch.inference_mode():
            results[k] = model(input_ids=chunks[k]).logits

    threads = [threading.Thread(target=run, args=(k,))
               for k in range(1, len(chunks))]
    for t in threads:
        t.start()
    run(0)
    for t in threads:
        t.join()
    return torch.cat(results, dim=0)
