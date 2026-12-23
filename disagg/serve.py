"""The wire protocol and connection serving, shared by every worker.

One grammar, any carrier, any compute: a request is a JSON header line
plus raw little-endian float32 bytes, a response is a JSON header line
plus raw bytes for each tensor named in it:

    request:  {"op": "fwd"|"bwd"|"step"|"get"|"ping", "layer": 3,
               "shape": [1, 64, 512], "lr": 1e-4}\n<bytes>
    response: {"tensors": [[1, 64, 512], ...]}\n<bytes...>
              {"error": "..."}\n               (on failure)

ops:
    fwd   y = ffn(x)                        (header without "op" = fwd,
                                             compatible with old clients)
    bwd   dx = d ffn/dx (dy); wgrads accumulate on the worker
    step  AdamW update on worker-owned weights from accumulated wgrads
    zero  drop accumulated wgrads (gradient-accumulation control)
    get   the layer's (gate, up, down) weights back to the client
    ping  echo the payload back (transport timing, no compute)

The carrier is a socket, or POSIX shared memory after a
{"transport": "shm", ...} handshake line (disagg.shm) — the framing is
identical either way. A "worker" is any object with fwd/bwd/step/get;
workers that cannot train (the ORT/CoreML one) raise and the client sees
the reason over the wire.
"""

import json


def recv_line(conn) -> bytes:
    """Read one newline-terminated header line; None on clean close."""
    line = b""
    while not line.endswith(b"\n"):
        chunk = conn.recv(1)
        if not chunk:
            return None
        line += chunk
    return line


def recv_exact(conn, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed mid-frame")
        buf += chunk
    return buf


def body_bytes(shape: list) -> int:
    if not shape:
        return 0
    n = 1
    for d in shape:
        n *= d
    return n * 4  # float32


def dispatch(worker, frame: bytes) -> bytes:
    """One request frame in, one response frame out."""
    import numpy as np

    hdr, _, body = frame.partition(b"\n")
    req = json.loads(hdr)
    op = req.get("op", "fwd")

    def _tensor(t):
        return t.astype("<f4", copy=False).tobytes(), list(t.shape)

    try:
        tensors = []
        if op == "ping":
            tensors = [(np.frombuffer(body, dtype="<f4").copy(),
                        list(np.frombuffer(body, dtype="<f4").shape))]
        elif op == "fwd":
            x = np.frombuffer(body, dtype="<f4").reshape(req["shape"])
            y = worker.fwd(req["layer"], x)
            tensors = [_tensor(y)]
        elif op == "bwd":
            dy = np.frombuffer(body, dtype="<f4").reshape(req["shape"])
            dx = worker.bwd(req["layer"], dy)
            tensors = [_tensor(dx)]
        elif op == "step":
            worker.step(req.get("lr", 1e-3), req.get("wd", 0.01))
            tensors = [(np.ones((1,), dtype=np.float32), [1])]
        elif op == "get":
            ws = worker.get(req["layer"])
            tensors = [_tensor(ws["gate"]), _tensor(ws["up"]),
                       _tensor(ws["down"])]
        elif op == "zero":
            worker.zero()
            tensors = [(np.ones((1,), dtype=np.float32), [1])]
        else:
            raise ValueError(f"unknown op {op!r}")
    except Exception as e:  # the client deserves the reason, not a hang
        return json.dumps({"error": f"{type(e).__name__}: {e}"}).encode() \
            + b"\n"

    out = b"".join(t for t, _ in tensors)
    return json.dumps({"tensors": [s for _, s in tensors]}).encode() \
        + b"\n" + out


def serve_connection(conn, worker):
    """Serve one client: socket framing, or shm after a handshake line."""
    while True:
        line = recv_line(conn)
        if line is None:
            return
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            # not our protocol (an http health probe, a port scan) —
            # close the connection instead of dying
            return
        if req.get("transport") == "shm":
            from .shm import serve_shm
            shm = serve_shm(req["req"], req["resp"], req["size"], conn)
            try:
                while shm.call(lambda payload: dispatch(worker, payload)):
                    pass
            finally:
                shm.close()
            return
        # plain socket request: the header line is already read
        n = body_bytes(req.get("shape", []))
        body = recv_exact(conn, n) if n else b""
        conn.sendall(dispatch(worker, line + body))
