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


class ConnReader:
    """Buffered reader for one socket: header lines and exact-length
    bodies without a syscall per byte (the byte-at-a-time version cost
    more than the compute it was framing)."""

    def __init__(self, conn):
        self.conn = conn
        self.buf = b""

    def line(self) -> bytes:
        """One newline-terminated header line (newline included);
        None on clean close."""
        while b"\n" not in self.buf:
            chunk = self.conn.recv(65536)
            if not chunk:
                return None
            self.buf += chunk
        line, _, self.buf = self.buf.partition(b"\n")
        return line + b"\n"

    def exact(self, n: int) -> bytes:
        # collect-and-join: a += loop would copy megabytes per chunk
        if len(self.buf) >= n:
            out, self.buf = self.buf[:n], self.buf[n:]
            return out
        chunks = [self.buf]
        need = n - len(self.buf)
        while need > 0:
            chunk = self.conn.recv(min(65536, need))
            if not chunk:
                raise ConnectionError("peer closed mid-frame")
            chunks.append(chunk)
            need -= len(chunk)
        self.buf = b""
        return b"".join(chunks)


def recv_line(conn) -> bytes:
    """Unbuffered one-line read (kept for callers without a reader)."""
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
        elif op == "fwd" and req.get("part") == "attn":
            # attention: x, and cos/sin when the family uses rope
            got = []
            off = 0
            for sh in req["shapes"]:
                n = 1
                for d in sh:
                    n *= d
                got.append(np.frombuffer(
                    body, dtype="<f4", count=n, offset=off)
                    .copy().reshape(sh))
                off += n * 4
            while len(got) < 3:
                got.append(None)
            if req.get("session") is not None:
                y, k, v = worker.attn_fwd_cached(
                    req["layer"], req["session"],
                    req.get("offset", 0), *got)
                tensors = [_tensor(y), _tensor(k), _tensor(v)]
            else:
                y = worker.attn_fwd(req["layer"], *got)
                tensors = [_tensor(y)]
        elif op == "bwd" and req.get("part") == "attn":
            dy = np.frombuffer(body, dtype="<f4").reshape(
                req["shape"])
            dx = worker.attn_bwd(req["layer"], dy)
            tensors = [_tensor(dx)]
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
        elif op == "get" and req.get("part") == "attn":
            ws = worker.get_attn(req["layer"])
            tensors = [_tensor(ws[k]) for k in ws]
        elif op == "get":
            ws = worker.get(req["layer"])
            tensors = [_tensor(ws[k]) for k in ws]
        elif op == "zero":
            worker.zero()
            tensors = [(np.ones((1,), dtype=np.float32), [1])]
        else:
            raise ValueError(f"unknown op {op!r}")
    except Exception as e:  # the client deserves the reason, not a hang
        return json.dumps({"error": f"{type(e).__name__}: {e}"}).encode() \
            + b"\n"

    out = b"".join(t for t, _ in tensors)
    hdr = {"tensors": [s for _, s in tensors]}
    if op == "get":
        hdr["keys"] = list(ws)
    return json.dumps(hdr).encode() + b"\n" + out


def serve_connection(conn, worker):
    """Serve one client: socket framing, or shm after a handshake line."""
    reader = ConnReader(conn)
    while True:
        line = reader.line()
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
        # plain socket request: the header line is already read.
        # attention requests carry several tensors ("shapes"); ffns one
        # ("shape")
        if req.get("part") == "attn":
            # fwd carries several tensors ("shapes"); bwd carries one
            # ("shape"); get carries none
            shapes = req.get("shapes")
            if not shapes and "shape" in req:
                shapes = [req["shape"]]
            n = 0
            for sh in shapes or []:
                m = 1
                for d in sh:
                    m *= d
                n += m * 4
        else:
            n = body_bytes(req.get("shape", []))
        body = reader.exact(n) if n else b""
        conn.sendall(dispatch(worker, line + body))
