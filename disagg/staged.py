"""Layer-staged serving: the pipeline axis for the disagg cluster.

The model's decoder layers split across STAGE workers — each a normal
mlx_worker started with --layers FIRST:LAST — and this router presents
the exact same wire protocol on one port, forwarding every request to
the stage that owns its layer. Clients are unchanged: they speak to
one address and address layers by index, whether the whole model sits
behind it or a chain of stages does. The kv cache travels with its
layer, so a stage owns the cache of every layer it owns.

Per client connection the router opens its OWN connection to each
stage it talks to (lazily), so concurrent clients never interleave
frames on a shared socket and the pipelined forward keeps its
overlap. Training ops that are all-layers by semantics (step, zero)
are broadcast to every stage, sequentially; each stage updates the
weights it owns.

Run:
    python3 -m disagg.staged --stages 127.0.0.1:8941:0:1,\\
127.0.0.1:8942:1:2 --port 8950
"""

import argparse
import json
import socket
import threading

from .serve import ConnReader, body_bytes


def _req_body_n(line: bytes) -> int:
    """Bytes after the header line for this request (mirrors
    serve_connection's framing rules)."""
    req = json.loads(line)
    if req.get("part") == "attn":
        shapes = req.get("shapes")
        if not shapes and "shape" in req:
            shapes = [req["shape"]]
        n = 0
        for sh in shapes or []:
            m = 1
            for d in sh:
                m *= d
            n += m * 4
        return n
    return body_bytes(req.get("shape", []))


def _resp_body_n(line: bytes) -> int:
    hdr = json.loads(line)
    n = 0
    for sh in hdr.get("tensors", []):
        m = 1
        for d in sh:
            m *= d
        n += m * 4
    return n


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", required=True,
                    help="host:port:first:last,... — one entry per "
                         "stage (FIRST inclusive, LAST exclusive)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8950)
    args = ap.parse_args()

    specs = []
    for spec in args.stages.split(","):
        host, port, first, last = spec.strip().split(":")
        specs.append({"host": host, "port": int(port),
                      "first": int(first), "last": int(last)})
    layer_map = {}
    for st in specs:
        for li in range(st["first"], st["last"]):
            if li in layer_map:
                raise SystemExit(
                    f"ERROR: layer {li} claimed by two stages")
            layer_map[li] = st
    gaps = [li for li in range(max(layer_map) + 1)
            if li not in layer_map] if layer_map else []
    if gaps:
        raise SystemExit(f"ERROR: no stage owns layers {gaps}")
    print(f"[staged] routing {len(layer_map)} layers across "
          f"{len(specs)} stages on {args.host}:{args.port}",
          flush=True)

    def _open(spec):
        conn = socket.create_connection((spec["host"], spec["port"]))
        return {"conn": conn, "reader": ConnReader(conn)}

    def _roundtrip(link, line, body):
        """One request frame in, one response frame out."""
        link["conn"].sendall(line + body)
        rline = link["reader"].line()
        if rline is None:
            raise ConnectionError("stage closed mid-request")
        rbody = link["reader"].exact(_resp_body_n(rline)) \
            if _resp_body_n(rline) else b""
        return rline + rbody

    def serve_client(conn):
        reader = ConnReader(conn)
        links = {}  # stage spec id -> this client's connection to it
        try:
            while True:
                line = reader.line()
                if line is None:
                    return
                req = json.loads(line)
                op = req.get("op", "fwd")
                n = _req_body_n(line)
                body = reader.exact(n) if n else b""
                if op in ("step", "zero"):
                    # all-layers semantics: every stage updates the
                    # weights it owns, sequentially
                    resp = None
                    for spec in specs:
                        link = links.setdefault(id(spec), _open(spec))
                        resp = _roundtrip(link, line, body)
                    conn.sendall(resp)
                    continue
                layer = req.get("layer")
                spec = layer_map.get(layer)
                if spec is None:
                    conn.sendall(json.dumps({
                        "error": f"staged router: no stage owns layer "
                        f"{layer!r} (owned: "
                        f"{sorted(layer_map)})"}).encode() + b"\n")
                    continue
                link = links.setdefault(id(spec), _open(spec))
                conn.sendall(_roundtrip(link, line, body))
        except (ConnectionError, BrokenPipeError, OSError):
            return
        finally:
            for link in links.values():
                try:
                    link["conn"].close()
                except OSError:
                    pass

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(8)
    while True:
        conn, addr = srv.accept()
        threading.Thread(target=serve_client, args=(conn,),
                         daemon=True).start()


if __name__ == "__main__":
    main()
