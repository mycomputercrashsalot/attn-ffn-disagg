"""Shared-memory transport: the same request/response framing as the
socket, carried over POSIX shared memory instead.

Why: a socket round trip pays for two kernel copies of the payload plus
syscall overhead per call. For research-sized activations (tens of MiB per
layer) that dominates. This channel keeps a socket ONLY for the handshake
(discovery, buffer names) — every payload after that is a memcpy into a
shared block plus a sequence-number poll.

Protocol per direction (one shm block each way):
    [8-byte seq][8-byte len][payload ...]
writer: copy payload, then len, then seq (M-series chips are TSO, so the
        data is visible before the seq bump — stated, not hand-waved)
reader: poll seq until it advances past the last value seen, then read len
        and copy the payload out

Framing inside the payload is unchanged: JSON header line + raw bytes, so
workers speak one grammar regardless of carrier.

    from disagg.shm import ShmChannel, serve_shm
    channel = ShmChannel.connect(sock, size=...)   # after socket handshake
    resp = channel.call(payload_bytes)
"""

import json
import struct
import time
from multiprocessing import shared_memory

_HEADER = struct.Struct("<QQ")  # seq, len
DEFAULT_SIZE = 256 * 1024 * 1024
POLL_SPINS = 2000  # busy spins before backing off to 100us sleeps


class _Block:
    """One shm block: one writer, one reader, sequence numbers for sync."""

    def __init__(self, name: str = None, size: int = 0, create: bool = False):
        if create:
            self.shm = shared_memory.SharedMemory(create=True, size=size,
                                                  name=name)
        else:
            self.shm = shared_memory.SharedMemory(name=name)
        self.size = self.shm.size
        self.buf = self.shm.buf
        self._seq = 0

    def write(self, payload: bytes):
        n = len(payload)
        off = _HEADER.size
        if off + n > self.size:
            raise ValueError(
                f"payload {n} bytes exceeds shm block {self.size} — raise "
                f"--shm-size")
        self.buf[off:off + n] = payload
        struct.pack_into("<Q", self.buf, 8, n)
        self._seq += 1
        struct.pack_into("<Q", self.buf, 0, self._seq)

    def read(self, last_seq: int, timeout: float = 120.0) -> bytes:
        deadline = time.monotonic() + timeout
        spins = 0
        while True:
            seq, n = _HEADER.unpack_from(self.buf, 0)
            if seq > last_seq:
                off = _HEADER.size
                return bytes(self.buf[off:off + n])
            if time.monotonic() > deadline:
                raise TimeoutError("shm peer did not write within "
                                   f"{timeout}s (seq {seq}, waiting past "
                                   f"{last_seq})")
            # spin hot first, then back off so an idle peer costs nothing
            if spins < POLL_SPINS:
                spins += 1
            else:
                time.sleep(0.0001)

    def close(self, unlink: bool = False):
        try:
            self.buf.release()
            self.shm.close()
            if unlink:
                self.shm.unlink()
        except FileNotFoundError:
            pass


def handshake_request(req_name: str, resp_name: str, size: int) -> bytes:
    """The first line a client sends when it wants shm transport."""
    return json.dumps({"transport": "shm", "req": req_name,
                       "resp": resp_name, "size": size}).encode() + b"\n"


class ShmChannel:
    """Client side: write requests into `req`, read responses from `resp`."""

    def __init__(self, size: int = DEFAULT_SIZE):
        import uuid

        self.req_name = "disagg-req-" + uuid.uuid4().hex[:12]
        self.resp_name = "disagg-resp-" + uuid.uuid4().hex[:12]
        self.size = size
        self.req = None
        self.resp = None
        self._resp_seq = 0

    def connect(self, sock, size: int = None):
        """Handshake over an open socket, then detach from it entirely."""
        self.req = _Block(self.req_name, self.size, create=True)
        self.resp = _Block(self.resp_name, self.size, create=True)
        sock.sendall(handshake_request(self.req_name, self.resp_name,
                                       self.size))
        # the worker acks with one byte so we know it attached
        ack = b""
        while len(ack) < 1:
            chunk = sock.recv(1)
            if not chunk:
                raise ConnectionError("worker closed during shm handshake")
            ack += chunk
        return self

    def call(self, payload: bytes, timeout: float = 120.0) -> bytes:
        self.req.write(payload)
        resp = self.resp.read(self._resp_seq, timeout=timeout)
        self._resp_seq += 1
        return resp

    def close(self):
        if self.req:
            try:
                # goodbye: an empty payload unblocks the worker's poll so
                # it can return to accepting connections
                self.req.write(b"")
            except Exception:
                pass
            self.req.close(unlink=True)
        if self.resp:
            self.resp.close(unlink=True)


def serve_shm(req_name: str, resp_name: str, size: int, ack_sock):
    """Worker side: attach to the client's blocks, ack, then answer
    call(payload) -> bytes from the request stream."""
    req = _Block(req_name)
    resp = _Block(resp_name)
    if req.size < _HEADER.size or resp.size < _HEADER.size:
        raise ValueError("peer shm blocks too small")
    ack_sock.sendall(b"1")

    class _Serve:
        def __init__(self):
            self._req_seq = 0

        def call(self, handler):
            """Block for the next request; handler(payload) -> response.
            Returns False when the client said goodbye (empty payload)."""
            payload = req.read(self._req_seq, timeout=600.0)
            self._req_seq += 1
            if payload == b"":
                return False
            resp.write(handler(payload))
            return True

        def close(self):
            req.close()
            resp.close()

    return _Serve()
