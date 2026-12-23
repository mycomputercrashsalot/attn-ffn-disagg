"""Device registry: what each side of the split can run on, probed for real.

Every name is probed in the CURRENT process — no config file claims, no
"should work". A device the probe cannot see is reported unavailable with
the reason, and the split refuses to place onto it.

Name map:
    cpu    always present (torch)
    cuda   NVIDIA, via the torch cuda namespace (hip unset)
    rocm   AMD, via the same torch cuda namespace (hip set) — torch has no
           "rocm" device string, so placement uses "cuda:N"
    mps    Apple silicon GPU (torch)
    npu    Huawei Ascend, via torch_npu's "npu" device — real routing,
           exercised where torch_npu is installed; probed and refused
           everywhere else
    mlx    Apple silicon GPU through the MLX runtime — NOT a torch device.
           mlx is single-device within a process, so it cannot be one side
           of a torch split; it participates through the cross-runtime
           bridge (mlx_worker + mlx_bridge), where a separate MLX process
           serves the FFN layers over a socket

Apple's Neural Engine is deliberately absent: neither torch nor mlx can
address the ANE (CoreML only), so it is not a split target. Saying so here
is cheaper than a FAQ.
"""

PROBE_ORDER = ("cuda", "rocm", "npu", "mps", "mlx", "cpu")


def probe(name: str) -> dict:
    """Return {available, torch_device, detail} for a device name."""
    name = name.lower()
    out = {"name": name, "available": False, "torch_device": None,
           "detail": ""}
    if name == "cpu":
        out["available"] = True
        out["torch_device"] = "cpu"
        out["detail"] = "torch cpu"
        return out

    if name in ("cuda", "rocm"):
        try:
            import torch
        except ImportError:
            out["detail"] = "torch not importable"
            return out
        if not torch.cuda.is_available():
            out["detail"] = "torch.cuda reports no device"
            return out
        if name == "cuda" and torch.version.hip is not None:
            out["detail"] = "this torch is a ROCm build (hip set) — use 'rocm'"
            return out
        if name == "rocm" and torch.version.hip is None:
            out["detail"] = "this torch is not a ROCm build — use 'cuda'"
            return out
        out["available"] = True
        # rocm reports through the cuda namespace; there is no "rocm" string
        out["torch_device"] = "cuda"
        out["detail"] = torch.cuda.get_device_name(0)
        return out

    if name == "mps":
        try:
            import torch
        except ImportError:
            out["detail"] = "torch not importable"
            return out
        if getattr(torch.backends, "mps", None) is not None and \
                torch.backends.mps.is_available():
            out["available"] = True
            out["torch_device"] = "mps"
            out["detail"] = "apple gpu via mps"
        else:
            out["detail"] = "torch.backends.mps reports no device"
        return out

    if name == "npu":
        try:
            import torch
            import torch_npu  # noqa: F401 — registers the npu device
        except ImportError:
            out["detail"] = ("torch_npu not installed — the Ascend path "
                             "needs Huawei's torch_npu build")
            return out
        if getattr(torch, "npu", None) is not None and \
                torch.npu.is_available():
            out["available"] = True
            out["torch_device"] = "npu"
            out["detail"] = "ascend npu via torch_npu"
        else:
            out["detail"] = "torch_npu present but no npu device visible"
        return out

    if name == "mlx":
        try:
            import mlx.core as mx
        except ImportError:
            out["detail"] = "mlx not installed"
            return out
        try:
            if mx.metal.is_available():
                out["available"] = True
                out["detail"] = "apple gpu via mlx (cross-runtime bridge only)"
                return out
        except AttributeError:
            pass
        out["detail"] = "mlx present but metal reports no device"
        return out

    out["detail"] = f"unknown device name '{name}'"
    return out


def resolve(name: str) -> str:
    """Probe and return the torch device string, or raise SystemExit with
    the probe's reason. 'mlx' resolves to nothing (no torch device) — the
    bridge handles it, the split must not be asked to."""
    p = probe(name)
    if not p["available"]:
        raise SystemExit(f"ERROR: device '{name}' unavailable: {p['detail']}")
    if p["torch_device"] is None:
        raise SystemExit(
            f"ERROR: '{name}' has no torch device string — mlx joins "
            f"through the cross-runtime bridge (mlx_worker + mlx_bridge), "
            f"not the torch device split")
    return p["torch_device"]


def summary() -> str:
    lines = []
    for name in PROBE_ORDER:
        p = probe(name)
        mark = "ok " if p["available"] else "no "
        lines.append(f"  {mark}{name:<5} {p['detail']}")
    return "\n".join(lines)
