"""attn-ffn-disagg — attention/FFN disaggregation across devices and
runtimes.

Two mechanisms, one idea: attention (memory-bound at decode, carries the
KV cache) and the FFN (compute-bound, most of the parameters) do not have
to live on the same silicon.

  disagg.split        torch-to-torch: place each side on its own torch
                      device (cpu / cuda / rocm / mps / npu)
  disagg.mlx_bridge   cross-runtime: FFNs served by a separate MLX
                      process (disagg.mlx_worker) while attention stays
                      in torch

Everything reports the shuttle cost in bytes and time, and every path
proves output equivalence against a monolithic run.
"""

from .devices import probe, resolve, summary

__all__ = ["probe", "resolve", "summary"]
