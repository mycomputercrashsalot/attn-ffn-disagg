# attn-ffn-disagg

attention/FFN disaggregation: attention (and the KV cache) on one device,
the FFNs on another — torch-to-torch, or across runtimes through a worker
process. every path proves output equivalence against a monolithic run
and reports the transfer cost.

## torch device split

```
python3 -m disagg.split --model ./ckpt --attn-device cuda:0 --ffn-device cuda:1
```

cpu / cuda / rocm / mps / npu (ascend via torch_npu) — probed, not
assumed. mlx is not a torch device; it joins through the bridge.

## cross-runtime bridge (mlx worker)

```
python3 -m disagg.mlx_worker --model ./ckpt --port 8940 &
```

```python
from disagg.mlx_bridge import bridge_model, train_bridge_model, unbridge
client, bridged = bridge_model(model, "127.0.0.1", 8940)        # inference
client, bridged = train_bridge_model(model, "127.0.0.1", 8940)  # training
loss.backward(); client.step(lr); torch_opt.step()              # split optimizer
unbridge(bridged)
```

attention stays in torch; the FFN math runs in mlx on the apple gpu.
transport: socket, or shared memory (`transport="shm"`, ~5x faster at
64 MiB). protocol in `disagg.serve`: JSON header + float32 bytes.

## ORT/CoreML worker (the ANE path)

```
python3 -m disagg.ort_worker --model ./ckpt --port 8941
```

the FFN as a static-shape ONNX graph through ONNX Runtime's CoreML EP.
CoreML places ops on the neural engine where it can — it decides, the
worker reports the provider chain. inference only (no autograd through
the EP). same wire protocol, so the bridge talks to it unchanged.

## honest limits

- tpu / qualcomm hexagon / amd XDNA adapters: not built — no hardware
  here to verify them. npu (ascend) is routing + probe only.
- llama-family FFNs only; other families are refused, not mis-computed.
- apple's neural engine is reachable only through the CoreML EP.

## verification (`python3 -m disagg.selftest`)

1. cpu+cpu split: tokens + logits exactly equal
2. cpu+mps split: logits agree to 6e-08 relative
3. torch attention + mlx-worker FFN over a socket: logits 4e-08, greedy
   tokens identical
4. same proof over shared memory + 64 MiB transport benchmark
   (shm ~5x socket on an m5 pro)
5. training through the bridge: analytic backward == torch.autograd;
   3-step split-optimizer run == monolithic (per-step losses and final
   FFN weights)
6. mlx-format checkpoint loading == torch mlp to 5e-10
7. ORT/CoreML worker logits == monolithic to 6e-08

verified on apple m5 pro (cpu, mps, mlx, CoreML EP).

needs torch + transformers; mlx for the bridge, mlx-lm for mlx-format
loading, onnxruntime + onnx for the ORT worker.
