attn-ffn-disagg

attention/FFN disaggregation: attention (and the KV cache) on one device, the FFNs on another, torch-to-torch or across runtimes through a worker process. every path proves output equivalence against a monolithic run and reports the transfer cost.

the FFNs (disagg.ffn) support general popular styles, not just 1 LLM family. detection walks the module tree for projections whose shapes satisfy the FFN algebra — gated y = down(act(gate(x)) * up(x)) or dense y = down(act(up(x))) — with any projection module type (Linear, Conv1D, whatever carries a 2-D weight), biases where they exist, and the residual-add convention some blocks fold into their ffn. the activation is identified by probing the module's own activation on a grid and matching the curve (its class name is irrelevant), and every candidate reading is verified by reproducing the module's own forward numerically before anything is served — a shape or activation outside support is refused with the reason, not mis-computed. new families with the same shapes need no code change.

torch device split

    python3 -m disagg.split --model ./ckpt --attn-device cuda:0 --ffn-device cuda:1

cpu, cuda, rocm, mps, npu (ascend via torch_npu). mlx is not a torch device, it joins through the bridge.

cross-runtime bridge (mlx worker)

    python3 -m disagg.mlx_worker --model ./ckpt --port 8940 &

attention runs in mlx too: bridge_attention(model, host, port) sends every mainstream attention module to the worker — separate q/k/v/o projections or a fused qkv matrix (gpt-neox interleaves q/k/v per head, gpt-2 concatenates them; the split is chosen by numerically reproducing the module's own forward, and what cannot be reproduced, like alibi, is refused with the reason), rope with the block's own cos/sin (partial rope included), GQA, causal softmax, or no rope at all for absolute-position families like gpt-2. bridge_model sends the FFNs — use both to put the whole decoder on the worker. logits equal the torch run to fp tolerance and greedy tokens are identical (selftest 13, 14).

attention trains too: train_bridge_attention wraps the attention in autograd the same way train_bridge_model wraps the FFNs — the analytic backward (projections, rope transpose, GQA, causal softmax) runs on the worker, and after loss.backward() one client.step(lr) updates the worker's attention and FFN weights together while a torch optimizer handles the rest. losses and final weights equal the monolithic run (selftest 15).

generation: with a cache object in play the worker keeps the kv history itself — the shim ships only the new positions each step and mirrors the new k/v into the caller's cache, so decode does not re-ship the prefix (selftest 16: tokens equal torch-cache and full recompute, decode ships one position per step). a non-trivial attention mask falls back to the local torch module.

for the FFNs: bridge_model(model, host, port) for inference; train_bridge_model, then loss.backward(), client.step(lr), torch_opt.step() for training. transport is a socket or shared memory (transport="shm", about 2-5x faster at 64 MiB). the protocol lives in disagg.serve: json header + float32 bytes, buffered reads.

pipelined_forward(model, ids, micro=k) micro-batches the batch dimension through a bridged model (bridge with connections=k so each in-flight chunk owns a connection, served concurrently by the worker): one chunk's attention overlaps another's FFN round trips. logits equal the monolithic batch forward to fp tolerance; the timing at selftest scale is reported honestly, not asserted, because per-request overhead dominates tiny matmuls. the overlap itself is proven by train-cluster's threaded pipeline.

ort/coreml worker (the ane path)

    python3 -m disagg.ort_worker --model ./ckpt --port 8941

the FFN as a static-shape onnx graph through onnxruntime's coreml EP. coreml places ops on the neural engine where it can, it decides, the worker reports the provider chain. inference only. --provider qnn and --provider vitisai route to the qualcomm hexagon / amd xdna execution providers where that onnxruntime build and hardware exist.

placement optimizer

    python3 -m disagg.placement --model ./ckpt
    python3 -m disagg.placement --model ./ckpt --apply
    python3 -m disagg.placement --model ./ckpt --memory-cap mps=536870912

probes every device with the checkpoint's own matmul shapes, the shuttle latency between each device pair, and the free memory. then it solves the attention/residual device globally and a per-layer FFN device assignment, minimizing the chained per-layer cost (attention + both shuttle legs + FFN) under per-device layer budgets from free memory ÷ FFN weight bytes. a small accelerator forces a mixed assignment, some layers' FFNs on the fast device and the rest on the host, and --apply runs it for real, mixed included. the selftest proves the solver returns the exact brute-force optimum of its measured table, never an infeasible assignment, and that mixed assignments compute correctly; measured full-model times are reported too, with the honest caveat that the probe ranks the op mix and at microsecond scale that ranking can flip versus the full model. --memory-cap overrides a device's usable bytes for shared machines.

layer-staged serving is the pipeline axis over the same cluster: start one worker per stage with --layers first:last (each stage serves only its layer range, so the kv cache of a layer lives on the stage that owns it) and put disagg.staged in front:

    python3 -m disagg.mlx_worker --model ./ckpt --port 8941 --layers 0:8
    python3 -m disagg.mlx_worker --model ./ckpt --port 8942 --layers 8:16
    python3 -m disagg.staged --stages 127.0.0.1:8941:0:8,127.0.0.1:8942:8:16 --port 8950

the router speaks the exact worker protocol on one port and forwards each request to the stage owning its layer; clients are unchanged, whether the whole model sits behind the address or a chain of stages does. each client connection gets its own connection per stage, so concurrent clients never interleave frames on a stage socket and the pipelined forward keeps its overlap. the all-layers training ops (step, zero) are broadcast to every stage, each updating the weights it owns. a request for a layer no stage owns is refused with the reason. the selftest proves a two-stage chain with attention and ffn both routed (so the kv cache rides with its stage) produces logits and greedy tokens equal to the torch run.

built-in activations: silu, gelu (exact erf), gelu_tanh, relu. to add one, write a small python file that calls disagg.ffn.ffn_register_activation(name, mlx_act, mlx_derivative, probe=..., onnx=...) and start the workers with --extra that file: detection, the mlx worker (forward and analytic backward) and the ort worker (onnx composition) all pick it up. a genuinely new FFN shape needs a branch in the workers; the spec dict from detect_ffn is the interface. mlx-format checkpoint loading covers the llama family (save in torch format for the other families). tpu, qualcomm hexagon and amd xdna are probed and routed where their builds exist, npu (ascend) is routing and probe only. apple's neural engine is reachable only through the coreml EP, which computes the tanh-based gelu at fp16 precision (measured 3.8e-04 on logits against torch on a tiny gemma2; the cpu provider is exact). gpt-2-era dropout inside the FFN is torch-side policy the worker does not replicate.

the wire protocol is json + little-endian float32 bytes on a socket, so any language can drive a worker: reference clients live in clients/node (javascript) and clients/go (go), both proven against the torch mlp by the selftest.

needs torch + transformers, mlx for the bridge, mlx-lm for mlx-format loading, onnxruntime + onnx for the ort worker, node or go for the reference clients.

selftest: python3 -m disagg.selftest
