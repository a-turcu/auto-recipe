# vLLM Optimization and Tuning Guide

Source: https://docs.vllm.ai/en/stable/configuration/optimization/
Date fetched: 2026-07-28

---

## Optimization Levels (`-O0` through `-O3`)

vLLM V1 provides 4 optimization levels trading off startup time for performance:

| Level | Description |
|-------|-------------|
| `-O0` | No optimizations. Fastest startup, lowest performance. |
| `-O1` | Simple compilation + fast fusions + PIECEWISE cudagraphs. |
| `-O2` | (Default) Additional compilation ranges + additional fusions + FULL_AND_PIECEWISE cudagraphs. |
| `-O3` | Aggressive. Currently equal to `-O2`; may include experimental optimizations in future. |

Design doc: https://docs.vllm.ai/en/stable/design/optimization_levels/

---

## Faster Startup (reducing TTFT on repeated boots)

Three mechanisms:

1. **Reuse the compile cache.** vLLM persists `torch.compile` artifacts under `VLLM_CACHE_ROOT` (default `~/.cache/vllm`). Cache directory can be copied between machines or baked into a container image. Set `VLLM_FORCE_AOT_LOAD=1` to fail loudly instead of silently recompiling when the cache misses.

2. **Skip memory profiling with `--kv-cache-memory`.** On startup, vLLM logs the exact `--kv-cache-memory` value that reproduces the current allocation. Passing it back skips the memory-profiling measurement and CUDA-graph memory estimation pass. Conservative values cap batch concurrency; optimistic ones may OOM. Value is only valid on the same GPU with the same initial free memory.

3. **Serve without CUDA graphs using `--enforce-eager`.** Skips compilation and CUDA-graph capture for fastest startup, at cost of steady-state decode performance. Useful for development loops and profiling.

---

## Preemption

When KV cache space is insufficient, vLLM preempts requests and recomputes them when space frees. In V1, default preemption mode is `RECOMPUTE` (not `SWAP`), as recomputation has lower overhead in V1 architecture.

To reduce preemption:
- Increase `gpu_memory_utilization`
- Decrease `max_num_seqs` or `max_num_batched_tokens`
- Increase `tensor_parallel_size` (shards weights, frees KV cache memory)
- Increase `pipeline_parallel_size` (distributes layers, frees weight memory per GPU)

Monitor via Prometheus metrics or `disable_log_stats=False`.

---

## Chunked Prefill

In V1, **chunked prefill is enabled by default whenever possible**. It processes large prefills in smaller chunks batched with decode requests.

**Scheduling policy:** prioritize decode requests first, then fill remaining `max_num_batched_tokens` budget with prefill chunks.

**Benefits:**
- Improves inter-token latency (ITL) because decodes are prioritized
- Better GPU utilization by mixing compute-bound (prefill) and memory-bound (decode) in same batch

**Tuning `max_num_batched_tokens`:**
- **Smaller values** (e.g., 2048) → better ITL (fewer prefills slowing decodes)
- **Higher values** → better TTFT (more prefill tokens per batch)
- **For optimal throughput** → set `max_num_batched_tokens > 8192` (especially for small models on large GPUs)
- When `max_num_batched_tokens == max_model_len`, this approximates V0 default scheduling (but still prioritizes decodes)

Warning: When chunked prefill is disabled, `max_num_batched_tokens` must be > `max_model_len` or vLLM may crash at startup.

---

## Parallelism Strategies

### Tensor Parallelism (TP)
Shards model parameters across GPUs within each model layer.
- Use when model is too large to fit on single GPU
- Use to reduce per-GPU memory pressure for more KV cache space

### Pipeline Parallelism (PP)
Distributes model layers across GPUs; each GPU processes different parts of the model in sequence.
- Use when TP is maxed out but more distribution is needed, or across nodes
- Combine with TP for very large models

### Expert Parallelism (EP)
For MoE models (DeepSeekV3, Qwen3MoE, Llama-4). Enabled via `enable_expert_parallel=True`. Uses same degree of parallelism as TP for MoE layers.

### Data Parallelism (DP)
Replicates entire model across GPU sets, processes different batches in parallel.
- Use to scale throughput (not model size)
- Use in multi-user environments for request isolation
- Set via `data_parallel_size=N`
- MoE layers sharded according to product of TP size and DP size

### Batch-level DP for Multi-Modal Encoders
`mm_encoder_tp_mode="data"` shards batched input data across TP ranks instead of sharding encoder weights. Improves throughput and TTFT ~10% for `tensor_parallel_size=8`. For Conv3D vision encoders, can add another ~40% improvement.

Supported models: dots_ocr, GLM-4.1V+, InternVL, Kimi-VL, Llama4, MiniCPM-V-2.5+, Qwen2-VL+, Step3.

### NUMA Binding (`--numa-bind`)
Pins GPU worker processes to NUMA nodes for multi-socket servers.
- Auto-detects GPU-to-NUMA mapping by default
- `--numa-bind-nodes` for explicit node mapping (one index per visible GPU)
- `--numa-bind-cpus` for explicit CPU pinning (numactl format)
- Only applies to GPU execution processes, not CPU backend
- Requires `VLLM_WORKER_MULTIPROC_METHOD=spawn` in Python API
- Containerized: may need `--cap-add SYS_NICE`

### CPU Backend Thread Affinity
Configured via environment variables, not `--numa-bind*`:
- `VLLM_CPU_OMP_THREADS_BIND` (default: `auto`)
- `VLLM_CPU_NUM_OF_RESERVED_CPU`
- `CPU_VISIBLE_MEMORY_NODES`

---

## Input Processing

### fastokens Backend (`VLLM_USE_FASTOKENS=1`)
Rust-based drop-in replacement for HF `tokenizers` for BPE tokenizers (Qwen, Llama, DeepSeek, GPT-OSS). Substantially faster encode/decode and streaming detokenization.
- Available in vLLM v0.23.0+
- Requires `fastokens` Python package >= 0.2.0
- Applies to any `--tokenizer-mode` that loads an HF fast tokenizer
- Models that don't use HF fast tokenizer (`mistral`, `kimi_audio`) ignore the flag
- Largest wins: long shared prefixes, bursty short prompts, batch detokenization
- If GPU prefill/decode is the bottleneck, this won't help end-to-end

### Parallel Processing (`--api-server-count`)
Runs input processing across multiple API server processes.
- Useful when input processing (tokenization, chat template, multi-modal loading) bottlenecks model execution
- Only for online inference
- Default: 8 CPU threads per API server for media loading. Adjust `VLLM_MEDIA_LOADING_THREAD_COUNT` to avoid CPU exhaustion
- Disables multi-modal IPC caching (requires 1:1 API:engine core correspondence)

---

## Multi-Modal Caching

### Processor Caching
Auto-enabled to avoid reprocessing same multi-modal inputs.

### IPC Caching
Auto-enabled with 1:1 API (`P0`) to engine core (`P1`) correspondence.
- **Key-replicated cache (default):** keys in both P0 and P1, data only in P1
- **Shared-memory cache (`mm_processor_cache_type="shm"`):** keys on P0, data in shared memory accessible by all processes. More efficient when TP > 1.

### Configuration
- `mm_processor_cache_gb` (default: 4 GiB) — adjust cache size
- `mm_processor_cache_gb=0` — disable both IPC and processor caching

### Cache Placement Table

| Type | Cache Type | P0 Cache | P1 Engine Cache | P1 Worker Cache | Max Memory |
|------|------------|----------|----------------|----------------|------------|
| `lru` | Processor | K+V | N/A | N/A | `mm_processor_cache_gb * data_parallel_size` |
| `lru` | Key-Replicated | K | K+V | N/A | `mm_processor_cache_gb * api_server_count` |
| `shm` | Shared Memory | K | N/A | V | `mm_processor_cache_gb * api_server_count` |
| N/A | Disabled | N/A | N/A | N/A | 0 |

K = hashes of multi-modal items, V = processed tensor data

---

## CPU Resources for GPU Deployments

V1 uses multi-process architecture. Minimum processes for `N` GPUs:
- 1 API server
- 1 engine core
- N GPU workers
- **Total: `2 + N` processes**

### Minimum CPU Requirements
- **Minimum = `2 + N` physical cores** (1 API, 1 engine, 1 per GPU worker)
- Engine core runs a busy loop — very sensitive to CPU starvation
- More cores improves performance (OS, PyTorch background threads also need CPU)
- **Hyperthreading:** 1 vCPU = 1 hyperthread = 0.5 physical core. Need `2 × (2 + N)` vCPUs minimum.

### Data Parallel / Multi-API Server Formula
```
Minimum physical cores = A + DP + N + (1 if DP > 1 else 0)
```
Where `A` = API server count (default: DP), `DP` = data parallel size, `N` = total GPUs.

Example: DP=4, TP=2, 8 GPUs → 4 API + 4 engine + 8 workers + 1 DP coordinator = **17 processes**

### Performance Impact of CPU Underprovisioning
- Input processing throughput (tokenization, chat templates, multi-modal loading)
- Scheduling latency (engine core scheduler → token dispatch to GPU workers)
- Output processing (detokenization, networking, streaming)

If GPU utilization is lower than expected, CPU contention may be the bottleneck.

---

## Attention Backend Selection

Automatically selected based on GPU architecture, model type, and configuration. Can be manually specified for optimal performance.

Full feature matrix: https://docs.vllm.ai/en/stable/design/attention_backends/

---

## Related Links

- Memory conservation guide: https://docs.vllm.ai/en/stable/configuration/conserving_memory/
- torch.compile design: https://docs.vllm.ai/en/stable/design/torch_compile/
- Optimization levels design: https://docs.vllm.ai/en/stable/design/optimization_levels/
- V1 process architecture: https://docs.vllm.ai/en/stable/design/arch_overview/
- Attention backend features: https://docs.vllm.ai/en/stable/design/attention_backends/
- CPU installation / tuning: https://docs.vllm.ai/en/stable/getting_started/installation/cpu/
- Chunked prefill papers: https://arxiv.org/pdf/2401.08671 / https://arxiv.org/pdf/2308.16369
