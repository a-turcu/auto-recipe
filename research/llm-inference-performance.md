# LLM Inference Performance: Research & Missing Knobs

## How LLM Inference Performance is Measured

| Metric | Acronym | What it measures |
|--------|---------|-----------------|
| **Throughput** | TPS (tokens/sec) | Total tokens generated per second across all requests |
| **Output TPS** | — | Tokens/sec in the decode phase only |
| **Total TPS** | — | Combined prefill + decode throughput |
| **Time to First Token** | TTFT (ms) | Latency from request to first output token (prefill-bound) |
| **Time per Output Token** | TPOT (ms) | Latency between subsequent tokens (decode-bound) |
| **Requests per Second** | RPS | How many requests are completed per second |

Benchmark workloads are specified as `prompt_len/output_len` (e.g., `8k/1k` = 8192 input tokens, 1024 output tokens), with a request rate and number of prompts.

---

## Parameters That Influence Performance

### 1. GPU Hardware (Biggest Impact)

The recipes span **H800 -> H200 -> B200 -> A100 -> H100 -> AMD MI300X/MI325X/MI355X -> Jetson/DGX Spark**. Performance varies dramatically:

- **Kimi-K2** on 16x H200: 2294 total TPS (10k RPS) -> 3054 with DCP (+33%)
- **Kimi-K2** on 16x H800: only 91 total TPS (1 RPS) -- ~25x slower
- **Nemotron-3-Nano** on 1x H200: 31,656 total TPS -- small models shine on single GPU
- **DeepSeek-V3** on 8x H200: 543 total TPS (FP8, 8k/1k)
- **GLM-4.x** on 8x H200: 5,864 total TPS (FP8, 8k/1k)

**Key takeaway**: GPU generation (Hopper vs Blackwell) and interconnect bandwidth (NVLink) are the dominant hardware factors.

### 2. Quantization

| Method | Where Used | Effect |
|--------|-----------|--------|
| **FP8 (native)** | DeepSeek-V3, GLM, Kimi-K2, Ring-1T | Reduces KV cache memory ~50%, minimal accuracy loss |
| **FP4 (native)** | DeepSeek-V3 on B200, Mistral-Large-3 NVFP4 | Blackwell-native, significant speedup |
| **BF16** | Qwen3, MiMo-V2 | Full precision, more memory, baseline performance |
| **Int8 per-channel** | Gemma4 MoE | Weight-only quantization |
| **QAT W4A16** | Gemma4 | 4-bit weights, 16-bit activations (from training) |
| **FP8 KV cache** | Kimi-K2, Nemotron, Ring-1T | `--kv-cache-dtype fp8` -- halves KV cache memory |

**Key insight**: Native FP8/FP4 checkpoints (trained in low precision) outperform post-training quantization. KV cache dtype matters as much as model weight dtype for memory-bound workloads.

### 3. Speculative Decoding

Multiple methods are available, each with different trade-offs:

| Method | Best For | Recipes Using It |
|--------|----------|-----------------|
| **MTP (Multi-Token Prediction)** | Models with native MTP heads | GLM-4.x (up to 5-token MTP), Gemma4 (assistant models) |
| **Draft Model** | Any model with a small sibling | Gemma4 |
| **EAGLE** | Low-latency, general purpose | -- |
| **N-gram** | Lightweight, no extra model | -- |
| **Suffix Decoding** | Dynamic speculation, no draft model | -- |
| **PARD** | Low draft latency | -- |
| **MLP speculator** | Compatible models | -- |

MTP with `num_speculative_tokens=1` is the recommended starting point for GLM-4.x (higher values drop acceptance rate significantly). Gemma4 uses 2-8 speculative tokens depending on model size.

**Key insight**: Speculative decoding is lossless (algorithmically identical output) and provides the best gains at medium-to-low QPS where the workload is memory-bound.

### 4. Memory & Scheduling Parameters

| Parameter | What it controls | Typical range |
|-----------|-----------------|---------------|
| `--gpu-memory-utilization` | % of GPU RAM allocated to vLLM | 0.80-0.97 (0.97 for Ring-1T) |
| `--max-model-len` | Max context length | 8k-262k (recipes recommend reducing from default) |
| `--max-num-seqs` | Max concurrent sequences | 1 (TP+PP) to 256 (DP+EP) |
| `--max-num-batched-tokens` | Max tokens per scheduling step | 1k-32k |
| `--enable-chunked-prefill` | Chunk large prefill requests | Kimi-K2 (TP+PP), Gemma4 |
| `--no-enable-prefix-caching` | Disable prefix caching (for benchmarking) | All recipes |
| `--async-scheduling` | Async scheduler for throughput | Nemotron, Gemma4 |
| `--swap-space` | CPU swap for paging | 16-32 GB |

**Key insight**: `max-num-batched-tokens` and `gpu-memory-utilization` are the main knobs for tuning throughput vs. latency trade-offs. Prompt-heavy workloads use 32k; low-latency uses 8k-16k.

### 5. Attention Backend

| Backend | Platform | Recipes |
|---------|----------|---------|
| **FlashInfer** | NVIDIA | DeepSeek-V3 (FP4/FP8 MoE), default for NVIDIA |
| **FlashAttention** | NVIDIA | Default fallback |
| **Aiter + FlashAttention** | AMD ROCm | Qwen3, Ring-1T |

Environment flags like `VLLM_USE_FLASHINFER_MOE_FP4=1`, `VLLM_FLASHINFER_MOE_BACKEND=throughput`, and `VLLM_ROCM_USE_AITER=1` are critical for AMD and FP4 MoE workloads.

### 6. Parallelism Strategy

| Strategy | When to Use | Example |
|----------|------------|---------|
| **Tensor Parallel (TP)** | Low latency, single request | Kimi-K2 TP=8+PP=2, Ring-1T TP=8 |
| **Data Parallel (DP)** | High throughput, many requests | Kimi-K2 DP+EP=16 |
| **DP + Expert Parallel (EP)** | MoE models, high load | DeepSeek-V3, Kimi-K2 |
| **Disaggregated CB (DCP)** | Throughput boost | Kimi-K2 `-dcp 8` (+33% throughput) |

**Key insight**: TP is better for latency, DP+EP is better for throughput on MoE models.

### 7. Fine-Grained Tuning

- **`--compilation-config`**: Ring-1T uses `{"use_inductor": false}` for AMD
- **`--mamba-ssm-cache-dtype`**: Nemotron uses `float32` for accuracy or `float16` for performance
- **`--limit-mm-per-prompt`**: Gemma4 limits image/audio tokens to free KV cache
- **`--generation-config vllm`**: MiMo/Gemma4 prevents checkpoint capping `max_tokens` to 256
- **CUDA Graphs**: Referenced in vLLM design docs for kernel fusion and launch overhead reduction
- **torch.compile**: Referenced in design docs for graph optimization
- **Dual Batch Overlap (DBO)**: Design doc shows overlap of prefill and decode batches

---

## vLLM Recipes: What's Missing from the Table

The official vLLM recipes (recipes.vllm.ai) cover about **15-20%** of the available performance knobs. Even when a user fills in the model, GPU, parallelism strategy, and quantization, there are **many layers of tuning** they're missing.

### 1. Kernel Selection (Critical for MoE)

None of the recipes set `--moe-backend` or `--linear-backend`. These control which GEMM kernels are used and have measurable throughput impact:

- **`--moe-backend`**: `deep_gemm` (FP8 block-quantized), `cutlass`, `flashinfer_trtllm`, `marlin`, `humming`, `aiter`, etc.
- **`--linear-backend`**: `flashinfer_cudnn` (fastest on Hopper/Blackwell), `cutlass`, `marlin`, `machete`

For MoE models like DeepSeek, Kimi-K2, and Qwen3-Coder, this is one of the biggest missing knobs.

### 2. CUDA Graph & Compilation Optimization

The recipes never mention:

- **`--optimization-level`**: `-O1` (fast startup, ~95% of `-O2` performance) vs `-O2` (full cudagraphs + fusions, slow startup)
- **`--cudagraph-capture-sizes`**: Auto-generates `[1,2,4] + range(8,256,8) + range(256,max+1,16)`, but for workloads with predictable batch sizes, manually specifying these avoids capturing useless graphs
- **`--max-cudagraph-capture-size`**: Default is `min(max_num_seqs*2, 512)` -- if your typical batch is 16, capturing graphs up to 512 wastes GPU memory
- **`--enable-flashinfer-autotune`**: Runs kernel autotuning during warmup; can give 5-15% throughput improvement on specific hardware
- **`--performance-mode`**: `interactivity` (low latency at small batch) vs `throughput` (aggressive batching)

### 3. KV Cache Management Beyond `kv-cache-dtype`

Recipes mention `--kv-cache-dtype fp8` in a few places but miss:

- **`--kv-cache-dtype-skip-layers`**: Skip KV cache quantization for specific layers (e.g., `'0'`, `'sliding_window'`) to preserve accuracy while saving memory elsewhere
- **`--prefix-caching-hash-algo`**: `xxhash` is significantly faster than the default `sha256` for prefix caching lookups (trades security for speed in single-tenant deployments)
- **`--disable-hybrid-kv-cache-manager`**: By default, vLLM sizes KV cache per layer type (full attention vs sliding window). Disabling this allocates the same size to all layers, which can waste memory on sliding-window layers
- **`--kv-offloading-size`** and **`--kv-offloading-backend`**: KV cache eviction to CPU (native or LMCache) for very long contexts
- **`--watermark`**: Keeping KV cache headroom (e.g., 10%) to avoid preemption thrashing under variable load

### 4. Scheduling Fine-Tuning

Recipes set `max-num-batched-tokens` and `max-num-seqs` but miss:

- **`--max-num-partial-prefills`**: Default 1; increasing this allows more prompts to be chunked in parallel
- **`--max-long-partial-prefills`** and **`--long-prefill-token-threshold`**: Shorter prompts can "jump the queue" in front of long ones, reducing tail latency
- **`--scheduling-policy`**: `priority` scheduling for SLA-based request prioritization
- **`--stream-interval`**: Larger values (e.g., 10) reduce host overhead by batching token sends
- **`--prefill-schedule-interval`**: Aligns prefill admission across DP ranks for better per-step balance

### 5. Memory & CPU Tuning

- **`--numa-bind`**: Binding workers to local NUMA nodes gives 5-15% improvement on multi-socket servers. Never mentioned in any recipe.
- **`--safetensors-load-strategy`**: `prefetch` loads weights into OS page cache for faster restarts
- **`--safetensors-prefetch-num-threads`**: More threads = faster model loading on network storage
- **`--cpu-offload-gb`**: Offload weights to CPU when model doesn't fit entirely in VRAM
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`**: Reduces memory fragmentation (environment variable, not a CLI flag)

### 6. Environment Variables (Zero Coverage)

The recipes don't mention any of these:

| Variable | Impact |
|----------|--------|
| `VLLM_USE_FASTOKENS=1` | Faster BPE tokenization (Rust backend) |
| `VLLM_FLOAT32_MATMUL_PRECISION=medium` | BF16 matmul precision; significant throughput gains on Hopper/Blackwell |
| `VLLM_USE_DEEP_GEMM=1` / `VLLM_MOE_USE_DEEP_GEMM=1` | DeepGEMM kernels for FP8 -- critical for MoE throughput |
| `VLLM_USE_FLASHINFER_SAMPLER=1` | Faster top-k/top-p sampling for batch sizes >= 8 |
| `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` | Cache autotuning results across restarts |
| `VLLM_FLASHINFER_ALLREDUCE_BACKEND=mnnvl` | Better all-reduce for multi-NVLink interconnects |
| `VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE` | FlashInfer workspace buffer. Increase if hitting OOM with FlashInfer attention. |
| `VLLM_BATCH_INVARIANT=False` | Non-deterministic but faster (default is already False) |
| `VLLM_DEEP_GEMM_WARMUP=skip` | Reduces startup time for FP8 MoE |
| `VLLM_USE_FUSED_MOE_GROUPED_TOPK=1` | Fused MoE routing -- critical for MoE performance |
| `VLLM_XGRAMMAR_CACHE_MB=512` | Cache for structured output generation |
| `VLLM_MEDIA_LOADING_THREAD_COUNT=16` | Faster multimodal media loading |

### 7. Distributed & Communication Tuning

- **`--enable-dbo`**: Dual batch overlap -- overlaps computation with communication, hiding NCCL latency
- **`--dcp-comm-backend`**: `a2a` reduces NCCL calls from 3 to 2 per layer for MLA models
- **`--all2all-backend`**: `deepep_high_throughput`, `flashinfer_nvlink_two_sided`, etc. -- different backends for different interconnects
- **`--enable-ep-weight-filter`**: Skip non-local expert weights during model loading for EP
- **`--enable-eplb`**: Expert parallelism load balancing to avoid hot-spot experts
- **`VLLM_USE_RAY_COMPILED_DAG_OVERLAP_COMM`**: Overlap communication with computation in Ray deployments
- **`VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE=shm`**: Shared memory instead of NCCL for intra-node Ray communication

### 8. LoRA Performance (Not Mentioned at All)

- **`--fully-sharded-loras`**: Shard all LoRA computation with tensor parallelism
- **`--specialize-active-lora`**: CUDA graph optimization for variable LoRA usage
- **`--lora-target-modules`**: Restrict LoRA to specific modules to reduce computation

### 9. Design-Level Optimizations (Referenced in Docs but Never in Recipes)

From the vLLM design docs:

- **CUDA Graphs**: Kernel fusion and launch overhead reduction -- recipes assume defaults
- **torch.compile**: Graph optimization passes (`fuse_norm_quant`, `fuse_act_quant`, `fuse_rope_kvcache`, etc.) -- each adds 3-8% throughput
- **Dual Batch Overlap (DBO)**: Overlaps prefill and decode batches -- recipes never enable this
- **vLLM IR**: Functional IR for better optimization -- transparent but worth noting
- **Optimization Levels**: `-O0` through `-O3` with increasingly aggressive fusions

---

## Summary: What's Missing

The recipes cover about **15-20%** of the available performance knobs. The biggest gaps are:

1. **Kernel selection** (`--moe-backend`, `--linear-backend`, `--enable-flashinfer-autotune`)
2. **CUDA graph tuning** (`--optimization-level`, `--cudagraph-capture-sizes`, `--performance-mode`)
3. **Environment variables** (at least 12+ that affect throughput/latency)
4. **NUMA binding** (5-15% on multi-socket servers, completely absent)
5. **KV cache fine-tuning** (`--watermark`, `--kv-cache-dtype-skip-layers`, `--prefix-caching-hash-algo`)
6. **Scheduling tuning** (`--max-num-partial-prefills`, `--scheduling-policy`, `--stream-interval`)
7. **Communication optimization** (`--enable-dbo`, `--all2all-backend`, `--dcp-comm-backend`)
8. **Compilation optimization** (`torch.compile` pass configuration via `--compilation-config`)

The recipes are designed for "get it working" scenarios. For "get it fast" scenarios, there's a whole additional layer of tuning that no recipe covers.

---

## Top 10 Highest-Impact Missing Knobs

If you can only add a few, these give the most bang for the buck:

1. **`--max-num-batched-tokens`** -- The single most impactful throughput knob. Set to 8192+ for large GPU / small model.
2. **`--kv-cache-dtype fp8`** -- Halves KV cache memory, enabling 2x concurrency.
3. **`--enable-flashinfer-autotune`** -- Auto-selects best attention kernel for your hardware.
4. **`--optimization-level -O1`** -- Much faster startup with minimal performance loss.
5. **`--numa-bind`** -- 5-15% improvement on multi-socket servers.
6. **`VLLM_USE_FASTOKENS=1`** -- Faster tokenization for BPE models.
7. **`--moe-backend deep_gemm`** (for MoE models) -- Best FP8 MoE kernel.
8. **`--watermark 0.1`** -- Prevents preemption thrashing under variable load.
9. **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** -- Reduces memory fragmentation.
10. **`VLLM_FLOAT32_MATMUL_PRECISION=medium`** -- BF16 matmul precision for significant throughput gains on Hopper+.
