# vLLM Flags & Environment Variables: Complete Reference

> **Scope:** Live serving (`vllm serve`). Not offline batching.
> **Source:** vLLM source code (commit `main`, June 2026), official docs at docs.vllm.ai, and empirical research.
> 
> Every flag below is documented with: what it does, default value, conditions under which to set it, and a rule or heuristic.

---

## Table of Contents

1. [Model Loading](#1-model-loading)
2. [Model Behavior](#2-model-behavior)
3. [Quantization & DType](#3-quantization--dtype)
4. [Parallelism & Distributed](#4-parallelism--distributed)
5. [Memory & KV Cache](#5-memory--kv-cache)
6. [Scheduler & Batching](#6-scheduler--batching)
7. [Attention](#7-attention)
8. [Compilation & CUDA Graphs](#8-compilation--cuda-graphs)
9. [Speculative Decoding](#9-speculative-decoding)
10. [MoE Kernels](#10-moe-kernels)
11. [LoRA](#11-lora)
12. [API Server (Frontend)](#12-api-server-frontend)
13. [Performance Environment Variables](#13-performance-environment-variables)
14. [Multimodal & Media](#14-multimodal--media)
15. [Logging & Observability](#15-logging--observability)
16. [Distributed Communication Env Vars](#16-distributed-communication-env-vars)

---

## 1. Model Loading

### `--model`
| | |
|---|---|
| **Default** | `Qwen/Qwen3-0.6B` |
| **What it does** | Name or path of the Hugging Face model. Used as the `model_name` tag in Prometheus metrics if `--served-model-name` is not set. |
| **Rule** | Always required. Set to the HF repo ID or local path. |

### `--tokenizer`
| | |
|---|---|
| **Default** | Same as `--model` |
| **What it does** | Name or path of the tokenizer. |
| **Rule** | Only set if you need a different tokenizer than the model's default (rare). |

### `--tokenizer-mode`
| | |
|---|---|
| **Default** | `auto` |
| **Choices** | `auto`, `deepseek_v32`, `deepseek_v4`, `hf`, `mistral`, `slow` |
| **What it does** | `auto` uses `mistral_common` for Mistral models, HF fast tokenizer for everything else. `hf` always uses HF fast tokenizer. `slow` always uses slow tokenizer. `mistral` always uses `mistral_common`. |
| **Rule** | Leave as `auto`. Set to `hf` if you want explicit HF tokenizer. Set to `slow` if you encounter tokenizer bugs (rare). |

### `--load-format`
| | |
|---|---|
| **Default** | `auto` |
| **Choices** | `auto`, `pt`, `safetensors`, `instanttensor`, `npcache`, `dummy`, `tensorizer`, `runai_streamer`, `runai_streamer_sharded`, `bitsandbytes`, `sharded_state`, `gguf`, `mistral`, `modelexpress` |
| **What it does** | `auto` tries safetensors first, falls back to pytorch bin. `dummy` initializes random weights (profiling only). `tensorizer` uses CoreWeave's fast weight loader. |
| **Rule** | Leave as `auto` for most cases. Use `tensorizer` for fast loading on compatible infra. Use `dummy` for memory profiling. |

### `--safetensors-load-strategy`
| | |
|---|---|
| **Default** | `None` (auto-detect) |
| **Choices** | `None`, `lazy`, `eager`, `prefetch`, `torchao` |
| **What it does** | Controls how safetensors weights are loaded. `None`: memory-mapped with auto-prefetch on NFS. `lazy`: memory-mapped, no prefetch. `eager`: read entire file into CPU RAM upfront (recommended for NFS/Lustre). `prefetch`: read into OS page cache. |
| **Rule** | **Leave as `None`** for local SSD/NVMe storage. **Set to `eager`** when loading from network filesystems (NFS, Lustre) to avoid slow random reads. **Set to `prefetch`** for high-latency storage. |

### `--dtype`
| | |
|---|---|
| **Default** | `auto` |
| **Choices** | `auto`, `bfloat16`, `float16`, `float32`, `half` |
| **What it does** | `auto` uses FP16 for FP32/FP16 models, BF16 for BF16 models. `half` = FP16. |
| **Rule** | Leave as `auto`. Set to `bfloat16` if you want explicit BF16. Set to `half` for AWQ models. |

### `--max-model-len`
| | |
|---|---|
| **Default** | `None` (auto-derived from model config) |
| **What it does** | Maximum sequence length (prompt + output). Supports human-readable: `1k`, `1K`, `25.6k`, `-1` or `auto` for auto-fit. |
| **Rule** | **Leave unset** to use model's native max length. **Set explicitly** to a lower value when you want to fit a larger KV cache (shorter context = more KV cache slots). **Use `-1` or `auto`** to let vLLM find the max length that fits in your GPU memory. This is one of the most impactful memory knobs — reducing from 128k to 32k can 4x your available KV cache slots. |

### `--trust-remote-code`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Trust remote code from Hugging Face when downloading model and tokenizer. |
| **Rule** | Set to `True` for models that require custom code (e.g., some community models). |

### `--revision`
| | |
|---|---|
| **Default** | `None` (default version) |
| **What it does** | Specific model version (branch, tag, or commit ID). |
| **Rule** | Set when you need a specific model revision. |

### `--download-dir`
| | |
|---|---|
| **Default** | HF default cache (`~/.cache/huggingface`) |
| **What it does** | Directory to download and load weights from. |
| **Rule** | Set to a persistent volume in containerized deployments to avoid re-downloading. |

### `--ignore-patterns`
| | |
|---|---|
| **Default** | `['original/**/*']` |
| **What it does** | File patterns to ignore when loading model weights. |
| **Rule** | Leave as default to skip duplicate Llama checkpoints. Only change if you have a custom checkpoint structure. |

---

## 2. Model Behavior

### `--enforce-eager`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | When `True`, disables CUDA graphs and torch.compile entirely. Falls back to pure eager-mode PyTorch. When `False`, uses CUDA graphs + eager hybrid for max performance. |
| **Rule** | **NEVER set to `True` in production** — it kills throughput (30-50% loss). Only set for debugging CUDA graph issues, or on hardware that doesn't support CUDA graphs. |

### `--served-model-name`
| | |
|---|---|
| **Default** | Same as `--model` |
| **What it does** | Model name(s) exposed in the API. Accepts multiple names. The first name is used in API responses and Prometheus `model_name` tag. |
| **Rule** | Set to a user-friendly name if the HF model ID is ugly/long. Useful for multi-model routing aliases. |

### `--seed`
| | |
|---|---|
| **Default** | `0` |
| **What it does** | Global random seed for reproducibility. Must be set because TP workers would otherwise sample different tokens. |
| **Rule** | Change from `0` if you want different random behavior across runs. Keep `0` for reproducibility. |

### `--max-logprobs`
| | |
|---|---|
| **Default** | `20` |
| **What it does** | Maximum number of log probabilities to return. `-1` means no cap (can OOM). |
| **Rule** | Increase if your application needs more logprobs. Keep low for production to avoid OOM. |

### `--disable-sliding-window`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Disables sliding window attention, capping context to the sliding window size. |
| **Rule** | Set to `True` on models with sliding window (e.g., Mistral, Gemma) if you don't need the windowing behavior. Ignored for non-sliding-window models. |

### `--generation-config`
| | |
|---|---|
| **Default** | `auto` |
| **What it does** | Controls generation config loading. `auto` loads from model path. `vllm` uses vLLM defaults (no model-specific config loaded). |
| **Rule** | Set to `vllm` for some models (e.g., MiMo, Gemma4) to prevent the checkpoint from capping `max_tokens` to 256. |

### `--override-generation-config`
| | |
|---|---|
| **Default** | `{}` |
| **What it does** | Merges/overrides the generation config. E.g., `{"temperature": 0.5}`. |
| **Rule** | Use when you want server-wide default generation parameters. |

---

## 3. Quantization & DType

### `--quantization` / `-q`
| | |
|---|---|
| **Default** | `None` (auto-detect from model config) |
| **Choices** | `fp8`, `awq`, `gptq`, `compressed-tensors`, `mxfp4`, `bitsandbytes`, `marlin`, `qqq`, `experts`, `None` |
| **What it does** | Weight quantization method. If `None`, checks `quantization_config` in model config. If that's `None`, assumes unquantized weights. |
| **Rule** | **Leave unset** for auto-detection. Set explicitly if the model has multiple quantization variants and you want to force one. For FP8 on Hopper+, native FP8 checkpoints (trained in low precision) outperform post-training quantization. |

### `--kv-cache-dtype`
| | |
|---|---|
| **Default** | `auto` (uses model data type) |
| **Choices** | `auto`, `fp8` (=`fp8_e4m3`), `fp8_e5m2`, `bfloat16` |
| **What it does** | Data type for KV cache storage. `fp8` halves KV cache memory usage. `bfloat16` overrides DeepSeekV3.2's default fp8 back to bf16. |
| **Rule** | **Enable `fp8` on dedicated VRAM GPUs (A100/H100/H200/B200)** — halves KV cache memory, enables ~2x concurrency. **Disable on unified-memory systems (DGX Spark/GB10)** — the performance cost outweighs memory savings on those platforms. Only enable if KV cache utilization exceeds ~60% and you're memory-bound. For DeepSeekV3.2, set to `bfloat16` to override the model's default fp8 if you need higher precision. |

### `--kv-cache-dtype-skip-layers`
| | |
|---|---|
| **Default** | `None` |
| **What it does** | Skip KV cache quantization for specific layers (e.g., `'0'`, `'sliding_window'`). |
| **Rule** | Use when `--kv-cache-dtype fp8` causes accuracy degradation and you want to selectively preserve precision in critical layers. |

### `--allow-deprecated-quantization`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Allow loading deprecated quantization methods. |
| **Rule** | Only set `True` if you need to load an older quantized model that uses a deprecated scheme. |

---

## 4. Parallelism & Distributed

### `--tensor-parallel-size` / `-tp`
| | |
|---|---|
| **Default** | `1` |
| **What it does** | Number of GPUs to split tensor parallel across. Distributes layers across GPUs. |
| **Rule** | **Set to `1`** if the model fits on a single GPU (adds unnecessary communication overhead otherwise). **Set to N** (number of GPUs per node) for models that exceed single-GPU memory. **TP > PP** for latency-sensitive workloads. For MoE models, consider DP+EP instead for throughput. |

### `--pipeline-parallel-size` / `-pp`
| | |
|---|---|
| **Default** | `1` |
| **What it does** | Number of pipeline parallel stages. Splits model along layers. |
| **Rule** | **Set to number of nodes** when multi-node (e.g., `-pp 2` for 2 nodes). **Use for uneven GPU splits** where TP can't divide evenly. For single-node without NVLink (e.g., L40S), PP may outperform TP due to lower communication overhead. |

### `--data-parallel-size` / `-dp`
| | |
|---|---|
| **Default** | `1` |
| **What it does** | Number of data parallel groups. Data parallelism replicates the model across groups. For MoE models, experts are sharded across `tp_size * dp_size`. |
| **Rule** | **Use DP+EP for MoE models under high QPS** — data parallelism with expert parallelism gives the best throughput. For dense models, use independent vLLM instances instead of `-dp`. |

### `--enable-expert-parallel` / `-ep`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Use expert parallelism instead of tensor parallelism for MoE layers. Experts are distributed across GPUs instead of sharding them tensor-parallel. |
| **Rule** | **Enable for MoE models** (DeepSeek, Mixtral, Qwen-MoE, Kimi-K2) when doing DP+EP. Combine with `--data-parallel-size`. TP is better for latency, DP+EP is better for throughput. |

### `--all2all-backend`
| | |
|---|---|
| **Default** | `allgather_reducescatter` |
| **Choices** | `allgather_reducescatter`, `deepep_high_throughput`, `deepep_low_latency`, `flashinfer_all2allv`, `flashinfer_nvlink_one_sided`, `flashinfer_nvlink_two_sided`, `mori_high_throughput`, `mori_low_latency`, `naive`, `nixl_ep`, `pplx` |
| **What it does** | Communication backend for MoE expert parallel all-to-all. |
| **Rule** | **Leave default** (`allgather_reducescatter`) for most setups. Use `deepep_high_throughput` for MoE on NVLink. Use `flashinfer_nvlink_two_sided` for dense models with FlashInfer. |

### `--expert-placement-strategy`
| | |
|---|---|
| **Default** | `linear` |
| **Choices** | `linear`, `round_robin` |
| **What it does** | How experts are placed across ranks. `linear`: contiguous (rank 0 has experts [0,1], rank 1 has [2,3]). `round_robin`: interleaved (rank 0 has [0,2], rank 1 has [1,3]). |
| **Rule** | **Default `linear`** for most models. **Use `round_robin`** for grouped expert models with no redundant experts to improve load balancing. |

### `--enable-ep-weight-filter`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | When expert parallelism is active, each rank only loads its own expert shard from disk. Drastically reduces storage I/O for MoE models with per-expert weight files (DeepSeek, Mixtral, Kimi-K2.5). |
| **Rule** | **Enable for MoE models with per-expert weight tensors**. No effect on fused-expert checkpoints or dense models. |

### `--enable-eplb`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Expert parallelism load balancing. Avoids hot-spot experts by rebalancing expert assignment dynamically. |
| **Rule** | **Enable for MoE deployments** where expert load imbalance is observed (uneven token-to-expert routing). |

### `--distributed-executor-backend`
| | |
|---|---|
| **Default** | Auto-selected |
| **Choices** | `mp` (multiprocessing), `ray` |
| **What it does** | Backend for distributed workers. `mp` for single-node. `ray` for multi-node. |
| **Rule** | **Leave unset** — vLLM auto-selects. Set to `ray` for multi-node deployments. |

### `--numa-bind`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Bind GPU worker subprocesses to their local NUMA node (CPUs and memory). On PCT-capable Xeons, also auto-binds to PCT priority cores. |
| **Rule** | **Always enable on multi-socket servers** (2+ CPU sockets). Gives 5-15% throughput improvement by localizing memory access. Not applicable to single-NUMA systems like DGX Spark/GB10. |

### `--numa-bind-nodes`
| | |
|---|---|
| **Default** | Auto-detect |
| **What it does** | Manual NUMA node assignment per GPU. E.g., `[0, 0, 1, 1]` for 4 GPUs with GPUs 0-1 on node 0 and 2-3 on node 1. |
| **Rule** | **Leave unset** for auto-detection. Set manually if auto-detection gets the topology wrong (rare). |

### `--disable-custom-all-reduce`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Disable custom all-reduce kernel, fall back to NCCL. |
| **Rule** | **Leave as `False`** (custom all-reduce is faster). Set to `True` if you encounter NCCL compatibility issues with the custom kernel. |

### `--decode-context-parallel-size` / `-dcp`
| | |
|---|---|
| **Default** | `1` |
| **What it does** | Reuse TP-group GPUs for decode context parallelism. `tp_size` must be divisible by `dcp_size`. |
| **Rule** | **Experiment with `-dcp N` for throughput**, especially for long-context models. Kimi-K2 on H200 saw +33% throughput with DCP. Only beneficial for models where decode is the bottleneck. |

### `--enable-dbo`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Dual batch overlap — overlaps prefill and decode computation within the same iteration. |
| **Rule** | **Enable for mixed workloads** (both prefill and decode in the same batch). Most beneficial under moderate-to-high QPS where there's a natural mix of prefill and decode. |

### `--nnodes`, `--node-rank`, `--master-addr`, `--master-port`
| | |
|---|---|
| **Defaults** | `--nnodes 1`, `--node-rank 0`, `--master-addr 127.0.0.1`, `--master-port 29501` |
| **What it does** | Multi-node distributed inference configuration (for `mp` backend). |
| **Rule** | Only set for multi-node deployments without Ray. Head node: `--nnodes N --node-rank 0`. Worker nodes: `--nnodes N --node-rank 1..N-1 --headless`. |

---

## 5. Memory & KV Cache

### `--gpu-memory-utilization`
| | |
|---|---|
| **Default** | `0.92` |
| **Range** | `0.0` – `1.0` |
| **What it does** | Fraction of GPU memory allocated to vLLM. Higher = more KV cache capacity = higher potential concurrency. Lower = leaves room for other processes on the same GPU. |
| **Rule** | **0.90–0.95** for dedicated VRAM GPUs (A100/H100/H200/B200). **0.85** for unified memory (DGX Spark/GB10) — leaves headroom for OS, container, and other processes sharing the pool. **0.50** if running multiple vLLM instances per GPU. Higher values = more KV cache = more concurrent requests. |

### `--block-size`
| | |
|---|---|
| **Default** | `16` (resolved from `None` at runtime) |
| **What it does** | Size of each PagedAttention block in tokens. Larger values reduce cache management overhead but waste more memory (internal fragmentation). |
| **Rule** | **Leave at default (16)** for most models. **Try 32** for very long contexts (>32k tokens) to reduce block table overhead. **Try 8** for small models or memory-constrained environments. |

### `--num-gpu-blocks-override`
| | |
|---|---|
| **Default** | `None` (auto-profiled) |
| **What it does** | Override the number of GPU KV cache blocks. |
| **Rule** | **Leave as `None`** in production. Only for testing/debugging preemption behavior. |

### `--swap-space`
| | |
|---|---|
| **Status** | **DEPRECATED** — removed/silently ignored. |
| **Rule** | Do not use. |

### `--cpu-offload-gb`
| | |
|---|---|
| **Default** | `0` |
| **What it does** | Offload model weights to CPU RAM when model doesn't fit entirely in VRAM. |
| **Rule** | **Set when model exceeds VRAM** but you still want to run it. Trade-off: CPU offload dramatically increases latency. Only use when no other option (no quantization upgrade, no additional GPUs). |

### `--watermark`
| | |
|---|---|
| **Default** | `0.0` (disabled) |
| **Range** | `[0.0, 1.0)` |
| **What it does** | Fraction of total KV cache blocks reserved as headroom when admitting new requests. Prevents preemption thrashing under variable load. |
| **Rule** | **Set to `0.01`-`0.05`** if you observe frequent preemption/thrashing in logs (repeated "running" → "waiting" transitions). Adds a small memory buffer (1-5%) that avoids the cost of repeated preemption. Disabled by default (0.0) — enable when you see instability. |

### `--enable-prefix-caching`
| | |
|---|---|
| **Default** | `True` |
| **What it does** | Cache KV computation for common prompt prefixes. When enabled, repeated prefixes (system prompts, few-shot examples) avoid redundant prefill. |
| **Rule** | **Keep enabled** for chat workloads with shared system prompts or multi-turn conversations. Can be **disabled for benchmarking** to measure raw performance. vLLM auto-disables for models that don't support it. |

### `--prefix-caching-hash-algo`
| | |
|---|---|
| **Default** | Not exposed as CLI flag but controlled by model config. |
| **What it does** | Hash algorithm for prefix cache lookups. |
| **Rule** | Not generally user-configurable; vLLM selects internally. Worth knowing: `xxhash` is faster than `sha256` for lookups but not cryptographically secure. |

### `--disable-hybrid-kv-cache-manager`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | By default, vLLM sizes KV cache per layer type (full attention vs sliding window). Disabling this allocates equal size to all layers, wasting memory on sliding-window layers. |
| **Rule** | **Leave as `False`** (hybrid enabled) — it saves memory by not overallocating for sliding-window layers. Only disable if you encounter issues with the hybrid manager. |

---

## 6. Scheduler & Batching

### `--max-num-seqs`
| | |
|---|---|
| **Default** | **Auto-selected by hardware**: 1024 for H100/MI300x (>=70GB), 256 for other GPUs, 256×world_size for CPU |
| **What it does** | Maximum number of sequences processed concurrently in a single scheduling iteration. Directly controls continuous batching concurrency. |
| **Rule** | **This is the #1 throughput knob for bandwidth-constrained hardware.** On H100+ with large VRAM: start at 256-1024. On small/unified-memory systems (DGX Spark): **cap at 4-8** — above this, per-token bandwidth tax outweighs batching gains and TTFT spikes. For compute-bound workloads (small active-param models), increase aggressively. The runtime default doubles when `performance_mode=throughput`. |

### `--max-num-batched-tokens`
| | |
|---|---|
| **Default** | **Auto-selected by hardware**: 8192 for H100/MI300x serving, 2048 for other GPUs, 2048×world_size for CPU |
| **What it does** | Maximum number of tokens processed in a single scheduling step. Higher values allow larger batches. |
| **Rule** | **The #1 throughput knob for compute-bound hardware.** For latency-sensitive: 4096-8192. For max throughput: 16384-32768. For long-prompt workloads: 32768. Higher = better throughput, worse TTFT. The runtime default doubles when `performance_mode=throughput`. Clamped to `max_num_seqs * max_model_len` at runtime. |

### `--enable-chunked-prefill`
| | |
|---|---|
| **Default** | `True` (auto-detected per model) |
| **What it does** | Chunks long prefill requests into smaller pieces, interleaving them with decode tokens. Reduces TTFT for long prompts at a small throughput cost. |
| **Rule** | **Leave enabled** — it prevents long prompts from blocking decode (head-of-line blocking). vLLM auto-disables for models that don't support it. Only disable if you're certain all prompts are short and you want max throughput. |

### `--max-num-partial-prefills`
| | |
|---|---|
| **Default** | `1` |
| **What it does** | Maximum number of sequences that can be partially prefilled concurrently (in chunked prefill mode). |
| **Rule** | **Increase to 2-4** if you have many concurrent long prompts and want to reduce head-of-line blocking. Only effective with `--enable-chunked-prefill True`. |

### `--max-long-partial-prefills`
| | |
|---|---|
| **Default** | Depends on `max_num_partial_prefills` configuration |
| **What it does** | Number of long prefill requests that can be partially processed before short prompts are prioritized. |
| **Rule** | **Adjust with `--long-prefill-token-threshold`** to let short prompts "jump the queue." Useful for mixed workloads with varying prompt lengths. |

### `--scheduling-policy`
| | |
|---|---|
| **Default** | `fcfs` |
| **Choices** | `fcfs`, `priority` |
| **What it does** | `fcfs`: first come first served. `priority`: requests processed by priority (lower value = higher priority), with FCFS as tiebreaker. |
| **Rule** | **Leave as `fcfs`** for general use. **Use `priority`** when you need SLA-based request prioritization (paying customers vs free tier). |

### `--stream-interval`
| | |
|---|---|
| **Default** | `1` |
| **What it does** | Number of tokens buffered before sending to the client. `1`: each token sent immediately (smoothest streaming). Higher values batch tokens before sending. |
| **Rule** | **Keep at `1`** for real-time streaming applications (chatbots). **Increase to 10-50** to reduce host overhead if streaming latency isn't critical and you want higher throughput. |

### `--async-scheduling`
| | |
|---|---|
| **Default** | `True` (auto-enabled when `None`) |
| **What it does** | Async scheduling avoids gaps in GPU utilization by overlapping scheduling with compute. |
| **Rule** | **Leave enabled** (default). Disable only with a custom scheduler that doesn't support async. |

### `--performance-mode`
| | |
|---|---|
| **Default** | `balanced` |
| **Choices** | `balanced`, `interactivity`, `throughput` |
| **What it does** | Controls runtime behavior profile. `interactivity`: fine-grained CUDA graphs, latency-oriented kernels (best for low concurrency). `throughput`: larger CUDA graphs, more aggressive batching (best for high concurrency). `balanced`: default compromise. |
| **Rule** | **`balanced`** is safe for most deployments. **`interactivity`** for chatbot-style apps with few concurrent users. **`throughput`** for high-load serving (automatically doubles max-num-seqs and max-num-batched-tokens defaults). |

### `--scheduler-cls`
| | |
|---|---|
| **Default** | `None` (auto-selected: `AsyncScheduler` or `Scheduler`) |
| **What it does** | Custom scheduler class. |
| **Rule** | **Leave as `None`**. For expert use only when implementing custom scheduling logic. |

---

## 7. Attention

### `--attention-backend`
| | |
|---|---|
| **Default** | `None` (auto-selected) |
| **Choices** | `flashinfer`, `flash_attn`, `TRITON_ATTN` |
| **What it does** | Attention kernel backend. `flashinfer` is the default for NVIDIA. `flash_attn` is the fallback. |
| **Rule** | **Leave unset** for auto-selection. FlashInfer is preferred on NVIDIA hardware. On AMD ROCm, Aiter + FlashAttention is used. |

### `--block-size`
| | |
|---|---|
| **Default** | `16` |
| **What it does** | PagedAttention block size in tokens. Also see [Memory section](#block-size). |
| **Rule** | Default `16` is well-tuned. See Memory section for tuning guidance. |

### `--enable-flashinfer-autotune`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Runs FlashInfer kernel autotuning during warmup. Finds the optimal kernel configuration for your specific hardware. |
| **Rule** | **Enable in production** for 5-15% throughput improvement. Trade-off: adds warmup time (10-60s depending on model size). Cache the autotune results with `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` to avoid re-tuning on restart. Good for long-running production deployments. |

---

## 8. Compilation & CUDA Graphs

### `--optimization-level`
| | |
|---|---|
| **Default** | `-O2` |
| **Choices** | `-O0`, `-O1`, `-O2`, `-O3` |
| **What it does** | Controls the aggressiveness of compilation optimizations. -O0: fastest startup, no optimizations. -O1: basic optimizations (~95% of -O2 performance, much faster startup). -O2: full cudagraphs + fusions (default). -O3: most aggressive (longest startup, marginal gains over -O2). |
| **Rule** | **`-O2` for production** — best performance/startup trade-off. **`-O1` for development** — near-production performance, much faster restart. **`-O3` only if you benchmark and confirm gains** — the incremental benefit over -O2 is often negligible. **`-O0`** for debugging compilation issues only. |

### `--enforce-eager`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Disables all CUDA graph and torch.compile optimizations. |
| **Rule** | **Never enable in production** — causes 30-50% throughput loss. Only for debugging. |

### `--compilation-config` / `-cc`
| | |
|---|---|
| **Default** | `{}` (auto) |
| **What it does** | Fine-grained compilation configuration. Passed as JSON or `-cc.key=value` pairs. Key subfields: `mode` (compilation mode), `cudagraph_capture_sizes` (custom capture sizes), `backend` (inductor backend). |
| **Rule** | **Leave empty for most cases.** Advanced: `-cc='{"cudagraph_capture_sizes": [1,2,4,8,16,24]}'` if you know your typical batch sizes and want to skip capturing unused graph sizes. `-cc.mode=3` to force VLLM_COMPILE mode. |

### `--cudagraph-capture-sizes` (via `--compilation-config`)
| | |
|---|---|
| **Default** | Auto-generated: `[1, 2, 4] + range(8, 256, 8) + range(256, max+1, 16)` |
| **What it does** | Batch sizes for which CUDA graphs are captured. Each unique batch size needs a separate graph capture. |
| **Rule** | **Override only if your batch sizes are predictable.** For example, if you always batch 16, set `cudagraph_capture_sizes=[16]` to avoid wasting GPU memory on graphs for other sizes. Default is comprehensive but memory-hungry. |

### `--max-cudagraph-capture-size` (via `--compilation-config`)
| | |
|---|---|
| **Default** | `min(max_num_seqs * 2, 512)` |
| **What it does** | Maximum batch size for CUDA graph capture. Graphs for batch sizes above this use eager mode. |
| **Rule** | If your typical batch is small (e.g., 16), capturing graphs up to 512 wastes GPU memory. Reduce this to match your actual max batch size. |

---

## 9. Speculative Decoding

### `--spec-model`
| | |
|---|---|
| **Default** | `None` (disabled) |
| **What it does** | Draft model for speculative decoding. A smaller, faster model that generates candidate tokens. |
| **Rule** | **Enable for medium-to-low QPS workloads** where the GPU is underutilized (<~70%). Speculative decoding is lossless (algorithmically identical output). Best gains when the workspace is memory-bound, not compute-bound. Requires a compatible draft model. |

### `--num-speculative-tokens` / `--spec-tokens`
| | |
|---|---|
| **Default** | Auto (from draft model config) |
| **What it does** | Number of candidate tokens the draft model generates per step. |
| **Rule** | **Start with 1** and benchmark. Higher values increase acceptance rate but also increase draft computation. For GLM-4.x MTP, values >1 drop acceptance rate significantly. For Gemma4, 2-8 works depending on model size. |

### `--spec-method`
| | |
|---|---|
| **Default** | `None` (auto) |
| **Choices** | `none`, `dflash`, `mvls`, `mltlm` |
| **What it does** | Speculative decoding method. |
| **Rule** | Usually not needed to set explicitly — auto-detected from model config. |

---

## 10. MoE Kernels

### `--moe-backend`
| | |
|---|---|
| **Default** | `auto` |
| **Choices** | `auto`, `triton`, `deep_gemm`, `deep_gemm_mega_moe`, `cutlass`, `flashinfer_trtllm`, `flashinfer_cutlass`, `flashinfer_cutedsl`, `marlin`, `humming`, `aiter` |
| **What it does** | Backend for MoE expert computation kernels. |
| **Rule** | **Leave as `auto`** for most setups — `auto` selection is good enough on modern vLLM. **Set to `deep_gemm` explicitly** for FP8 MoE on H100/B200 — gives measurably better throughput for MoE models like DeepSeek, Kimi-K2, Qwen-MoE. On AMD, `aiter` is preferred. `flashinfer_trtllm` and `flashinfer_cutlass` are good alternatives on Hopper+. |

### `--linear-backend`
| | |
|---|---|
| **Default** | `auto` |
| **Choices** | `auto`, `cutlass`, `flashinfer_cutlass`, `flashinfer_trtllm`, `flashinfer_cudnn`, `marlin`, `triton`, `deep_gemm`, `machete`, `fbgemm`, `conch`, `exllama` |
| **What it does** | Backend for quantized linear layer GEMM kernels. |
| **Rule** | **Leave as `auto`** for most setups. `flashinfer_cudnn` is typically fastest on Hopper/Blackwell when available. `flashinfer_trtllm` is also strong. Only pin explicitly if benchmarking shows auto-selection is suboptimal for your specific model and hardware. |

---

## 11. LoRA

### `--enable-lora`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Enable LoRA (Low-Rank Adaptation) support. |
| **Rule** | Enable if you're serving LoRA-adapted models. |

### `--max-loras`
| | |
|---|---|
| **Default** | Depends on configuration |
| **What it does** | Maximum number of concurrent LoRA adapters. |
| **Rule** | Set to expected number of concurrently active LoRA modules. Higher values consume more GPU memory. |

### `--fully-sharded-loras`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Shard all LoRA computation across tensor parallelism groups. |
| **Rule** | **Enable when TP > 1** and LoRA compute is a bottleneck. Adds communication overhead but distributes LoRA work. |

### `--lora-dtype`
| | |
|---|---|
| **Default** | `auto` |
| **What it does** | Data type for LoRA weights. `auto` matches the base model dtype. |
| **Rule** | Leave as `auto` for most cases. |

---

## 12. API Server (Frontend)

### `--host` / `--port`
| | |
|---|---|
| **Defaults** | `--host None` (binds to all interfaces), `--port 8000` |
| **What it does** | Bind address and port for the OpenAI-compatible API server. |
| **Rule** | `--host 0.0.0.0` to expose externally. `--port 8000` is standard. |

### `--served-model-name`
| | |
|---|---|
| **Default** | Same as `--model` |
| **What it does** | API-facing model name. Accepts multiple names for aliasing. |
| **Rule** | Set to a clean name if the HF model ID is ugly. First name is used in API response `model` field and Prometheus tag. |

### `--api-key`
| | |
|---|---|
| **Default** | `None` (no auth) |
| **What it does** | Required API key(s). Clients must present one in the `Authorization` header. |
| **Rule** | **Always set in production** to prevent unauthorized access. Can also use `VLLM_API_KEY` env var. Accepts multiple keys. |

### `--chat-template`
| | |
|---|---|
| **Default** | `None` (uses model's built-in or HF default) |
| **What it does** | Chat template file path or inline Jinja2 template string. |
| **Rule** | Set if the model's default chat template is incorrect or you need custom formatting. |

### `--enable-auto-tool-choice`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Enable automatic tool/function calling for supported models. Requires `--tool-call-parser`. |
| **Rule** | Enable if your application uses function calling. Must also set `--tool-call-parser` to the appropriate parser for your model. |

### `--tool-call-parser`
| | |
|---|---|
| **Default** | `None` |
| **Choices** | `hermes`, `mistral`, `llama3_json`, `llama4_json`, `llama4_pythonic`, `deepseek_v3`, `deepseek_v31`, `deepseek_v32`, `deepseek_v4`, `qwen3_xml`, `qwen3_coder`, `internlm`, `kimi_k2`, `openai`, and many more |
| **What it does** | Parser for model-generated tool calls into OpenAI API format. |
| **Rule** | **Required when `--enable-auto-tool-choice` is set.** Choose the parser matching your model's tool-calling format. |

### `--response-role`
| | |
|---|---|
| **Default** | `assistant` |
| **What it does** | Role name returned when `add_generation_prompt=true`. |
| **Rule** | Change only if your application expects a different role name. |

### `--enable-prompt-tokens-details`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Include `prompt_tokens_details` in API usage responses. |
| **Rule** | Enable if your application needs detailed token usage breakdown. |

### `--max-log-len`
| | |
|---|---|
| **Default** | `None` (unlimited) |
| **What it does** | Max characters of prompt logged. |
| **Rule** | Set to a reasonable value (e.g., 1000) in production to avoid logging large prompts. |

### `--disable-fastapi-docs`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Disable Swagger UI, ReDoc, and OpenAPI schema endpoints. |
| **Rule** | **Set to `True` in production** to reduce attack surface. |

### `--uvicorn-log-level`
| | |
|---|---|
| **Default** | `info` |
| **Choices** | `critical`, `error`, `warning`, `info`, `debug`, `trace` |
| **What it does** | Log level for the uvicorn HTTP server. |
| **Rule** | `info` for normal production. `warning` to reduce noise. `debug` for troubleshooting. |

### `--enable-request-id-headers`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Add `X-Request-Id` header to API responses for request tracing. |
| **Rule** | Enable if you need end-to-end request tracing across your infrastructure. |

### `--api-server-count` / `-asc`
| | |
|---|---|
| **Default** | `data_parallel_size` |
| **What it does** | Number of API server processes. |
| **Rule** | Leave default. Increase if the API server is the bottleneck (CPU-bound on request parsing/serialization). |

### `--lora-modules`
| | |
|---|---|
| **Default** | `None` |
| **What it does** | LoRA module configurations. Can be `name=path` or JSON `{"name": ..., "path": ...}`. |
| **Rule** | Set to pre-load LoRA adapters at server startup. |

### `--enable-server-load-tracking`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Track server load metrics in app state. |
| **Rule** | Enable if you integrate with external load balancers that need server load information. |

### `--enable-tokenizer-info-endpoint`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Expose `/tokenizer_info` endpoint (may leak chat templates and tokenizer config). |
| **Rule** | Enable if clients need to query tokenizer info. Disable in production for security. |

### `--config`
| | |
|---|---|
| **Default** | `None` |
| **What it does** | Read all CLI options from a YAML config file. |
| **Rule** | Useful for complex deployments. See docs.vllm.ai for config file format. |

### `--ssl-*` flags
| | |
|---|---|
| **What they do** | Configure HTTPS for the API server. |
| **Rule** | Set `--ssl-keyfile` and `--ssl-certfile` for HTTPS in production. Behind a reverse proxy (nginx, Traefik), terminate TLS there instead. |

### `--allowed-origins` / `--allowed-methods` / `--allowed-headers`
| | |
|---|---|
| **Defaults** | `["*"]` for all |
| **What they do** | CORS configuration. Accept JSON lists. |
| **Rule** | **Restrict in production** to your frontend domain: `--allowed-origins '["https://myapp.com"]'`. Default allows all origins. |

---

## 13. Performance Environment Variables

### `VLLM_FLOAT32_MATMUL_PRECISION`
| | |
|---|---|
| **Default** | `highest` |
| **Choices** | `highest`, `high`, `medium` |
| **What it does** | Controls PyTorch float32 matmul precision. `medium` uses BF16 for matmuls, giving significant throughput gains on Hopper+ GPUs with minimal accuracy impact. |
| **Rule** | **Set to `medium` on H100/B200/B300** for significant throughput gains. On older GPUs, this has no effect. The `medium` setting uses BF16 matmul precision, which is effectively free performance on Hopper+ hardware. |

### `VLLM_USE_FASTOKENS`
| | |
|---|---|
| **Default** | `0` (disabled) |
| **What it does** | Replaces the Rust BPE tokenizer backend with `fastokens` (github.com/crusoecloud/fastokens). |
| **Rule** | **Set to `1` for BPE-based models** (Llama, Mistral, Qwen, DeepSeek). Improves tokenization throughput. Requires `fastokens` Python package to be installed. Applies to any tokenizer mode loading an HF fast tokenizer. |

### `VLLM_USE_DEEP_GEMM`
| | |
|---|---|
| **Default** | `1` (enabled) |
| **What it does** | Allow use of DeepGEMM kernels for fused MoE operations. |
| **Rule** | **Already enabled by default** for Hopper+. If disabled, set `VLLM_USE_DEEP_GEMM=1` for FP8 models on H100/B200. This is critical for FP8 MoE throughput. |

### `VLLM_MOE_USE_DEEP_GEMM`
| | |
|---|---|
| **Default** | `1` (enabled) |
| **What it does** | Same as above, but scoped to MoE fused ops only. |
| **Rule** | Already enabled. Override only if you need to disable DeepGEMM for non-MoE but keep it for MoE. |

### `VLLM_USE_FLASHINFER_SAMPLER`
| | |
|---|---|
| **Default** | `1` (enabled, auto-detected on capable hardware) |
| **What it does** | Use FlashInfer top-k/top-p sampling kernel. Faster than PyTorch native for batch size >= 8. |
| **Rule** | **Already enabled by default.** Set to `0` to force PyTorch-native path (useful for debugging). |

### `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR`
| | |
|---|---|
| **Default** | None (uses temp directory) |
| **What it does** | Cache directory for FlashInfer kernel autotuning results. When set, autotune results persist across restarts. |
| **Rule** | **Set to a persistent path** when using `--enable-flashinfer-autotune` — avoids re-tuning on every restart. Example: `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/var/lib/vllm/flashinfer_autotune`. |

### `VLLM_FLASHINFER_ALLREDUCE_BACKEND`
| | |
|---|---|
| **Default** | `auto` |
| **Choices** | `auto`, `trtllm`, `mnnvl` |
| **What it does** | FlashInfer fused all-reduce backend. `mnnvl` is optimized for multi-NVLink interconnects. |
| **Rule** | **Leave as `auto`** for most setups. **Try `mnnvl`** on systems with multiple NVLinks (DGX, HGX) — may give better all-reduce throughput. |

### `VLLM_USE_FUSED_MOE_GROUPED_TOPK`
| | |
|---|---|
| **Default** | `1` (enabled) |
| **What it does** | Use fused `grouped_topk` kernel for MoE expert selection (routing). |
| **Rule** | **Keep enabled** — this is critical for MoE performance. Only disable if you suspect a bug in the fused kernel. |

### `VLLM_DEEP_GEMM_WARMUP`
| | |
|---|---|
| **Default** | `relax` |
| **Choices** | `skip`, `full`, `relax` |
| **What it does** | Controls DeepGEMM JIT kernel warmup. `skip`: no warmup (fastest startup, JIT on first use). `full`: warmup with all possible shapes (slowest startup, no JIT during serving). `relax`: heuristic-based warmup (compromise). |
| **Rule** | **`relax` is default** and good for most. Change to `skip` if you want faster startup and can tolerate JIT during first few requests. Change to `full` for latency-critical production where first-request latency matters. |

### `VLLM_BATCH_INVARIANT`
| | |
|---|---|
| **Default** | `0` (disabled) |
| **What it does** | When enabled, produces deterministic results regardless of batch composition. Requires NVIDIA GPU with compute capability >= 9.0 (Hopper). Disabled = faster but non-deterministic. |
| **Rule** | **Leave disabled (`0`)** unless you need bit-exact deterministic results. The non-deterministic path is faster. `1` is valid but may reduce throughput. |

### `VLLM_USE_V2_MODEL_RUNNER`
| | |
|---|---|
| **Default** | `0` (disabled) |
| **What it does** | Enable Model Runner V2, available since vLLM 0.20.0. MRV2 is a ground-up redesign of the GPU model runner: pre-allocates persistent state tensors with `max_num_reqs` rows, treats preemption as completion (simplifies state), assumes async CUDA-stream execution (no CPU sync points), separates persistent CPU state from copied GPU tensors to avoid full copies each step, and modularizes the monolithic `gpu_model_runner.py`. |
| **Rule** | **Leave disabled (`0`) in production today** — MRV2 is under active migration, not feature-complete, and has not been performance-optimized as of June 2026. **Enable for testing** if your model is supported (Qwen3, OPT, DeepSeek-V2-lite, Llama, Mistral as of June 2026). Monitor for when MRV2 becomes the default. Key limitation: not all models or features are supported yet. See [migration tracking issue](https://github.com/vllm-project/vllm/issues/41286). |

### `VLLM_USE_AOT_COMPILE`
| | |
|---|---|
| **Default** | Dynamic: enabled for torch >= 2.10.0 with compile cache available |
| **What it does** | Ahead-of-time compilation during warmup phase. Compilation results are cached and reused. |
| **Rule** | **Keep enabled** — it caches torch.compile results, making subsequent runs faster. Automatically enabled on modern PyTorch. |

### `VLLM_ENABLE_PREGRAD_PASSES`
| | |
|---|---|
| **Default** | `1` (enabled) |
| **What it does** | Inductor pre-grad passes. They don't do anything for vLLM but get run even on cache-hit, costing O(1s) in cold compile times. |
| **Rule** | **Disable to `0`** if you're optimizing cold-start time and don't need the pre-grad passes. PyTorch issue #174502 tracks making this automatic. |

### `VLLM_USE_STANDALONE_COMPILE`
| | |
|---|---|
| **Default** | `1` (enabled) |
| **What it does** | Enables Inductor standalone compile (torch >= 2.9). Ignored in torch <= 2.7. |
| **Rule** | **Keep enabled.** Reduces compilation overhead. |

### `VLLM_DISABLE_COMPILE_CACHE`
| | |
|---|---|
| **Default** | `0` (enabled) |
| **What it does** | Disables the torch.compile artifact cache. |
| **Rule** | **Keep disabled (`0`)** — the cache speeds up subsequent runs. Only set to `1` if you're debugging compilation issues. |

### `VLLM_DISABLE_PYNCCL`
| | |
|---|---|
| **Default** | `0` (disabled) |
| **What it does** | Disable PyNCCL, using `torch.distributed` instead. |
| **Rule** | **Leave as `0`** (PyNCCL enabled). PyNCCL is faster than torch.distributed for most operations. Set to `1` if you encounter PyNCCL-specific issues. |

### `VLLM_WORKER_MULTIPROC_METHOD`
| | |
|---|---|
| **Default** | `fork` |
| **Choices** | `fork`, `spawn` |
| **What it does** | Multiprocessing context for worker processes. `fork` is faster (copy-on-write). `spawn` is slower but more compatible. |
| **Rule** | **Leave as `fork`** for Linux (default). Switch to `spawn` if you encounter issues with `fork` (rare, usually on macOS). |

### `VLLM_USE_BREAKABLE_CUDAGRAPH`
| | |
|---|---|
| **Default** | `0` (disabled) |
| **What it does** | Experimental: breakable CUDA graphs that don't rely on torch.compile. |
| **Rule** | **Leave disabled** — experimental. Keep an eye on this for future releases. |

### `VLLM_MARLIN_USE_ATOMIC_ADD`
| | |
|---|---|
| **Default** | `0` (disabled) |
| **What it does** | Use `atomicAdd` reduction in GPTQ/AWQ Marlin kernel. |
| **Rule** | **Set to `1`** if using GPTQ/AWQ quantization with Marlin kernel. Can give faster Gemm on compatible hardware. |

### `VLLM_ALLOW_LONG_MAX_MODEL_LEN`
| | |
|---|---|
| **Default** | `0` (disabled) |
| **What it does** | Allows specifying a max sequence length greater than the model's config.json maximum. |
| **Rule** | **Set to `1`** only if you're certain the model can handle longer sequences (e.g., you've extended RoPE frequencies). Dangerous — can cause silent incorrectness. |

### `VLLM_ENGINE_ITERATION_TIMEOUT_S`
| | |
|---|---|
| **Default** | `60` |
| **What it does** | Timeout for each engine iteration. |
| **Rule** | **Leave at default.** Increase if serving very long prompts that need >60s for single iteration. |

---

## 14. Multimodal & Media

### `--limit-mm-per-prompt`
| | |
|---|---|
| **Default** | Depends on model |
| **What it does** | Limits the number of multimodal items (images, audio) per prompt to free KV cache. |
| **Rule** | Adjust if your application needs more/fewer media items per request. Gemma4 uses this to limit image/audio token consumption. |

### `--mm-processor-cache-gb`
| | |
|---|---|
| **Default** | `None` (unlimited) |
| **What it does** | Cache size for multimodal processor outputs. |
| **Rule** | Set if you serve many repeated multimodal inputs and want to cache processor results. |

### `VLLM_IMAGE_FETCH_TIMEOUT`
| | |
|---|---|
| **Default** | `5` (seconds) |
| **What it does** | Timeout for fetching images from URLs. |
| **Rule** | Increase if images are large or served over slow networks. |

### `VLLM_MEDIA_LOADING_THREAD_COUNT`
| | |
|---|---|
| **Default** | `8` |
| **What it does** | Thread pool size for parallel media loading. |
| **Rule** | **Increase to 16+** if your workload is media-heavy (many images/videos per request). |

---

## 15. Logging & Observability

### `--disable-log-stats`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Suppresses periodic statistics logging (Scheduler stats, KV cache usage, etc.). |
| **Rule** | **Enable (`True`) in production** to reduce log volume. Disable when tuning/monitoring. |

### `--enable-log-requests`
| | |
|---|---|
| **Default** | `False` |
| **What it does** | Log each request received. |
| **Rule** | Enable for debugging/auditing. Disable in production to avoid log bloat. |

### `VLLM_LOGGING_LEVEL`
| | |
|---|---|
| **Default** | `INFO` |
| **What it does** | Global vLLM logging level. |
| **Rule** | `INFO` for production. `DEBUG` for troubleshooting. `WARNING` to reduce noise. |

### `VLLM_LOG_STATS_INTERVAL`
| | |
|---|---|
| **Default** | `10.0` (seconds) |
| **What it does** | Interval for periodic stats logging (Scheduler, KV cache, throughput). |
| **Rule** | Increase (e.g., `60`) to reduce log volume. Decrease (e.g., `1`) during tuning to get frequent stats. Values <= 0 are clamped to 10. |

### `VLLM_NO_USAGE_STATS`
| | |
|---|---|
| **Default** | `0` (usage stats enabled) |
| **What it does** | Disable telemetry/usage stats sent to vLLM project. |
| **Rule** | **Set to `1`** if you want to opt out of usage statistics collection. |

---

## 16. Distributed Communication Env Vars

### `VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE`
| | |
|---|---|
| **Default** | `auto` |
| **Choices** | `auto`, `nccl`, `shm` |
| **What it does** | Channel type for Ray Compiled Graph communication between pipeline-parallel stages. `nccl` uses NCCL. `shm` uses shared memory + gRPC (faster intra-node). |
| **Rule** | **Leave as `auto`** for most cases. **Set to `shm`** for intra-node PP communication (faster than NCCL when on same machine). Only relevant when using Ray. |

### `VLLM_USE_RAY_COMPILED_DAG_OVERLAP_COMM`
| | |
|---|---|
| **Default** | `0` (disabled) |
| **What it does** | Overlap GPU communication with computation in Ray Compiled Graph. |
| **Rule** | **Set to `1`** if using Ray with PP and want to hide communication latency. Experimental. |

### `VLLM_DISTRIBUTED_USE_SPLIT_GROUP`
| | |
|---|---|
| **Default** | `0` (disabled) |
| **What it does** | Use `torch.distributed.split_group` for CPU/device subgroup creation with mixed backends (cpu:gloo, cuda:nccl). |
| **Rule** | **Leave disabled** for now. Future default once fully stabilized. |

### `VLLM_SKIP_P2P_CHECK`
| | |
|---|---|
| **Default** | `1` (enabled — skip check) |
| **What it does** | Skip P2P capability check for custom all-reduce. |
| **Rule** | **Leave as `1`** (skip). The check is slow and modern NVIDIA GPUs essentially always support P2P. |

---

## Summary: Highest-Impact Knobs

These are the flags and env vars that have the most outsized impact on live serving throughput/latency:

| Knob | Impact | When |
|---|---|---|
| **`--max-num-seqs`** | Controls concurrency | Lower on bandwidth-bound, higher on compute-bound |
| **`--max-num-batched-tokens`** | Controls batch token capacity | Higher for throughput, lower for latency |
| **`--gpu-memory-utilization`** | Controls KV cache size | Higher for more concurrency |
| **`--kv-cache-dtype fp8`** | Halves KV cache memory | Enable on dedicated VRAM, disable on unified memory |
| **`--performance-mode`** | Bias toward throughput or latency | `throughput` for high-load, `interactivity` for chatbots |
| **`--numa-bind`** | NUMA locality | Enable on multi-socket servers (5-15% gain) |
| **`--moe-backend deep_gemm`** | MoE kernel selection | Set for FP8 MoE on Hopper+ |
| **`--enable-flashinfer-autotune`** | Attention kernel tuning | Enable in production (5-15% gain) |
| **`--enable-dbo`** | Prefill/decode overlap | Enable for mixed workloads under load |
| **`--enable-prefix-caching`** | Shared prefix reuse | Keep enabled for chat |
| **`VLLM_FLOAT32_MATMUL_PRECISION=medium`** | BF16 matmul | Set on Hopper+ |
| **`VLLM_USE_FASTOKENS=1`** | Faster tokenization | Set for BPE models (Llama, etc.) |
| **`VLLM_USE_DEEP_GEMM=1`** | DeepGEMM for FP8 MoE | Already default, verify enabled |

---

## Not Covered / Needs Research

These flags exist in the codebase but we lack sufficient empirical data or documented guidance to provide confident rules:

- `--enable-mamba-cache-stochastic-rounding` — Mamba-specific, unclear practical benefit
- `--safetensors-prefetch-num-threads` — tuning depends heavily on storage subsystem
- `--data-parallel-hybrid-lb` / `--data-parallel-external-lb` — complex multi-node DP setups
- `--ubo-batch-size` — undocumented internal parameter
- `--enable-elastic-ep` — new elastic expert parallelism feature
- `--dcp-comm-backend` — DCP communication backend choice (a2a vs ag_rs) depends on model architecture
- `--renderer-num-workers` — impact unclear outside multimodal scenarios
- `VLLM_TRITON_ATTN_USE_TD` — tensor descriptor mode for Intel GPUs
- All ROCm-specific env vars — platform-dependent, rules would need AMD GPU testing
- `VLLM_DBO_COMM_SMS` — number of SMs for DBO communication, tuning unclear
- `VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD` — multi-stream overlap threshold
