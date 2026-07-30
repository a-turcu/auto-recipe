# Unified vLLM Flags & Environment Variables Guide

> **Purpose:** Decision reference for tuning vLLM inference. For each flag and env var, this
> document provides the official vLLM description when available, or marks it as a **GAP**
> (empty or absent in upstream source) so no assumption is made.

**Sources:**
- `vllm-engine-args.md` — Engine CLI arguments (`vllm serve` flags), sourced from vLLM
  source code docstrings. **All descriptions here are official.**
- `vllm-env-vars.md` — Environment variables, sourced from
  `docs.vllm.ai/en/stable/configuration/env_vars/`. **Descriptions present are official.**

**Legend:**
- **Official** — verbatim or faithfully abridged from vLLM docs/source. Use as-is.
- **GAP** — no description found in upstream source. Do not guess.
- **Truncated** — official description exists but was cut off at 2000 chars in our reference.
  Verify against upstream docs if the full text is needed.

---

## Part 1: CLI Engine Arguments (`vllm serve`)

All entries in this section are **Official** (sourced from vLLM codebase docstrings).

### 1.1 ModelConfig

| Flag | Description | Default |
|------|-------------|---------|
| `--tokenizer-mode` | Tokenizer mode: `auto` (Mistral if available, else HF fast), `hf` (fast), `slow`, `mistral`, `deepseek_v32`, `deepseek_v4`, `inkling`, or plugin. `VLLM_USE_FASTOKENS=1` overrides the HF BPE backend. | `auto` |
| `--dtype` | Data type for weights/activations: `auto` (FP16 for FP32/FP16 models, BF16 for BF16), `half`/`float16` (FP16, recommended for AWQ), `bfloat16`, `float`/`float32` (FP32). | `auto` |
| `--max-model-len` | Model context length. Supports k/K/m/M/g/G suffixes. `-1` or `'auto'`: auto-detect max that fits in GPU memory. | auto |
| `--quantization`, `-q` | Weight quantization method. If None, checks model config's `quantization_config`. | None |
| `--quantization-config` | Per-layer-kind quantization config (linear, moe) and ignore patterns. Auto-populated from `--quantization` shorthand. | None |
| `--allow-deprecated-quantization` | Allow deprecated quantization methods. | `False` |
| `--enforce-eager` | Disable CUDA graph; always use eager PyTorch. | `False` |
| `--enable-return-routed-experts` | Return routed experts. | `False` |
| `--max-logprobs` | Max logprobs to return. `-1` = no cap (may OOM). | `20` |
| `--logprobs-mode` | Content in logprobs output: `raw_logprobs`, `processed_logprobs`, `raw_logits`, `processed_logits`. | `raw_logprobs` |
| `--use-fp64-gumbel` | Use FP64 (vs FP32) for Gumbel-max sampling. Preserves lower-tail events at significant throughput cost. | `False` |
| `--disable-sliding-window` | Disable sliding window attention, capping to sliding window size. | `False` |
| `--disable-cascade-attn` | Disable cascade attention (V1). Defaults to True; opt in by setting False. | `True` |
| `--skip-tokenizer-init` | Skip tokenizer/detokenizer init. Expects `prompt_token_ids` input. | `False` |
| `--enable-prompt-embeds` | Allow passing text embeddings via `prompt_embeds`. Warning: may crash on incorrect shape. | `False` |
| `--model-class-overrides` | JSON mapping arch name → `"module:class"` for runtime model class override. Dev/debug only. | `{}` |
| `--pooler-config` | JSON config for output pooling in pooling models. | — |
| `--generation-config` | Path to generation config. `"auto"` loads from model path; `"vllm"` uses vLLM defaults. | `auto` |
| `--override-generation-config` | Merge/override generation config parameters (e.g. `{"temperature": 0.5}`). | `{}` |
| `--enable-sleep-mode` | Enable sleep mode for engine (cuda/hip only). | `False` |
| `--enable-cumem-allocator` | Enable custom cumem allocator (advanced GPU memory allocation, multi-node NVLink). Auto-enabled by sleep mode. | `False` |
| `--model-impl` | Model implementation: `auto` (prefer vLLM, fallback to Transformers), `vllm`, `transformers`, `terratorch`. | `auto` |
| `--override-attention-dtype` | Override dtype for attention. | — |
| `--renderer-num-workers` | Worker threads for async renderer (tokenization, chat template, multimodal). Offline `LLM` entrypoint unaffected. | `1` |
| `--gdn-prefill-backend` | GDN prefill backend: `flashinfer`, `triton`, `cutedsl`. | — |

### 1.2 LoadConfig

| Flag | Description | Default |
|------|-------------|---------|
| `--load-format` | Weight loading format: `auto`, `pt`, `safetensors`, `instanttensor`, `npcache`, `dummy`, `tensorizer`, `runai_streamer`, `sharded_state`, `mistral`, `modelexpress`, etc. | `auto` |
| `--safetensors-load-strategy` | Safetensors loading strategy: `eager` (read all upfront, good for NFS), `lazy` (memory-mapped), `prefetch` (OS page cache), `torchao` (torchao subclasses). | None |
| `--safetensors-prefetch-num-threads` | Threads for safetensors prefetching. | `8` |
| `--safetensors-prefetch-block-size` | Read size (bytes) per prefetch. | `16777216` |
| `--ignore-patterns` | Glob patterns to skip when loading weights. | `['original/**/*']` |
| `--pt-load-map-location` | `map_location` for PyTorch checkpoint loading (e.g. `{"cuda:1": "cuda:0"}`). | `cpu` |

### 1.3 AttentionConfig

| Flag | Description | Default |
|------|-------------|---------|
| `--attention-backend` | Attention backend. `"auto"` or None for automatic selection. | — |
| `--attention-config`, `-ac` | Full JSON attention configuration (backend per kind, flash attn version, MLA prefill backend, sparse MLA, flex attn blocks, etc.). | `AttentionConfig(...)` |

### 1.4 MambaConfig

| Flag | Description | Default |
|------|-------------|---------|
| `--mamba-backend` | Mamba SSU backend. | `MambaBackendEnum.TRITON` |
| `--enable-mamba-cache-stochastic-rounding` | Enable stochastic rounding for SSM state → fp16 cache. Reduces bias for long sequences. | `False` |
| `--mamba-cache-philox-rounds` | Philox PRNG rounds for stochastic rounding. 0 = Triton default. | `0` |

### 1.5 StructuredOutputsConfig

| Flag | Description | Default |
|------|-------------|---------|
| `--reasoning-parser` | Reasoning parser for models that output reasoning content (OpenAI API format). | `""` |

### 1.6 ParallelConfig (Distributed & Parallelism)

| Flag | Description | Default |
|------|-------------|---------|
| `--distributed-executor-backend` | Backend for distributed workers: `ray`, `mp` (multiprocessing), `external_launcher`, `uni`. | auto-detected |
| `--pipeline-parallel-size`, `-pp` | Number of pipeline parallel groups. | `1` |
| `--numa-bind` | Enable NUMA binding for GPU workers (pinned to GPU's NUMA-local CPUs/memory; PCT auto-bind on Xeons). | `False` |
| `--numa-bind-nodes` | Explicit NUMA nodes per GPU (e.g. `[0, 0, 1, 1]`). Auto-detected if unset. | auto |
| `--numa-bind-cpus` | Explicit CPU lists per GPU worker (e.g. `["0-3", "4-7"]`). Uses `--physcpubind` instead of `--cpunodebind`. | — |
| `--device-ids` | Comma-separated physical GPU IDs/UUIDs to use. Preserves full GPU topology visibility. | — |
| `--tensor-parallel-size`, `-tp` | Number of tensor parallel groups. | `1` |
| `--decode-context-parallel-size`, `-dcp` | Ranks sharding decode KV cache. Reuses TP ranks without PCP; spans PCP axis with PCP. | `1` |
| `--dcp-comm-backend` | DCP communication backend: `ag_rs` (AllGather+ReduceScatter) or `a2a` (All-to-All, reduces NCCL calls from 3→2 for MLA). | `ag_rs` |
| `--cp-kv-cache-interleave-size` | Interleave size for KV cache storage in DCP. | `1` |
| `--prefill-context-parallel-size`, `-pcp` | Ranks splitting prefill sequence computation. Expands world size, not KV shard count. | `1` |
| `--data-parallel-size`, `-dp` | Data parallel groups. MoE layers sharded by TP × PCP × DP. | `1` |
| `--data-parallel-backend`, `-dpb` | DP backend: `mp` or `ray`. | `mp` |
| `--data-parallel-hybrid-lb` | Hybrid DP LB mode (online serving, per-node AsyncLLM + external LB). Requires `data-parallel-start-rank`. | `False` |
| `--data-parallel-external-lb` | External DP LB mode (one-pod-per-rank wide-EP in K8s). MoE only. | `False` |
| `--data-parallel-multi-port-external-lb` | Node-local supervisor for external-LB API servers per DP rank. | `False` |
| `--enable-expert-parallel`, `-ep` | Use expert parallelism instead of TP for MoE layers. | `False` |
| `--enable-ep-weight-filter` | Skip non-local expert weights during loading (EP only). Reduces I/O for DeepSeek, Mixtral, Kimi-K2.5. | `False` |
| `--all2all-backend` | MoE expert-parallel communication backend: `allgather_reducescatter`, `deepep_high_throughput`, `deepep_low_latency`, `deepep_v2`, `flashinfer_nvlink_*`, `mori_*`, `nixl_ep`, `naive`, `pplx`. | `allgather_reducescatter` |
| `--enable-dbo` | Enable dual batch overlap for model executor. | `False` |
| `--ubatch-size` | Micro-batch size for DBO. | `0` |
| `--enable-elastic-ep` | Elastic expert parallelism with stateless NCCL groups for DP/EP. | `False` |
| `--dbo-decode-token-threshold` | DBO decode batch threshold. Tokens > threshold trigger microbatching. | `32` |
| `--dbo-prefill-token-threshold` | DBO prefill batch threshold. Tokens > threshold trigger microbatching. | `512` |
| `--disable-nccl-for-dp-synchronization` | Force Gloo (vs NCCL) for DP all-reduce. Defaults True with async scheduling. | True when async |
| `--enable-eplb` | Enable expert parallelism load balancing for MoE. | `False` |
| `--eplb-config` | JSON EPLB config (window, step interval, redundant experts, policy). | `EPLBConfig(...)` |
| `--expert-placement-strategy` | MoE expert placement: `linear` (contiguous) or `round_robin` (interleaved). | `linear` |
| `--max-parallel-loading-workers` | Max parallel loading workers (avoids RAM OOM with TP + large models). | — |
| `--disable-custom-all-reduce` | Disable custom all-reduce kernel; fall back to NCCL. | `False` |
| `--worker-cls` | Full class name for worker. `"auto"` = platform-detected. | `auto` |

### 1.7 CacheConfig (KV Cache)

| Flag | Description | Default |
|------|-------------|---------|
| `--block-size` | Cache block size in tokens. | auto |
| `--gpu-memory-utilization` | Fraction of GPU memory for model executor (0 to 1). Per-instance limit. | `0.92` |
| `--kv-cache-memory-bytes` | KV cache size per GPU in bytes. Overrides `gpu-memory-utilization` when set. | None |
| `--kv-cache-dtype` | KV cache data type: `auto`, `bfloat16`, `float16`, `fp8`/`fp8_e4m3`, `fp8_e5m2`, `fp8_inc`, `nvfp4`, int4/int8 per-token-head, turboquant variants. | `auto` |
| `--num-gpu-blocks-override` | Override profiled num_gpu_blocks. For testing preemption. | None |
| `--enable-prefix-caching` | Enable prefix caching. | — |
| `--prefix-caching-hash-algo` | Prefix cache hash: `sha256`, `sha256_cbor`, `xxhash`, `xxhash_cbor`. xxhash is faster but not cryptographically secure. | `sha256` |
| `--calculate-kv-scales` | **Deprecated.** Dynamic k_scale/v_scale for fp8 KV cache. | `False` |
| `--kv-cache-dtype-skip-layers` | Layer indices or attention type names to skip KV cache quantization. | `[]` |
| `--kv-sharing-fast-prefill` | Enable attention metadata override for KV-sharing models (YOCO, Gemma3n). V2 model runner not supported. | `False` |
| `--mamba-cache-dtype` | Mamba cache dtype (conv + SSM state). `auto` = from model config. | `auto` |
| `--mamba-ssm-cache-dtype` | Mamba cache dtype (SSM state only). `auto` = from mamba_cache_dtype. | `auto` |
| `--mamba-block-size` | Mamba cache block size in tokens. Must be multiple of 8. Prefix caching must be enabled. | — |
| `--prefix-match-unit` | Finest token boundary for prefix-cache hits. Can be finer than physical block size. | — |
| `--mamba-cache-mode` | Mamba cache strategy: `none`, `all` (every i × block_size), `align` (scheduler step boundaries). | `none` |
| `--kv-offloading-size` | KV cache offload buffer size in GiB. Enables CPU offloading when set. Summed across TP ranks. | None |
| `--kv-offloading-backend` | KV offload backend: `native` (vLLM CPU offload), `lmcache`. | `native` |

### 1.8 OffloadConfig (Weight Offloading)

| Flag | Description | Default |
|------|-------------|---------|
| `--offload-backend` | Weight offloading backend: `auto` (selects based on sub-config), `prefetch`, `uva`. | `auto` |
| `--cpu-offload-gb` | CPU offload space in GiB per GPU (virtual GPU memory expansion). Requires fast CPU-GPU interconnect. | `0` |
| `--cpu-offload-params` | Parameter name segments to target for UVA offloading. Empty = offload until cpu_offload_gb is reached. | `set()` |
| `--offload-group-size` | Group N layers; offload last `offload_num_in_group` layers per group. Uses async prefetch. | `0` |
| `--offload-num-in-group` | Layers to offload per group. Must be ≤ offload_group_size. | `1` |
| `--offload-prefetch-step` | Layers to prefetch ahead (higher = more latency hide, more GPU mem). | `1` |
| `--offload-params` | Parameter name segments to target for prefetch offloading. Empty = all params offloaded. | `set()` |

### 1.9 MultiModalConfig

| Flag | Description | Default |
|------|-------------|---------|
| `--language-model-only` | Disable all multimodal inputs (set all modality limits to 0). | `False` |
| `--limit-mm-per-prompt` | Max input items/options per modality per prompt. Supports legacy (count) and configurable (count + options) formats. | `{}` (999 each) |
| `--enable-mm-embeds` | Allow passing precomputed multimodal embeddings. Warning: may crash on incorrect shape. | `False` |
| `--media-io-kwargs` | Additional args for media processing, keyed by modality (e.g. video num_frames). | `{}` |
| `--mm-processor-kwargs` | Overrides for multimodal processor (e.g. `{"num_crops": 4}`). | — |
| `--mm-processor-cache-gb` | Multimodal processor cache size in GiB. Duplicated per API process and engine core. | `4` |
| `--mm-processor-cache-type` | Cache type: `lru` (mirrored LRU) or `shm` (shared memory FIFO). | `lru` |
| `--mm-shm-cache-max-object-size-mb` | Max object size (MiB) in shared memory cache. Only for `shm` type. | `128` |
| `--mm-encoder-only` | Skip language component (disaggregated encoder process). | `False` |
| `--mm-encoder-tp-mode` | MM encoder TP mode: `weights` (split weights across TP ranks) or `data` (split batch data). | `weights` |
| `--mm-encoder-attn-backend` | Override for MM encoder attention backend (e.g. `FLASH_ATTN`). | — |
| `--mm-encoder-attn-dtype` | ViT encoder attention dtype override. `"fp8"` enables FP8 via FlashInfer cuDNN. | None |
| `--mm-encoder-fp8-scale-path` | Path to FP8 Q/K/V scale JSON for ViT encoder. Static scaling when set. | — |
| `--mm-encoder-fp8-scale-save-path` | Save FP8 scale file after calibration. | — |
| `--mm-encoder-fp8-scale-save-margin` | Safety margin for auto-saved FP8 scales (>1 leaves headroom). | `1.5` |
| `--interleave-mm-strings` | Fully interleaved multimodal prompts with `--chat-template-content-format=string`. | `False` |
| `--skip-mm-profiling` | Skip multimodal memory profiling (faster startup, user must estimate peak memory). | `False` |
| `--video-pruning-rate` | Fraction of video tokens to prune via Efficient Video Sampling. Range [0,1). | — |
| `--mm-tensor-ipc` | IPC method for multimodal tensors: `direct_rpc` (msgspec serialization) or `torch_shm` (zero-copy). | `direct_rpc` |
| `--mm-ipc-gpu-memory-gb` | GPU memory (GiB) for frontend GPU multimodal work (decoding, etc.). Carved from KV cache. 0 = disabled. | `0` |

### 1.10 LoRAConfig

| Flag | Description | Default |
|------|-------------|---------|
| `--enable-lora` | Enable LoRA adapter handling. | — |
| `--max-loras` | Max LoRAs in a single batch. | `1` |
| `--max-lora-rank` | Max LoRA rank (1–512). | `16` |
| `--lora-dtype` | LoRA data type. `auto` = base model dtype. | `auto` |
| `--enable-tower-connector-lora` | LoRA for vision encoder/connector of multimodal models (experimental, Qwen VL). | `False` |
| `--max-cpu-loras` | Max LoRAs in CPU memory. Must be ≥ max_loras. | — |
| `--fully-sharded-loras` | Fully shard LoRA computation with TP (faster at high seq length/rank/TP). | `False` |
| `--lora-target-modules` | Restrict LoRA to specific module suffixes (e.g. `["o_proj", "qkv_proj"]`). | None |
| `--default-mm-loras` | Dict mapping modalities → LoRA model paths for multimodal models. | — |
| `--specialize-active-lora` | Separate CUDA graphs for active LoRA counts (powers of 2 up to max_loras). Increases startup time/memory. | `False` |
| `--enable-mixed-moe-lora-format` | Force 2D MoE LoRA wrapper for mixed 2D/3D MoE adapters in same deployment. | `False` |
| `--enable-moe-shared-loras` | Load MoE expert adapters in shared-outer layout (gate/up Lora_A and down Lora_B shared across experts). | `False` |

### 1.11 SchedulerConfig

| Flag | Description | Default |
|------|-------------|---------|
| `--max-num-batched-tokens` | Max tokens processed in a single iteration. | auto |
| `--max-num-scheduled-tokens` | Max tokens scheduler may issue per iteration. Usually = max_num_batched_tokens. | max_num_batched_tokens |
| `--max-num-seqs` | Max sequences in a single iteration. | auto |
| `--max-num-partial-prefills` | Max sequences that can be partially prefilled concurrently (chunked prefill). | `1` |
| `--max-long-partial-prefills` | Max long prompts (> long_prefill_token_threshold) prefilled concurrently. | `1` |
| `--long-prefill-token-threshold` | Prompt length threshold for "long" in chunked prefill. 0 = no cap. | `0` |
| `--scheduling-policy` | Scheduling policy: `fcfs` (first come first served) or `priority`. | `fcfs` |
| `--enable-chunked-prefill` | Allow chunking prefill requests based on remaining `max_num_batched_tokens`. | auto |
| `--disable-chunked-mm-input` | Don't partially schedule multimodal items (V1). Ensures multimodal tokens are scheduled atomically. | `False` |
| `--scheduler-reserve-full-isl` | Check full input sequence length fits in KV cache before admitting request. Prevents thrashing. | `True` |
| `--watermark` | Fraction of KV cache blocks kept free (0.0–1.0). Headroom to avoid eviction/preemption. | `0.0` |
| `--prefill-schedule-interval` | DP: admit new prefill requests every N engine steps (balanced forward-pass times). | `1` |
| `--disable-hybrid-kv-cache-manager` | Allocate same KV cache size for all attention layers (even if types differ). | None |
| `--async-scheduling` | If False, disable async scheduling (avoids gaps in GPU utilization). | — |
| `--stream-interval` | Token interval for streaming. 1 = smoother, larger = more throughput. | `1` |

### 1.12 CompilationConfig

| Flag | Description | Default |
|------|-------------|---------|
| `--cudagraph-capture-sizes` | Specific CUDA graph capture sizes. None = inferred from config. | None |
| `--max-cudagraph-capture-size` | Max CUDA graph capture size. Auto-generated pattern: `[1,2,4,8,16,…, max]`. | `min(max_num_seqs*2, 512)` |
| `--compilation-config`, `-cc` | Full JSON `torch.compile` + CUDA graph capture configuration. Supports shorthand via `-cc.mode=3`. | see full default |
| `--optimization-level` | Optimization level (0–3): -O0 best startup, -O3 best performance. Tradeoff. | `2` |
| `--performance-mode` | Runtime performance mode: `balanced`, `interactivity` (low latency, fine-grained), `throughput` (high concurrency, aggressive). | `balanced` |

### 1.13 KernelConfig

| Flag | Description | Default |
|------|-------------|---------|
| `--ir-op-priority` | vLLM IR op priority for dispatch/lowering. | `IrOpPriorityConfig(...)` |
| `--enable-flashinfer-autotune` | Run FlashInfer autotuning during kernel warmup. | None |
| `--moe-backend` | MoE expert computation backend: `auto`, `triton`, `deep_gemm`, `cutlass`, `flashinfer_*`, `marlin`, `humming`, `aiter`, `flydsl`, `hpc`, `emulation`. | `auto` |
| `--linear-backend` | Quantized linear layer GEMM backend: `auto`, `cutlass`, `flashinfer_*`, `marlin`, `triton`, `deep_gemm`, `torch`, `aiter`, `machete`, `fbgemm`, `conch`, `exllama`, `xpu`, `emulation`. | `auto` |
| `--kernel-config` | Full JSON kernel configuration. | `KernelConfig(...)` |
| `--enable-bf16x3-router-gemm` | Use experimental SM100 BF16x3 CuteDSL router GEMM. | `False` |

### 1.14 VllmConfig (Composite)

| Flag | Description | Default |
|------|-------------|---------|
| `--speculative-config`, `-sc` | Speculative decoding JSON configuration. | — |
| `--spec-method` | Speculative method name (auto-detected from model if possible). Supports `ngram`, `eagle`, `medusa`, `mtp`, `draft_model`, etc. | None |
| `--spec-model` | Draft model, eagle head, or additional weights. | — |
| `--spec-tokens` | Number of speculative tokens. Defaults to draft model config if present. | — |
| `--kv-transfer-config` | Distributed KV cache transfer config. | — |
| `--ec-transfer-config` | Distributed EC cache transfer config. | — |
| `--reasoning-config` | Reasoning model configuration. | — |
| `--additional-config` | Platform-specific additional config (must be hashable). | `{}` |
| `--structured-outputs-config` | Structured outputs configuration (backend, parser, etc.). | `StructuredOutputsConfig(...)` |

---

## Part 2: Environment Variables

### 2.1 KV Cache & Quantization

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `K_SCALE_CONSTANT` | Divisor for dynamic key scale factor calculation for FP8 KV Cache. | `200` | Official |
| `Q_SCALE_CONSTANT` | Divisor for dynamic query scale factor calculation for FP8 KV Cache. | `200` | Official |
| `V_SCALE_CONSTANT` | Divisor for dynamic value scale factor calculation for FP8 KV Cache. | `100` | Official |
| `VLLM_KV_CACHE_LAYOUT` | KV Cache layout throughout vLLM. Common: `NHD` (num_blocks, heads, head_size), `HND`. Default leaves choice to backend. | auto | Official |
| `VLLM_MLA_DISABLE` | If set, disable MLA attention optimizations. | `0` | Official |
| `VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER` | Allow FlashInfer FP8 block-scale GEMM for linear layers (SM90+/Hopper). | — | Official |
| `VLLM_TEST_FORCE_FP8_MARLIN` | Force FP8 Marlin regardless of hardware FP8 compute support. | — | Official |
| `VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD` | MXFP8 emulation: dequantizes weights MXFP8→BF16 once at load time (ROCm MI300). | — | Official (Truncated) |
| `VLLM_DEEP_GEMM_E8M0` | Use E8M0 scaling with DeepGEMM on Blackwell GPUs. | — | Official |
| `VLLM_DEEP_GEMM_TMA_ALIGNED_SCALES` | Create TMA-aligned scale tensors with DeepGEMM. | — | Official |
| `VLLM_HUMMING_INPUT_QUANT_CONFIG` | Activation dtype config for Humming kernel. | — | Official |
| `VLLM_HUMMING_ONLINE_QUANT_CONFIG` | Online quantization dtype for Humming kernel. | — | Official |
| `VLLM_HUMMING_USE_F16_ACCUM` | Use fp16 accumulator MMA in Humming kernel. | — | Official |
| `VLLM_HUMMING_MOE_GEMM_TYPE` | MoE GEMM type for Humming: 1=indexed, 0=grouped, None=auto. | None | Official |
| `VLLM_MARLIN_INPUT_DTYPE` | Activation dtype for Marlin kernel. | — | Official |
| `VLLM_MARLIN_USE_ATOMIC_ADD` | Use atomicAdd reduce in GPTQ/AWQ Marlin kernel. | — | Official |
| `VLLM_SSM_CONV_STATE_LAYOUT` | SSM conv state layout for Mamba: `SD` (dim contiguous, default) or `DS` (TP-sharded). | `SD` | Official |
| `VLLM_USE_FLASHINFER_MOE_INT4` | Allow FlashInfer MxInt4 MoE kernels for fused MoE ops. | — | Official |
| `VLLM_USE_TRITON_AWQ` | Use Triton implementations of AWQ. | `0` | Official |
| `VLLM_USE_DEEP_GEMM` | Allow DeepGemm kernels for fused MoE ops. | `1` | Official (Truncated) |
| `VLLM_MOE_USE_DEEP_GEMM` | Allow DeepGemm specifically for MoE fused ops (overrides only MoE). | — | Official |
| `VLLM_MOE_SKIP_PADDING` | Skip cudagraph/DP padding tokens in MoE path. Off by default (not all kernels support sentinel). | `0` | Official |
| `VLLM_MOE_ROUTING_SIMULATION_STRATEGY` | MoE routing strategy selector. Custom strategies can be registered. | — | Official |
| `VLLM_USE_FUSED_MOE_GROUPED_TOPK` | Use fused grouped_topk for MoE expert selection. | — | Official (Truncated) |
| `VLLM_DISABLED_KERNELS` | Comma-separated quantization kernels to disable (testing/performance comparisons). | — | Official |
| `VLLM_USE_FLASHINFER_SAMPLER` | Use FlashInfer top-k/top-p sampler on CUDA. Set 0 to force PyTorch-native path. | auto | Official |
| `VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE` | Max tokens per expert for NVFP4 MoE CUTLASS kernel buffer preallocation. | — | Official (Truncated) |

### 2.2 Memory & Startup

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` | Enable CUDA graph memory estimation during profiling (enabled by default since v0.21.0). | — | Official (Truncated) |
| `VLLM_ENABLE_STARTUP_PLAN` | Persist memory-profiling result under `VLLM_CACHE_ROOT/startup_plan/` keyed by hardware+config fingerprint. Skips profiling on subsequent runs. | — | Official (Truncated) |
| `VLLM_FASTSAFETENSORS_QUEUE_SIZE` | Queue size for fastsafetensors ParallelLoader pipelined weight loading. Peak VRAM ≈ model_weights + (1 + queue_size) × shard_size. | `0` | Official (Truncated) |
| `VLLM_FORCE_AOT_LOAD` | Always load AOT compiled models from disk. Hard error on failure. | `0` | Official |
| `VLLM_USE_AOT_COMPILE` | Enable AOT compilation (done in warmup, reused in subsequent calls). | — | Official |
| `VLLM_USE_MEGA_AOT_ARTIFACT` | Load compiled models from cached standalone compile artifacts without re-splitting graph modules. | — | Official |
| `VLLM_USE_STANDALONE_COMPILE` | Enable Inductor standalone compile. Torch ≤2.7: ignored; Torch ≥2.9: enabled by default. | — | Official |
| `VLLM_ENABLE_CUDAGRAPH_GC` | GC control during CUDA graph capture. 0 = freeze GC (faster capture). 1 = allow GC during capture. | `0` | Official |
| `VLLM_USE_BREAKABLE_CUDAGRAPH` | Experimental: breakable cudagraph (does not rely on torch.compile). | — | Official |
| `VLLM_CACHE_ROOT` | — | — | **GAP** |
| `VLLM_DISABLE_COMPILE_CACHE` | — | — | **GAP** |
| `VLLM_COMPILE_CACHE_SAVE_FORMAT` | Format for compile cache: `binary` (safe for multiprocess) or `unpacked` (directory, for inspection). | — | Official (Truncated) |

### 2.3 Compilation & Torch Inductor

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING` | Enable coordinate_descent_tuning in inductor_config. Enabled by default (1). | `1` | Official |
| `VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE` | Enable max_autotune + coordinate_descent_tuning for static shapes from compilation_config. | `1` | Official |
| `VLLM_ENABLE_PREGRAD_PASSES` | Inductor pre-grad passes (no-op for vLLM, negatively impact cold compile by O(1s)). Remove after upstream fix. | — | Official (Truncated) |
| `VLLM_USE_BYTECODE_HOOK` | Enable/disable bytecode in TorchCompileWithNoGuardsWrapper. | — | Official |
| `VLLM_TRITON_FORCE_FIRST_CONFIG` | Monkey-patch Triton autotuner to skip benchmarking; select first valid config. For kernel perf measurement. | — | Official (Truncated) |
| `VLLM_TRITON_USE_TD` | Use tensor descriptors for Q/K/V loads in Triton unified-attention kernel. Tri-state: None=platform-detected. | — | Official |
| `VLLM_TUNED_CONFIG_FOLDER` | Override folder for tuned Triton-kernel configs (MoE, Mamba SSU, LoRA). | None | Official |
| `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` | — | — | **GAP** |

### 2.4 CUDA Graphs & Scheduling

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_BATCH_INVARIANT` | Deterministic results regardless of batch composition. Requires NVIDIA compute ≥ 9.0. | `0` | Official |
| `VLLM_PREFIX_CACHE_RETENTION_INTERVAL` | Retain local sliding-window KV checkpoints for prefix caching. Unset = dense checkpointing. 0 = latest only. Positive = interval-based. | — | Official (Truncated) |
| `VLLM_USE_V2_MODEL_RUNNER` | Flag to control v2 model runner. Unset = use config defaults. | — | Official |

### 2.5 Allreduce & Communication

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_ALLREDUCE_USE_FLASHINFER` | Use FlashInfer allreduce. | — | Official |
| `VLLM_ALLREDUCE_USE_SYMM_MEM` | Use PyTorch symmetric memory for allreduce. | — | Official |
| `VLLM_DISABLE_PYNCCL` | Disable pynccl (use torch.distributed instead). | — | Official |
| `VLLM_USE_NCCL_SYMM_MEM` | Enable NCCL symmetric memory allocation and registration. | — | Official |
| `VLLM_SKIP_P2P_CHECK` | Skip P2P check (assume driver reports correctly). Set 0 if hanging with custom allreduce (535-series bug). | `1` | Official (Truncated) |
| `VLLM_FLASHINFER_ALLREDUCE_BACKEND` | FlashInfer fused allreduce backend. | — | Official |
| `VLLM_DISTRIBUTED_USE_SPLIT_GROUP` | Construct CPU/device subgroups via `torch.distributed.split_group`. Mixed `cpu:gloo,cuda:nccl` backend + eager device_id bind. | — | Official |
| `VLLM_DISABLE_SHARED_EXPERTS_STREAM` | Disable parallel execution of shared_experts via separate CUDA stream. | — | Official |
| `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD` | Limits when shared_experts run in separate stream. Large batch sizes benefit less (input clone overhead). | — | Official (Truncated) |
| `VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD` | Token cutoff for multi-stream overlap of attention input GEMM with auxiliary GEMMs. | — | Official (Truncated) |
| `VLLM_DBO_COMM_SMS` | SMs/CUs for DBO communication kernels (rest → compute). CUDA: 20, ROCm: 64. | 20/64 | Official |
| `VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE` | Control workspace buffer size for FlashInfer backend. | — | Official |
| `VLLM_HAS_FLASHINFER_CUBIN` | Pre-downloaded cubin files; FlashInfer reads cubin directly. | — | Official |
| `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` | Override FlashInfer autotune config cache directory. | — | Official |
| `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS` | Comma-separated FlashInfer ops to skip autotuning (heuristic fallback). Unset: skip "fp4_gemm" when CuTe-DSL selected. | — | Official (Truncated) |

### 2.6 LoRA

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_LORA_DISABLE_PDL` | Disable PDL for LoRA (SM100 Triton compilation fails with PDL). | `0` | Official |
| `VLLM_LORA_ENABLE_DUAL_STREAM` | Enable dual CUDA streams for LoRA (overlap base layer compute with LoRA fast path). | — | Official |

### 2.7 DeepGEMM & DeepEP (MoE Communication)

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_DEEP_GEMM_WARMUP` | JIT DeepGemm kernels before model execution (avoids JIT in hot path). Adds ~minutes to startup. | — | Official (Truncated) |
| `VLLM_DEEPEP_BUFFER_SIZE_MB` | Buffer size (MB) for DeepEP NVL and RDMA buffers. | — | Official |
| `VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE` | Force intranode kernel for inter-node communication in high-throughput mode (multi-node NVLink, e.g. GB200). | — | Official |
| `VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL` | Use MNNVL for internode_ll kernel (better latency on GB200). | — | Official |
| `VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE` | Enable two-tier NVLink+RDMA hybrid mode in DeepEP v2. | — | Official |
| `VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION` | Trade precision for transfer size in DeepEP v2 combine. | — | Official |
| `VLLM_DEEPEP_V2_PREFER_OVERLAP` | Use fewer SMs at slight throughput cost in DeepEP v2. | — | Official |
| `VLLM_DEEPEPLL_NVFP4_DISPATCH` | Use DeepEPLL kernels for NVFP4 quantization dispatch (Blackwell only, requires DeepEP PR#341). | — | Official |

### 2.8 Ray Distributed

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE` | Channel type for Ray Compiled Graph PP communication: `auto`, `nccl`. | — | Official |
| `VLLM_USE_RAY_COMPILED_DAG_OVERLAP_COMM` | Enable experimental GPU communication overlap in Ray Compiled Graph. | — | Official |
| `VLLM_USE_RAY_V2_EXECUTOR_BACKEND` | Use RayExecutorV2 (MQ-based) instead of RayDistributedExecutor (compiled-graph). Requires `distributed_executor_backend="ray"`. | — | Official |
| `VLLM_USE_RAY_WRAPPED_PP_COMM` | Use Ray Communicator wrapping vLLM's PP communicator for Ray Compiled Graph. | — | Official |

### 2.9 Workers & Multiprocessing

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_WORKER_MULTIPROC_METHOD` | Multiprocess context for workers. Both `spawn` and `fork` work. | — | Official (Truncated) |
| `VLLM_ENABLE_V1_MULTIPROCESSING` | Enable multiprocessing in LLM for V1 code path. | — | Official |
| `VLLM_MQ_MAX_CHUNK_BYTES_MB` | Max chunk bytes (MB) for RPC message queue. Larger objects broadcast via zmq. | — | Official (Truncated) |
| `VLLM_MSGPACK_ZERO_COPY_THRESHOLD` | Threshold for msgspec zero-copy serialization. Tensors below: encoded into msgpack buffer. Above: separate message. | — | Official (Truncated) |
| `VLLM_USE_SPINLOOP_EXT` | Use Python spinloop extension for efficient polling with mp backend. | `0` | Official |
| `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` | Max requests per asyncio task for V1 per-token output processing (high-concurrency streaming). | — | Official (Truncated) |

### 2.10 ROCm / AMD

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_ROCM_AITER_MOE_DISPATCH_POLICY` | MoE sorting dispatch policy for AITER fused MoE kernels. 0=auto, 1=single-pass, 2=adaptive. | — | Official (Truncated) |
| `VLLM_ROCM_FP8_MFMA_PAGE_ATTN` | Use fp8 mfma in ROCm paged attention. | — | Official |
| `VLLM_ROCM_FP8_PADDING` | Pad fp8 weights to 256 bytes for ROCm. | `1` | Official |
| `VLLM_ROCM_MOE_PADDING` | Pad weights for MoE kernel on ROCm. | `1` | Official |
| `VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16` | Convert BF16→FP16 for custom allreduce on MI3* (BF16 asm unavailable). | — | Official (Truncated) |
| `VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB` | Max data (MB) for custom allreduce on MI3*. Excess uses RCCL. | `2048` | Official (Truncated) |
| `VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB` | Min data (MB) to use custom allreduce on MI3*. Unset = built-in threshold table. | — | Official (Truncated) |
| `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION` | Quantization level for quick allreduce on MI3*. Options: FP, INT8, INT6, INT4, INT3, NONE. | — | Official (Truncated) |
| `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB` | Min tensor size (KB) for configured QuickReduce codec. Smaller tensors use FP. | — | Official (Truncated) |
| `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT` | Use shuffled KV cache layout on ROCm. | — | Official |
| `VLLM_ROCM_USE_AITER` | — | — | **GAP** |
| `VLLM_ROCM_USE_AITER_CUSTOM_AR` | Use AITER's CustomAllreduce as custom-allreduce backend in CudaCommunicator on ROCm. | — | Official |
| `VLLM_ROCM_USE_AITER_FP4BMM` | Use AITER Triton fp4 bmm kernel on ROCm. | 1 | Official |
| `VLLM_ROCM_USE_AITER_FP4_ASM_GEMM` | Use AITER fp4 gemm asm on ROCm. | 0 | Official |
| `VLLM_ROCM_USE_AITER_FP8BMM` | Use AITER Triton fp8 bmm kernel on ROCm. | 1 | Official |
| `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS` | Use AITER fusion shared experts ops on ROCm. | 0 | Official |
| `VLLM_ROCM_USE_AITER_LINEAR` | Use AITER linear op (scaled_mm per-tensor/rowwise, tuned gemms for unquantized). | — | Official |
| `VLLM_ROCM_USE_AITER_LINEAR_HIPBMM` | — | — | **GAP** |
| `VLLM_ROCM_USE_AITER_MHA` | Use AITER MHA ops on ROCm. | 1 | Official |
| `VLLM_ROCM_USE_AITER_MLA` | Use AITER MLA ops on ROCm. | 1 | Official |
| `VLLM_ROCM_USE_AITER_MOE` | Use AITER MoE ops on ROCm. | 1 | Official |
| `VLLM_ROCM_USE_AITER_RMSNORM` | Use AITER rms norm op on ROCm. | — | Official |
| `VLLM_ROCM_USE_AITER_TRITON_GEMM` | Use AITER Triton kernels for GEMM ops on ROCm. | 1 | Official |
| `VLLM_ROCM_USE_AITER_TRITON_ROPE` | Use AITER rope on ROCm. | 0 | Official |
| `VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION` | Use AITER Triton unified attention for V1 on ROCm. | — | Official |
| `VLLM_ROCM_USE_SKINNY_GEMM` | Use ROCm skinny gemms. | — | Official |
| `VLLM_FLOAT32_MATMUL_PRECISION` | Controls `torch.set_float32_matmul_precision` within vLLM workers. | — | Official |

### 2.11 CPU Backend

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_CPU_ATTN_SPLIT_KV` | CPU: enable attention split KV. | — | Official |
| `VLLM_CPU_INT4_W4A8` | CPU: use SGLang INT4 W4A8 kernels for AWQ. | `1` | Official |
| `VLLM_CPU_KVCACHE_SPACE` | CPU KV cache space (default ~4 GB). | None | Official |
| `VLLM_CPU_NUM_OF_RESERVED_CPU` | CPU cores not used by OMP threads. | — | Official |
| `VLLM_CPU_OMP_THREADS_BIND` | CPU core IDs bound by OMP threads (e.g. `"0-31"`). Ranks separated by `\|`. | `auto` | Official |
| `VLLM_CPU_SGL_KERNEL` | CPU: use SGL kernels (optimized for small batch). | `0` | Official |
| `VLLM_ZENTORCH_WEIGHT_PREPACK` | CPU Zen: eagerly prepack weights into ZenDNN blocked layout at load time. | — | Official |

### 2.12 XPU / Intel

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_XPU_ENABLE_XPU_GRAPH` | Enable XPU graph on Intel GPU. | — | Official |
| `VLLM_XPU_USE_SAMPLER_KERNEL` | Use XPU-specific sampler kernel. | — | Official |

### 2.13 TPU / XLA

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_XLA_CACHE_PATH` | Path to XLA persistent cache directory (TPU only). | — | Official |
| `VLLM_XLA_CHECK_RECOMPILATION` | Assert on XLA recompilation after each execution step. | — | Official |
| `VLLM_XLA_USE_SPMD` | Enable SPMD mode for TPU backend. | `0` | Official |

### 2.14 Prefix Caching

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_ALLOW_LONG_MAX_MODEL_LEN` | Allow specifying `max_model_len` greater than model's config.json max length. | — | Official |
| `VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE` | Allow chunked local attention with hybrid KV cache. Llama4 + hybrid KV = latency regression (disable for now). | — | Official (Truncated) |

### 2.15 Tokenizer

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_USE_FASTOKENS` | Replace Rust BPE backend with fastokens shim. Applies to HF fast tokenizer modes. | `0` | Official (Truncated) |

### 2.16 KV Offloading & Cache

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_USE_SIMPLE_KV_OFFLOAD` | Enable simple KV offload. | — | Official |

### 2.17 Other / AMD GPU

| Env Var | Description | Default | Status |
|---------|-------------|---------|--------|
| `VLLM_OINK_OPS` | — | — | **GAP** |
| `VLLM_USE_OINK_OPS` | Enable external Oink custom ops (e.g. Blackwell RMSNorm). Disabled by default. | — | Official |
| `VLLM_PP_LAYER_PARTITION` | Pipeline stage partition strategy. | None | Official |
| `VLLM_TEST_FORCE_LOAD_FORMAT` | — | — | **GAP** |

---

## Gap Summary

The following entries have **no official description** in the upstream vLLM source.
Do not make assumptions about their purpose or behavior.

| Env Var | Section |
|---------|---------|
| `VLLM_CACHE_ROOT` | 2.2 Memory & Startup |
| `VLLM_DISABLE_COMPILE_CACHE` | 2.2 Memory & Startup |
| `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` | 2.3 Compilation & Torch Inductor |
| `VLLM_ROCM_USE_AITER` | 2.10 ROCm / AMD |
| `VLLM_ROCM_USE_AITER_LINEAR_HIPBMM` | 2.10 ROCm / AMD |
| `VLLM_TEST_FORCE_LOAD_FORMAT` | 2.17 Other |
| `VLLM_OINK_OPS` | 2.17 Other |

All engine CLI arguments in Part 1 have **Official** descriptions from the vLLM codebase.

---

*Generated from `vllm-env-vars.md` (sourced from docs.vllm.ai) and `vllm-engine-args.md`
(sourced from vLLM source code). Gaps identified by empty description fields in upstream.*
