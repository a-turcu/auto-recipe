# vLLM Environment Variables — Performance/Memory/Quality

Source: https://docs.vllm.ai/en/stable/configuration/env_vars/
Date fetched: 2026-07-28

---

Filtered from 281 total env vars down to 130 relevant to performance, memory, or output quality.

#### `K_SCALE_CONSTANT`
- **Default:** `200`
- Divisor for dynamic key scale factor calculation for FP8 KV Cache

#### `Q_SCALE_CONSTANT`
- **Default:** `200`
- Divisor for dynamic query scale factor calculation for FP8 KV Cache

#### `VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE`
- Allow chunked local attention with hybrid kv cache manager. Currently using the Hybrid KV cache manager with chunked local attention in the Llama4 models (the only models currently using chunked local attn) causes a latency regression. For this re...

#### `VLLM_ALLOW_LONG_MAX_MODEL_LEN`
- If the env var VLLM_ALLOW_LONG_MAX_MODEL_LEN is set, it allows the user to specify a max sequence length greater than the max length derived from the model's config.json. To enable this, set VLLM_ALLOW_LONG_MAX_MODEL_LEN=1.

#### `VLLM_ALLREDUCE_USE_FLASHINFER`
- Whether to use FlashInfer allreduce

#### `VLLM_ALLREDUCE_USE_SYMM_MEM`
- Whether to use pytorch symmetric memory for allreduce

#### `VLLM_BATCH_INVARIANT`
- **Default:** `0`
- Enable batch-invariant mode: deterministic results regardless of batch composition. Requires NVIDIA GPU with compute capability >= 9.0.

#### `VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER`
- Allow use of FlashInfer FP8 block-scale GEMM for linear layers. This uses TensorRT-LLM kernels and requires SM90+ (Hopper).

#### `VLLM_COMPILE_CACHE_SAVE_FORMAT`
- Format for saving torch.compile cache artifacts - "binary": saves as binary file Safe for multiple vllm serve processes accessing the same torch compile cache. - "unpacked": saves as directory structure (for inspection/debugging) NOT multiprocess ...

#### `VLLM_CPU_ATTN_SPLIT_KV`
- (CPU backend only) whether to enable attention spilt KV.

#### `VLLM_CPU_INT4_W4A8`
- **Default:** `1`
- (CPU backend only) whether to use SGLang INT4 W4A8 kernels for AWQ.

#### `VLLM_CPU_KVCACHE_SPACE`
- (CPU backend only) CPU key-value cache space. default is None and will be set as 4 GB

#### `VLLM_CPU_NUM_OF_RESERVED_CPU`
- (CPU backend only) CPU cores not used by OMP threads . Those CPU cores will not be used by OMP threads of a rank.

#### `VLLM_CPU_OMP_THREADS_BIND`
- **Default:** `auto`
- (CPU backend only) CPU core ids bound by OpenMP threads, e.g., "0-31", "0,1,2", "0-31,33". CPU cores of different ranks are separated by '|'.

#### `VLLM_CPU_SGL_KERNEL`
- **Default:** `0`
- (CPU backend only) whether to use SGL kernels, optimized for small batch.

#### `VLLM_DBO_COMM_SMS`
- The number of SMs/CUs to allocate for communication kernels when running DBO; the rest will be allocated to compute. Default: 20 on CUDA (SMs), 64 on ROCm (CUs).

#### `VLLM_DEEPEPLL_NVFP4_DISPATCH`
- Whether to use DeepEPLL kernels for NVFP4 quantization and dispatch method only supported on Blackwell GPUs and with https://github.com/deepseek-ai/DeepEP/pull/341

#### `VLLM_DEEPEP_BUFFER_SIZE_MB`
- The size in MB of the buffers (NVL and RDMA) used by DeepEP

#### `VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE`
- Force DeepEP to use intranode kernel for inter-node communication in high throughput mode. This is useful archive higher prefill throughput on system supports multi-node nvlink (e.g GB200).

#### `VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL`
- Allow DeepEP to use MNNVL (multi-node nvlink) for internode_ll kernel, turn this for better latency on GB200 like system

#### `VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE`
- DeepEP v2: enable two-tier NVLink+RDMA hybrid mode

#### `VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION`
- DeepEP v2: trade precision for transfer size in combine

#### `VLLM_DEEPEP_V2_PREFER_OVERLAP`
- DeepEP v2: use fewer SMs at slight throughput cost

#### `VLLM_DEEP_GEMM_WARMUP`
- DeepGemm JITs the kernels on-demand. The warmup attempts to make DeepGemm JIT all the required kernels before model execution so there is no JIT'ing in the hot-path. However, this warmup increases the engine startup time by a couple of minutes. Av...

#### `VLLM_DISABLED_KERNELS`
- List of quantization kernels that should be disabled, used for testing and performance comparisons. Currently only affects MPLinearKernel selection (kernels: MacheteLinearKernel, MarlinLinearKernel, ExllamaLinearKernel)

#### `VLLM_DISABLE_COMPILE_CACHE`
- 

#### `VLLM_DISABLE_PYNCCL`
- Disable pynccl (using torch.distributed instead)

#### `VLLM_DISABLE_SHARED_EXPERTS_STREAM`
- Disables parallel execution of shared_experts via separate cuda stream

#### `VLLM_DISTRIBUTED_USE_SPLIT_GROUP`
- When True, GroupCoordinator constructs its CPU/device subgroups via ``torch.distributed.split_group(backend=...)`` and ``init_distributed_environment`` initializes the default PG with mixed ``cpu:gloo,cuda:nccl`` backend + eager ``device_id`` bind...

#### `VLLM_ENABLE_CUDAGRAPH_GC`
- Controls garbage collection during CUDA graph capture. If set to 0 (default), enables GC freezing to speed up capture time. If set to 1, allows GC to run during capture.

#### `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE`
- 

#### `VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING`
- If set to 1, enable coordinate_descent_tuning; By default, this is enabled (1)

#### `VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE`
- Enable max_autotune & coordinate_descent_tuning in inductor_config to compile static shapes passed from compile_sizes in compilation_config If set to 1, enable max_autotune; By default, this is enabled (1)

#### `VLLM_ENABLE_PREGRAD_PASSES`
- Inductor's pre-grad passes don't do anything for vLLM. The pre-grad passes get run even on cache-hit and negatively impact vllm cold compile times by O(1s) Can remove this after the following issue gets fixed TODO(luka): maybe_inplace requires thi...

#### `VLLM_ENABLE_STARTUP_PLAN`
- Opt-in persistence of the startup plan. When enabled, each worker saves the memory-profiling result (the suggested --kv-cache-memory value and the free-memory baseline) under VLLM_CACHE_ROOT/startup_plan/, keyed by a hardware+config fingerprint, a...

#### `VLLM_ENABLE_V1_MULTIPROCESSING`
- If set, enable multiprocessing in LLM for the V1 code path.

#### `VLLM_FASTSAFETENSORS_QUEUE_SIZE`
- Queue size for fastsafetensors ParallelLoader pipelined weight loading. Peak load-time VRAM is roughly model_weights + (1 + queue_size) * shard_size. Default 0 preserves the non-pipelined memory footprint so this change does not shrink the loadabl...

#### `VLLM_FLASHINFER_ALLREDUCE_BACKEND`
- Flashinfer fused allreduce backend.

#### `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR`
- Override the directory for the FlashInfer autotune config cache.

#### `VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS`
- Comma-separated FlashInfer op names to exclude from autotuning, using the heuristic fallback tactic instead. Unset: skip "fp4_gemm" when the CuTe-DSL NVFP4 linear kernel is selected. Empty: skip nothing.

#### `VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE`
- Control the workspace buffer size for the FlashInfer backend.

#### `VLLM_FLOAT32_MATMUL_PRECISION`
- Controls PyTorch float32 matmul precision mode within vLLM workers. Valid options mirror torch.set_float32_matmul_precision

#### `VLLM_FORCE_AOT_LOAD`
- **Default:** `0`
- Force vllm to always load AOT compiled models from disk. Failure to load will result in a hard error when this is enabled. Will be ignored when VLLM_USE_AOT_COMPILE is disabled.

#### `VLLM_HAS_FLASHINFER_CUBIN`
- If set, it means we pre-downloaded cubin files and flashinfer will read the cubin files directly.

#### `VLLM_HUMMING_INPUT_QUANT_CONFIG`
- The activation dtype config for humming kernel

#### `VLLM_HUMMING_MOE_GEMM_TYPE`
- Whether to use indexed gemm for humming moe if 1, force use indexed gemm if 0, force use grouped gemm if None, choose better gemm type automatically

#### `VLLM_HUMMING_ONLINE_QUANT_CONFIG`
- The online quantization dtype for humming kernel

#### `VLLM_HUMMING_USE_F16_ACCUM`
- Whether to use fp16 accumulator mma

#### `VLLM_KV_CACHE_LAYOUT`
- KV Cache layout used throughout vllm. Some common values are: - NHD - HND Where N=num_blocks, H=num_heads and D=head_size. The default value will leave the layout choice to the backend. Mind that backends may only implement and support a subset of...

#### `VLLM_LORA_DISABLE_PDL`
- **Default:** `0`
- Disable PDL for LoRA, as enabling PDL with LoRA on SM100 causes Triton compilation to fail.

#### `VLLM_LORA_ENABLE_DUAL_STREAM`
- Whether to enable dual cuda streams for LoRA computation (used by both BaseLinearLayerWithLoRA and FusedMoEWithLoRA to overlap the base layer compute with the LoRA fast path).

#### `VLLM_MARLIN_INPUT_DTYPE`
- The activation dtype for marlin kernel

#### `VLLM_MARLIN_USE_ATOMIC_ADD`
- Whether to use atomicAdd reduce in gptq/awq marlin kernel.

#### `VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE`
- Control the maximum number of tokens per expert supported by the NVFP4 MoE CUTLASS Kernel. This value is used to create a buffer for the blockscale tensor of activations NVFP4 Quantization. This is used to prevent the kernel from running out of me...

#### `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS`
- If set to 1, enable CUDA graph memory estimation during memory profiling. This profiles CUDA graph memory usage to provide more accurate KV cache memory allocation. Enabled by default as of v0.21.0

#### `VLLM_MLA_DISABLE`
- **Default:** `0`
- If set, vLLM will disable the MLA attention optimizations.

#### `VLLM_MOE_ROUTING_SIMULATION_STRATEGY`
- MoE routing strategy selector. See `RoutingSimulator.get_available_strategies()` # for available strategies. Custom routing strategies can be registered by RoutingSimulator.register_strategy() Note: custom strategies may not produce correct model ...

#### `VLLM_MOE_SKIP_PADDING`
- **Default:** `0`
- Skip cudagraph/DP padding tokens in the MoE path by forcing their expert ids to -1 so the dispatch and experts drop them. Requires a MoE kernel that treats topk_id == -1 as a skip sentinel; off by default because not all kernels support it yet.

#### `VLLM_MOE_USE_DEEP_GEMM`
- Allow use of DeepGemm specifically for MoE fused ops (overrides only MoE).

#### `VLLM_MQ_MAX_CHUNK_BYTES_MB`
- Control the max chunk bytes (in MB) for the rpc message queue. Object larger than this threshold will be broadcast to worker processes via zmq.

#### `VLLM_MSGPACK_ZERO_COPY_THRESHOLD`
- Control the threshold for msgspec to use 'zero copy' for serialization/deserialization of tensors. Tensors below this limit will be encoded into the msgpack buffer, and tensors above will instead be sent via a separate message. While the sending s...

#### `VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD`
- Token-count cutoff for multi-stream overlap of the attention input GEMM with auxiliary GEMMs (e.g. fused_wqa_wkv overlapped with indexer weights / kv-score projections in DeepSeek-V4). At or below this many tokens the FP8 main GEMM has idle SMs to...

#### `VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD`
- Disable aiter ops unless specifically enabled. Acts as a parent switch to enable the rest of the other operations. On hardware without a native MXFP8 kernel (e.g. ROCm gfx942 / MI300), the MXFP8 emulation path dequantizes weights MXFP8->BF16 once ...

#### `VLLM_PP_LAYER_PARTITION`
- **Default:** `None`
- Pipeline stage partition strategy

#### `VLLM_PREFIX_CACHE_RETENTION_INTERVAL`
- Retain local sliding-window KV checkpoints for prefix caching. Unset (default) preserves the dense local checkpointing behavior. `0` retains only the latest completed prompt boundary. Positive values retain checkpoints at the specified interval bo...

#### `VLLM_ROCM_AITER_MOE_DISPATCH_POLICY`
- MoE sorting dispatch policy for AITER fused MoE kernels. 0 = auto (default): single-pass for small batches, multi-pass for large batches 1 = always single-pass: one kernel launch, no workspace, may be preferred for low-concurrency decode workloads...

#### `VLLM_ROCM_FP8_MFMA_PAGE_ATTN`
- If set, use the fp8 mfma in rocm paged attention.

#### `VLLM_ROCM_FP8_PADDING`
- **Default:** `1`
- Pad the fp8 weights to 256 bytes for ROCm

#### `VLLM_ROCM_MOE_PADDING`
- **Default:** `1`
- Pad the weights for the moe kernel

#### `VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16`
- Custom quick allreduce kernel for MI3* cards Due to the lack of the bfloat16 asm instruction, bfloat16 kernels are slower than fp16, If environment variable is set to 1, the input is converted to fp16

#### `VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB`
- Custom quick allreduce kernel for MI3* cards. Controls the maximum allowed number of data bytes(MB) for custom quick allreduce communication. Default: 2048 MB. Data exceeding this size will use either custom allreduce or RCCL communication.

#### `VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB`
- Custom quick allreduce kernel for MI3* cards. Controls the minimum allowed number of data bytes(MB) required to use custom quick allreduce communication. If unset, use the built-in threshold table.

#### `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION`
- Custom quick allreduce kernel for MI3* cards Choice of quantization level: FP, INT8, INT6, INT4, INT3 or NONE Recommended for large models to get allreduce

#### `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB`
- Controls the minimum tensor size (KB, where 1 KB = 1024 bytes) required to use the configured QuickReduce codec. Smaller tensors use FP QuickReduce. This does not affect QuickReduce eligibility.

#### `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT`
- Whether to use the shuffled kv cache layout

#### `VLLM_ROCM_USE_AITER`
- 

#### `VLLM_ROCM_USE_AITER_CUSTOM_AR`
- Use AITER's CustomAllreduce as the custom-allreduce backend inside vLLM's CudaCommunicator on ROCm.

#### `VLLM_ROCM_USE_AITER_FP4BMM`
- Whether to use aiter triton fp4 bmm kernel By default is enabled.

#### `VLLM_ROCM_USE_AITER_FP4_ASM_GEMM`
- Whether to use aiter fp4 gemm asm. By default is disabled.

#### `VLLM_ROCM_USE_AITER_FP8BMM`
- Whether to use aiter triton fp8 bmm kernel By default is enabled.

#### `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS`
- Whether to use aiter fusion shared experts ops. By default is disabled.

#### `VLLM_ROCM_USE_AITER_LINEAR`
- use aiter linear op if aiter ops are enabled The following list of related ops - scaled_mm (per-tensor / rowwise) - use aiter tuned gemms for unquantized gemms

#### `VLLM_ROCM_USE_AITER_LINEAR_HIPBMM`
- 

#### `VLLM_ROCM_USE_AITER_MHA`
- Whether to use aiter mha ops. By default is enabled.

#### `VLLM_ROCM_USE_AITER_MLA`
- Whether to use aiter mla ops. By default is enabled.

#### `VLLM_ROCM_USE_AITER_MOE`
- Whether to use aiter moe ops. By default is enabled.

#### `VLLM_ROCM_USE_AITER_RMSNORM`
- use aiter rms norm op if aiter ops are enabled.

#### `VLLM_ROCM_USE_AITER_TRITON_GEMM`
- Whether to use aiter triton kernels for gemm ops. By default is enabled.

#### `VLLM_ROCM_USE_AITER_TRITON_ROPE`
- Whether to use aiter rope. By default is disabled.

#### `VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION`
- Use AITER triton unified attention for V1 attention

#### `VLLM_ROCM_USE_SKINNY_GEMM`
- use rocm skinny gemms

#### `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`
- Limits when we run shared_experts in a separate stream. We found out that for large batch sizes, the separate stream execution is not beneficial (most likely because of the input clone) TODO(alexm-redhat): Tune to be more dynamic based on GPU type

#### `VLLM_SKIP_P2P_CHECK`
- **Default:** `1`
- We assume drivers can report p2p status correctly. If the program hangs when using custom allreduce, potantially caused by a bug in the driver (535 series), if might be helpful to set VLLM_SKIP_P2P_CHECK=0 so that vLLM can verify if p2p is actuall...

#### `VLLM_SSM_CONV_STATE_LAYOUT`
- SSM conv state layout used for Mamba models. - SD: (state_len, dim) — dim contiguous (default) - DS: (dim, state_len) — TP-sharded dim on dim1, consistent with SSM temporal state and HND KV cache layout.

#### `VLLM_TEST_FORCE_FP8_MARLIN`
- If set, forces FP8 Marlin to be used for FP8 quantization regardless of the hardware support for FP8 compute.

#### `VLLM_TEST_FORCE_LOAD_FORMAT`
- 

#### `VLLM_TRITON_FORCE_FIRST_CONFIG`
- If set, monkey-patch triton.runtime.autotuner.Autotuner.run to skip benchmarking and select the first valid config (walking past invalid ones). Used to eliminate autotuning variability when measuring kernel performance and applied before running a...

#### `VLLM_TRITON_USE_TD`
- Use tensor descriptors for Q/K/V loads and output stores in the Triton unified-attention kernel.  Enables HW 2D block reads on Intel XPU; the non-TD branch is dead-code-eliminated at Triton compile time so other platforms see no overhead.  Tri-sta...

#### `VLLM_TUNED_CONFIG_FOLDER`
- **Default:** `None`
- User override folder for tuned Triton-kernel configs. Shared by MoE, Mamba SSU, and LoRA. Filenames are distinct so one folder can hold all. Each component first checks this folder, then the configs shipped with vLLM (if any). If no JSON matches, ...

#### `VLLM_USE_AOT_COMPILE`
- Feature flag to enable/disable AOT compilation. This will ensure compilation is done in warmup phase and the compilation will be reused in subsequent calls.

#### `VLLM_USE_BREAKABLE_CUDAGRAPH`
- Experimental: breakable cudagraph does not rely on torch.compile

#### `VLLM_USE_BYTECODE_HOOK`
- Feature flag to enable/disable bytecode in TorchCompileWithNoGuardsWrapper.

#### `VLLM_USE_DEEP_GEMM`
- **Default:** `1`
- Allow use of DeepGemm kernels for fused moe ops.

#### `VLLM_USE_DEEP_GEMM_E8M0`
- Whether to use E8M0 scaling when DeepGEMM is used on Blackwell GPUs.

#### `VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES`
- Whether to create TMA-aligned scale tensor when DeepGEMM is used.

#### `VLLM_USE_FASTOKENS`
- **Default:** `0`
- If true, replace the Rust BPE backend that powers HF fast tokenizers with the `fastokens` (https://github.com/crusoecloud/fastokens) shim. Applies to any tokenizer mode that loads an HF fast tokenizer (`hf`, `deepseek_v32`, `deepseek_v4`, …). The ...

#### `VLLM_USE_FLASHINFER_MOE_INT4`
- Allow use of FlashInfer MxInt4 MoE kernels for fused moe ops.

#### `VLLM_USE_FLASHINFER_SAMPLER`
- Whether to use the FlashInfer top-k / top-p sampler on CUDA. Enabled by default when the hardware supports it — set to 0 to opt out explicitly, which forces the PyTorch-native (Triton for bs>=8) path.

#### `VLLM_USE_FUSED_MOE_GROUPED_TOPK`
- Whether to use fused grouped_topk used for MoE expert selection.

#### `VLLM_USE_MEGA_AOT_ARTIFACT`
- Enable loading compiled models directly from cached standalone compile artifacts without re-splitting graph modules. This reduces overhead during model loading by using reconstruct_serializable_fn_from_mega_artifact.

#### `VLLM_USE_NCCL_SYMM_MEM`
- Flag to enable NCCL symmetric memory allocation and registration

#### `VLLM_USE_OINK_OPS`
- Optional: enable external Oink custom ops (e.g., Blackwell RMSNorm). Disabled by default.

#### `VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE`
- If the env var is set, Ray Compiled Graph uses the specified channel type to communicate between workers belonging to different pipeline-parallel stages. Available options: - "auto": use the default channel type - "nccl": use NCCL for communicatio...

#### `VLLM_USE_RAY_COMPILED_DAG_OVERLAP_COMM`
- If the env var is set, it enables GPU communication overlap (experimental feature) in Ray's Compiled Graph.

#### `VLLM_USE_RAY_V2_EXECUTOR_BACKEND`
- When True and distributed_executor_backend="ray", use RayExecutorV2 (MQ-based) instead of RayDistributedExecutor (compiled-graph backend).

#### `VLLM_USE_RAY_WRAPPED_PP_COMM`
- If the env var is set, it uses a Ray Communicator wrapping vLLM's pipeline parallelism communicator to interact with Ray's Compiled Graph. Otherwise, it uses Ray's NCCL communicator.

#### `VLLM_USE_SIMPLE_KV_OFFLOAD`
- Enable simple KV offload.

#### `VLLM_USE_SPINLOOP_EXT`
- **Default:** `0`
- If set to 1, use Python spinloop extension to poll in a more efficient way when using the mp backend.

#### `VLLM_USE_STANDALONE_COMPILE`
- Feature flag to enable/disable Inductor standalone compile. In torch <= 2.7 we ignore this flag; in torch >= 2.9 this is enabled by default.

#### `VLLM_USE_TRITON_AWQ`
- **Default:** `0`
- If set, vLLM will use Triton implementations of AWQ.

#### `VLLM_USE_V2_MODEL_RUNNER`
- Flag to control the v2 model runner. If unset, use config defaults.

#### `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE`
- Controls the maximum number of requests to handle in a single asyncio task when processing per-token outputs in the V1 AsyncLLM interface. It is applicable when handling a high concurrency of streaming requests. Setting this too high can result in...

#### `VLLM_WORKER_MULTIPROC_METHOD`
- Use dedicated multiprocess context for workers. Both spawn and fork work

#### `VLLM_XLA_CACHE_PATH`
- Path to the XLA persistent cache directory. Only used for XLA devices such as TPUs.

#### `VLLM_XLA_CHECK_RECOMPILATION`
- If set, assert on XLA recompilation after each execution step.

#### `VLLM_XLA_USE_SPMD`
- **Default:** `0`
- Enable SPMD mode for TPU backend.

#### `VLLM_XPU_ENABLE_XPU_GRAPH`
- Whether enable XPU graph on Intel GPU

#### `VLLM_XPU_USE_SAMPLER_KERNEL`
- whether use xpu specific sample kernel

#### `VLLM_ZENTORCH_WEIGHT_PREPACK`
- (Zen CPU backend) eagerly prepack weights into ZenDNN blocked layout at model load time. Eliminates per-inference layout conversion overhead.

#### `V_SCALE_CONSTANT`
- **Default:** `100`
- Divisor for dynamic value scale factor calculation for FP8 KV Cache
