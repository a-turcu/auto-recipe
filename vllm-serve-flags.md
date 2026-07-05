# vLLM `serve` Complete Flag Reference

The `vllm serve` command combines **two** argument groups: `FrontendArgs` (API server) + `AsyncEngineArgs` (engine), totaling **~300+ tunable parameters** across CLI flags, environment variables, and config files.

---

## Engine Arguments (`AsyncEngineArgs` — 160+ flags)

### Model Loading

| Flag | Description |
|---|---|
| `--model` | Model ID or path |
| `--tokenizer` | Tokenizer override |
| `--tokenizer-mode` | `auto`, `slow`, `mistral` |
| `--revision` | Model revision |
| `--code-revision` | Model code revision |
| `--hf-config-path` | Custom HF config path |
| `--hf-overrides` | Override HF config fields (JSON) |
| `--hf-token` | HuggingFace auth token |
| `--trust-remote-code` | Trust remote code from HF |
| `--dtype` | `auto`, `float16`, `bfloat16`, `float32`, `float8` |
| `--load-format` | `safetensors`, `fastsafetensors`, `tensorizer`, `bitsandbytes`, `compressed-tensors`, `dummy`, `mxfp4`, `instanttensor` |
| `--quantization` | `fp8`, `awq`, `gptq`, `compressed-tensors`, `mxfp4`, `bitsandbytes`, `marlin`, `qqq`, `experts`, `None` |
| `--config-format` | `param`, `mistral`, `dbrx` |
| `--quantization-config` | Quantization config override (JSON) |
| `--model-impl` | Model implementation class |
| `--runner` | `autoregressive`, `generative-embedding`, `pooling`, `reward` |
| `--convert` | Convert option |
| `--ignore-patterns` | Files to ignore when loading |
| `--download-dir` | Download directory |
| `--use-tqdm-on-load` | Show progress bar |
| `--pt-load-map-location` | Map location for torch.load |

### Model Behavior

| Flag | Description |
|---|---|
| `--max-model-len` | Max sequence length |
| `--num-gpu-blocks-override` | Override GPU block count |
| `--served-model-name` | Custom API model name |
| `--seed` | Random seed |
| `--enforce-eager` | Disable CUDA graphs |
| `--max-logprobs` | Max logprobs to return |
| `--logprobs-mode` | `logprob_tokens`, `token_ids` |
| `--use-fp64-gumbel` | FP64 Gumbel sampling |
| `--watermark` | Watermark sampling |
| `--generation-config` | Override generation config (JSON) |
| `--override-generation-config` | Override via JSON |
| `--pooler-config` | Pooler config (JSON) |
| `--language-model-only` | Skip multimodal encoder |
| `--mm-encoder-only` | Skip language model |
| `--mm-encoder-tp-mode` | Multimodal encoder TP mode |
| `--mm-encoder-attn-backend` | Vision encoder attention backend |
| `--mm-encoder-attn-dtype` | Vision encoder dtype |
| `--mm-encoder-fp8-scale-path` | FP8 scale path for encoder |
| `--limit-mm-per-prompt` | Limit multimodal inputs per prompt |
| `--default-mm-loras` | Default multimodal LoRA |
| `--enable-mm-embeds` | Enable multimodal embeddings |
| `--mm-processor-cache-gb` | MM processor cache size |
| `--mm-processor-cache-type` | MM processor cache type |
| `--mm-processor-kwargs` | MM processor kwargs (JSON) |
| `--mm-shm-cache-max-object-size-mb` | MM cache max object size |
| `--interleave-mm-strings` | Interleave MM strings |
| `--allowed-media-domains` | Allowed media domains |
| `--allowed-local-media-path` | Local media path |
| `--media-io-kwargs` | Media I/O kwargs |
| `--mm-tensor-ipc` | Multimodal tensor IPC |

### Parallelism / Distributed

| Flag | Description |
|---|---|
| `-tp` / `--tensor-parallel-size` | Tensor parallelism degree |
| `-pp` / `--pipeline-parallel-size` | Pipeline parallelism degree |
| `-dp` / `--data-parallel-size` | Data parallelism degree |
| `--data-parallel-backend` | `ray` or `process` |
| `--data-parallel-external-lb` | External load balancing |
| `--data-parallel-hybrid-lb` | Hybrid load balancing |
| `--data-parallel-multi-port-external-lb` | Multi-port external LB |
| `--data-parallel-rank` | Data parallel rank |
| `--data-parallel-start-rank` | Start rank for hybrid LB |
| `--data-parallel-size-local` | Local DP size |
| `--data-parallel-address` | DP master address |
| `--data-parallel-rpc-port` | DP RPC port |
| `--distributed-executor-backend` | `ray` or `standalone` |
| `--distributed-timeout-seconds` | Distributed timeout |
| `--cpu-distributed-timeout-seconds` | CPU distributed timeout |
| `--master-addr` | Master address |
| `--master-port` | Master port |
| `--nnodes` | Number of nodes |
| `--node-rank` | Node rank |
| `--disable-custom-all-reduce` | Disable custom all-reduce |
| `--ray-workers-use-nsight` | Profile workers with nsight |
| `--enable-expert-parallel` | Expert parallelism |
| `--expert-placement-strategy` | `auto`, `spread`, `packed` |
| `--enable-plb` | Placement LB |
| `--plb-config` | PLB config JSON |
| `--enable-ep-weight-filter` | EP weight filtering |
| `--all2all-backend` | All2All backend |
| `--dcp-comm-backend` | DCP comm backend |
| `--enable-mixed-moe-lora-format` | Mixed MoE LoRA format |
| `--return-routed-experts` | Return routed experts |
| `--enable-elastic-ep` | Elastic expert parallelism |
| `--decode-context-parallel-size` | Decode context parallelism |
| `--prefill-context-parallel-size` | Prefill context parallelism |
| `--cp-kv-cache-interleave-size` | Context parallel KV interleave |
| `--dcp-kv-cache-interleave-size` | DCP KV interleave |
| `--disable-hybrid-kv-cache-manager` | Disable hybrid KV manager |

### Memory

| Flag | Description |
|---|---|
| `--gpu-memory-utilization` | VRAM fraction (0.5–0.95) |
| `--num-gpu-blocks-override` | Override GPU blocks |
| `--cpu-offload-gb` | CPU offload GB |
| `--cpu-offload-params` | Offload specific params |
| `--offload-backend` | Offload backend |
| `--offload-group-size` | Offload group size |
| `--offload-num-in-group` | Num in offload group |
| `--offload-params` | Params to offload |
| `--offload-prefetch-step` | Prefetch step |
| `--kv-cache-memory-bytes` | KV cache memory bytes |
| `--kv-cache-dtype` | `auto`, `fp8`, `fp8_e4m3`, `fp8_e5m2` |
| `--kv-cache-dtype-skip-layers` | Layers to skip KV cache dtype |
| `--kv-sharing-fast-prefill` | KV sharing fast prefill |
| `--disable-sliding-window` | Disable sliding window |
| `--numa-bind` | NUMA binding |
| `--numa-bind-cpus` | NUMA cpus |
| `--numa-bind-nodes` | NUMA nodes |
| `--kv-cache-metrics` | KV cache metrics |
| `--kv-cache-metrics-sample` | KV cache metrics sample |

### Scheduler

| Flag | Description |
|---|---|
| `--max-num-batched-tokens` | Max tokens per batch |
| `--max-num-seqs` | Max sequences |
| `--enable-chunked-prefill` | Chunked prefill |
| `--scheduling-policy` | `lru` or `fcfs` |
| `--scheduler-cls` | Custom scheduler class |
| `--stream-interval` | Stream interval |
| `--enable-log-requests` | Log requests |
| `--disable-log-stats` | Disable log stats |
| `--log-prob-blob-store` | Log prob blob store |
| `--aggregate-engine-logging` | Aggregate engine logging |
| `--enable-logging-iteration-details` | Log iteration details |
| `--max-long-partial-prefills` | Max long partial prefill |
| `--max-long-prefill-token-threshold` | Long prefill threshold |
| `--max-num-partial-prefills` | Max partial prefill |
| `--scheduler-reserve-full-isl` | Reserve full ISL |
| `--ubo-batch-size` | Ubo batch size |

### Attention

| Flag | Description |
|---|---|
| `--attention-backend` | `flashinfer`, `flash_attn`, `TRITON_ATTN` |
| `--attention-config` | Attention config JSON |
| `--block-size` | Block size (`8`, `16`, `32`) |
| `--prefix-caching-hash-algo` | Prefix caching hash algo |
| `--enable-prefix-caching` | Enable prefix caching |
| `--enable-flashinfer-autotune` | FlashInfer autotuning |
| `--override-attention-dtype` | Override attention dtype |
| `--disable-cascade-attn` | Disable cascade attention |
| `--disable-chunked-mm-input` | Disable chunked MM input |

### Compilation

| Flag | Description |
|---|---|
| `--compilation-config` | Compilation config JSON |
| `--max-cudagraph-capture-size` | Max CUDA graph capture size |
| `--cudagraph-capture-sizes` | CUDA graph capture sizes |
| `--cudagraph-metrics` | CUDA graph metrics |
| `--enable-cumem-allocator` | cuMem allocator |
| `--optimization-level` | `0`, `1`, `2`, `3` |
| `--performance-mode` | `throughput`, `latency`, `token` |
| `--skip-mm-profiling` | Skip MM profiling |
| `--enable-mfu-metrics` | Enable MFU metrics |

### Speculative Decoding

| Flag | Description |
|---|---|
| `--spec-method` | `none`, `dflash`, `mvls`, `mltlm` |
| `--spec-model` | Draft model ID |
| `--spec-tokens` | Number of speculative tokens |
| `--speculative-config` | Speculative config JSON |

### KV Transfer / Disaggregated Serving

| Flag | Description |
|---|---|
| `--kv-transfer-config` | KV transfer config JSON |
| `--enable-dbo` | Disaggregated prefill |
| `--dbo-prefill-token-threshold` | DBO prefill threshold |
| `--dbo-decode-token-threshold` | DBO decode threshold |
| `--kv-events-config` | KV events config JSON |

### MoE

| Flag | Description |
|---|---|
| `--moe-backend` | `cutlass`, `deepgemm`, `aotriton` |
| `--linear-backend` | `marlin`, `qqq`, `gptq`, `awq` |
| `--ir-op-priority` | IR op priority |
| `--kernel-config` | Kernel config JSON |

### Mamba

| Flag | Description |
|---|---|
| `--mamba-backend` | `mamba_ssm`, `causal-conv1d` |
| `--mamba-block-size` | Mamba block size |
| `--mamba-cache-dtype` | Mamba cache dtype |
| `--mamba-cache-mode` | Mamba cache mode |
| `--mamba-cache-philox-rounds` | Philox rounds |
| `--mamba-ssm-cache-dtype` | Mamba SSM cache dtype |
| `--enable-mamba-cache-stochastic-rounding` | Stochastic rounding |

### LoRA

| Flag | Description |
|---|---|
| `--enable-lora` | Enable LoRA |
| `--max-loras` | Max concurrent LoRA |
| `--max-lora-rank` | Max LoRA rank |
| `--max-cpu-loras` | Max CPU LoRA |
| `--fully-sharded-loras` | Fully sharded LoRA |
| `--lora-dtype` | `auto`, `float16`, `bfloat16` |
| `--lora-target-modules` | Target modules |
| `--specialize-active-lora` | Specialize active LoRA |

### Embeddings / Prompt Cache

| Flag | Description |
|---|---|
| `--enable-prompt-embeds` | Prompt embeddings |
| `--default-mm-loras` | Default MM LoRA |
| `--io-processor-plugin` | I/O processor plugin |

### Reasoning

| Flag | Description |
|---|---|
| `--reasoning-parser` | Reasoning parser |
| `--reasoning-parser-plugin` | Reasoning parser plugin |
| `--reasoning-config` | Reasoning config JSON |

### Structured Outputs

| Flag | Description |
|---|---|
| `--structured-outputs-config` | Structured outputs config |

### Diffusion

| Flag | Description |
|---|---|
| `--diffusion-config` | Diffusion config JSON |

### EC Transfer

| Flag | Description |
|---|---|
| `--ec-transfer-config` | EC transfer config JSON |

### Profiler

| Flag | Description |
|---|---|
| `--profiler-config` | Profiler config JSON |

### Observability

| Flag | Description |
|---|---|
| `--otlp-traces-endpoint` | OTLP traces endpoint |
| `--collect-detailed-traces` | Collect detailed traces |
| `--show-hidden-metrics-for-version` | Show hidden metrics |

### Sleep Mode

| Flag | Description |
|---|---|
| `--enable-sleep-mode` | Enable sleep mode |

### Renderer

| Flag | Description |
|---|---|
| `--renderer-num-workers` | Renderer workers |

### Miscellaneous Engine

| Flag | Description |
|---|---|
| `--skip-tokenizer-init` | Skip tokenizer init |
| `--tokens-only` | Tokens only endpoint |
| `--seed` | Random seed |
| `--model-loader-extra-config` | Model loader extra config |
| `--model-weights` | Model weights |
| `--worker-cls` | Custom worker class |
| `--worker-extension-cls` | Custom worker extension |
| `--safetensors-load-strategy` | Safetensors load strategy |
| `--safetensors-prefetch-block-size` | Safetensors prefetch block size |
| `--safetensors-prefetch-num-threads` | Safetensors prefetch threads |
| `--max-parallel-loading-workers` | Max parallel loading workers |
| `--async-scheduling` | Async scheduling |
| `--disable-nccl-for-dp-sync` | Disable NCCL for DP sync |
| `--gdn-prefill-backend` | GDN prefill backend |
| `--video-pruning-rate` | Video pruning rate |
| `--logits-processors` | Custom logits processors |
| `--allow-deprecated-quantization` | Allow deprecated quantization |

---

## API Server Arguments (`FrontendArgs` — 45+ flags)

### Server

| Flag | Description |
|---|---|
| `--host` | Bind host |
| `--port` | Bind port (default 8000) |
| `--uds` | Unix domain socket path |
| `--api-server-count` | Number of API server processes |
| `--headless` | Headless mode (no API server) |
| `--config` | Config file path |
| `--grpc` | Launch gRPC server |

### Logging

| Flag | Description |
|---|---|
| `--uvicorn-log-level` | `critical`, `error`, `warning`, `info`, `debug`, `trace` |
| `--disable-uvicorn-access-log` | Disable access log |
| `--disable-access-log-for-endpoints` | Exclude endpoints from access log |
| `--log-config-file` | Logging config JSON file |
| `--max-log-len` | Max log length |
| `--enable-log-outputs` | Log model outputs |
| `--enable-log-deltas` | Log output deltas |
| `--log-error-stack` | Log error stack traces |

### Chat / Prompt

| Flag | Description |
|---|---|
| `--chat-template` | Chat template file or string |
| `--chat-template-content-format` | `auto`, `string`, `openai` |
| `--trust-request-chat-template` | Trust request-provided template |
| `--default-chat-template-kwargs` | Default chat template kwargs JSON |
| `--response-role` | Role name for generation |
| `--return-tokens-as-token-ids` | Return tokens as IDs |
| `--enable-prompt-tokens-details` | Include prompt tokens details |

### Tool Calling

| Flag | Description |
|---|---|
| `--enable-auto-tool-choice` | Auto tool choice |
| `--exclude-tools-when-tool-choice-none` | Exclude tools when none |
| `--tool-call-parser` | Tool call parser name |
| `--tool-parser-plugin` | Tool parser plugin |
| `--tool-server` | Tool server host:port |

### Security

| Flag | Description |
|---|---|
| `--api-key` | API key(s) |
| `--allow-credentials` | Allow credentials |
| `--allowed-origins` | CORS origins JSON |
| `--allowed-methods` | CORS methods JSON |
| `--allowed-headers` | CORS headers JSON |
| `--ssl-keyfile` | SSL key file |
| `--ssl-certfile` | SSL cert file |
| `--ssl-ca-certs` | CA certs file |
| `--enable-ssl-refresh` | Auto-refresh SSL |
| `--ssl-cert-reqs` | Client cert required |
| `--ssl-ciphers` | SSL cipher suites |

### HTTP

| Flag | Description |
|---|---|
| `--root-path` | FastAPI root path |
| `--middleware` | ASGI middleware import path |
| `--enable-request-id-headers` | Add X-Request-Id |
| `--disable-fastapi-docs` | Disable OpenAPI/Swagger |
| `--h11-max-incomplete-event-size` | Max incomplete HTTP event size |
| `--h11-max-header-count` | Max HTTP headers |
| `--enable-offline-docs` | Offline FastAPI docs |
| `--enable-flash-late-interaction` | GPU late-interaction scoring |

### LoRA (API server)

| Flag | Description |
|---|---|
| `--lora-modules` | LoRA modules (`name=path` or JSON) |

### Fingerprint

| Flag | Description |
|---|---|
| `--fingerprint-mode` | `full`, `hash`, `custom`, `none` |
| `--fingerprint-value` | Custom fingerprint string |

### Data Parallel Supervisor

| Flag | Description |
|---|---|
| `--data-parallel-supervisor-port` | DP supervisor port |
| `--dp-supervisor-probe-interval-s` | Health probe interval |
| `--dp-supervisor-probe-timeout-s` | Health probe timeout |
| `--dp-supervisor-probe-failure-threshold` | Failure threshold |

### Other

| Flag | Description |
|---|---|
| `--enable-server-load-tracking` | Track load metrics |
| `--enable-force-include-usage` | Always include usage |
| `--enable-tokenizer-info-endpoint` | Expose `/tokenizer_info` |
| `--tokens-only` | Tokens In/Out endpoint only |

---

## Key Environment Variables (from `vllm/envs.py`)

### Performance

| Variable | Default | Impact |
|---|---|---|
| `VLLM_MARLIN_USE_ATOMIC_ADD` | `False` | Faster Marlin kernels |
| `VLLM_USE_DEEP_GEMM` | `True` | Use DeepGEMM kernels |
| `VLLM_MOE_USE_DEEP_GEMM` | `True` | MoE DeepGEMM |
| `VLLM_USE_DEEP_GEMM_E8M0` | `True` | E8M0 DeepGEMM |
| `VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES` | `True` | TMA-aligned scales |
| `VLLM_DEEP_GEMM_WARMUP` | `relax` | `skip`, `full`, `relax` |
| `VLLM_USE_FUSED_MOE_GROUPED_TOPK` | `True` | Fused MoE grouped topk |
| `VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER` | `True` | Blockscale FP8 GEMM |
| `VLLM_USE_FLASHINFER_MOE_INT4` | `False` | FlashInfer MoE INT4 |
| `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR` | — | FlashInfer autotune cache |
| `VLLM_FLASHINFER_ALLREDUCE_BACKEND` | `auto` | `auto`, `trtllm`, `mnnvl` |
| `VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE` | `394MB` | FlashInfer workspace |
| `VLLM_USE_FLASHINFER_MOE_FP4` | — | FlashInfer MoE FP4 |
| `VLLM_FLASHINFER_MOE_BACKEND` | — | FlashInfer MoE backend |
| `VLLM_USE_FLASHINFER_MOE_MXFP4_MXFP8` | — | MXFP4 MoE support |
| `VLLM_USE_FLASHINFER_MOE_FP16` | — | FP16 MoE support |
| `VLLM_USE_FLASHINFER_SAMPLER` | `True` | FlashInfer sampler |
| `VLLM_USE_FLASHINFER_ALLREDUCE_BACKEND` | — | All-reduce backend |
| `VLLM_CUTLASS` | — | Use CUTLASS for NVFP4 |
| `VLLM_USE_OINK_OPS` | `False` | Use OinkOps kernels |

### Memory / CUDA

| Variable | Default | Impact |
|---|---|---|
| `PYTORCH_CUDA_ALLOC_CONF` | — | `expandable_segments:True` recommended |
| `VLLM_ALLOW_LONG_MAX_MODEL_LEN` | `False` | Bypass max model length checks |
| `VLLM_CPU_KVCACHE_SPACE` | `0` | CPU KV cache GB |
| `VLLM_CPU_OMP_THREADS_BIND` | `auto` | CPU OMP thread binding |
| `VLLM_CPU_NUM_OF_RESERVED_CPU` | — | Reserved CPU cores |
| `VLLM_CPU_SGL_KERNEL` | `False` | CPU SGL kernel |
| `VLLM_CPU_ATTN_SPLIT_KV` | `True` | CPU attention split KV |
| `VLLM_ZENTORCH_WEIGHT_PREPACK` | `True` | Zentorch weight prepack |
| `VLLM_CPU_INT4_W4A8` | `True` | CPU INT4 W4A8 |
| `VLLM_ENABLE_V1_MULTIPROCESSING` | `True` | V1 multiprocessing |
| `VLLM_USE_STANDALONE_COMPILE` | `True` | Standalone compile |
| `VLLM_ENABLE_PREGRAD_PASSES` | `True` | Pregrad passes |
| `VLLM_USE_BREAKABLE_CUDAGRAPH` | `False` | Breakable CUDA graph |
| `VLLM_DISABLE_COMPILE_CACHE` | `False` | Disable compile cache |
| `VLLM_DISABLE_PYNCCL` | `False` | Disable pynccl |

### Networking / Distributed

| Variable | Default | Impact |
|---|---|---|
| `VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE` | `auto` | `nccl` or `shm` |
| `VLLM_USE_RAY_COMPILED_DAG_OVERLAP_COMM` | `False` | Overlap communication |
| `VLLM_USE_RAY_WRAPPED_PP_COMM` | `True` | Wrapped PP communication |
| `VLLM_USE_RAY_V2_EXECUTOR_BACKEND` | `False` | Ray v2 executor |
| `VLLM_DISTRIBUTED_USE_SPLIT_GROUP` | `False` | Split group |
| `VLLM_WORKER_MULTIPROC_METHOD` | `fork` | `fork` or `spawn` |
| `VLLM_RAY_PER_WORKER_GPUS` | `1.0` | Ray per-worker GPUs |
| `VLLM_RAY_BUNDLE_INDICES` | — | Ray bundle indices |
| `VLLM_DISABLE_NCCL_FOR_DP_SYNC` | — | Disable NCCL for DP sync |
| `VLLM_SKIP_P2P_CHECK` | `False` | Skip P2P check |
| `VLLM_NIXL_SIDE_CHANNEL_HOST` | `localhost` | NIXL side channel host |
| `VLLM_NIXL_SIDE_CHANNEL_PORT` | `5600` | NIXL side channel port |
| `VLLM_MOONCAKE_BOOTSTRAP_PORT` | `8998` | Mooncake bootstrap port |
| `VLLM_MOONCAKE_STORE_TIER_LOG` | `False` | Mooncake store tier log |
| `VLLM_MOONCAKE_DISK_STAGING_USABLE_RATIO` | `0.9` | Mooncake disk ratio |

### Quantization

| Variable | Default | Impact |
|---|---|---|
| `VLLM_MARLIN_USE_ATOMIC_ADD` | `False` | Atomic adds in Marlin |
| `VLLM_MARLIN_INPUT_DTYPE` | — | `int8` or `fp8` |
| `VLLM_HUMMING_ONLINE_QUANT_CONFIG` | — | Humming quant config |
| `VLLM_HUMMING_INPUT_QUANT_CONFIG` | — | Humming input quant |
| `VLLM_HUMMING_USE_F16_ACCUM` | `False` | F16 accumulation |
| `VLLM_HUMMING_MOE_GEMM_TYPE` | — | `indexed`, `grouped`, `auto` |
| `VLLM_DEEPEPLL_NVFP4_DISPATCH` | `False` | NVFP4 dispatch |
| `VLLM_TEST_FORCE_FP8_MARLIN` | — | Force FP8 Marlin |

### HTTP / API

| Variable | Default | Impact |
|---|---|---|
| `VLLM_API_KEY` | — | API key |
| `VLLM_HTTP_TIMEOUT_KEEP_ALIVE` | `5s` | HTTP keep-alive timeout |
| `VLLM_MAX_N_SEQUENCES` | `16384` | Max sequences |
| `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` | `128` | Output proc chunk size |
| `VLLM_MLA_DISABLE` | `False` | Disable MLA |
| `VLLM_ALLOW_RUNTIME_LORA_UPDATING` | `False` | Runtime LoRA updates |

### Model / Loading

| Variable | Default | Impact |
|---|---|---|
| `VLLM_USE_MODELSCOPE` | `False` | Use ModelScope |
| `VLLM_USE_FASTOKENS` | `False` | Use fast tokens |
| `VLLM_CACHE_ROOT` | `~/.cache/vllm` | Cache root |
| `VLLM_CONFIG_ROOT` | `~/.config/vllm` | Config root |
| `VLLM_RINGBUFFER_WARNING_INTERVAL` | `60` | Ringbuffer warning interval |
| `VLLM_USE_PRECOMPILED` | `False` | Use precompiled wheels |
| `VLLM_USE_PRECOMPILED_RUST` | `False` | Use precompiled Rust |
| `VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX` | `False` | Skip version suffix |
| `VLLM_DOCKER_BUILD_CONTEXT` | `False` | Docker build context |
| `VLLM_KEEP_ALIVE_ON_ENGINE_DEATH` | `False` | Keep alive on engine death |
| `VLLM_ALLOW_INSECURE_SERIALIZATION` | `False` | Allow insecure serialization |
| `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION` | `False` | Disable request ID randomization |

### Logging

| Variable | Default | Impact |
|---|---|---|
| `VLLM_CONFIGURE_LOGGING` | `True` | Configure logging |
| `VLLM_LOGGING_LEVEL` | `INFO` | Log level |
| `VLLM_LOGGING_PREFIX` | `""` | Log prefix |
| `VLLM_LOGGING_STREAM` | `ext://sys.stdout` | Log stream |
| `VLLM_LOGGING_CONFIG_PATH` | — | Logging config path |
| `VLLM_LOGGING_COLOR` | `auto` | Log color |
| `VLLM_LOG_STATS_INTERVAL` | `10.0` | Stats interval |
| `VLLM_TRACE_FUNCTION` | `0` | Trace function |
| `VLLM_LOG_BATCHSIZE_INTERVAL` | `-1` | Batch size interval |
| `VLLM_USE_LAYERNAME` | `True` | Use layer names |

### Sampling

| Variable | Default | Impact |
|---|---|---|
| `Q_SCALE_CONSTANT` | `200` | Q scale constant |
| `K_SCALE_CONSTANT` | `200` | K scale constant |
| `V_SCALE_CONSTANT` | `100` | V scale constant |
| `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` | `True` | FLA packed recurrent decode |
| `VLLM_XGRAMMAR_CACHE_MB` | `0` | XGrammar cache MB |
| `VLLM_REGEX_COMPILATION_TIMEOUT_S` | `5` | Regex compilation timeout |
| `VLLM_MSGPACK_ZERO_COPY_THRESHOLD` | `256` | Msgpack zero-copy threshold |

### V1 / Engine

| Variable | Default | Impact |
|---|---|---|
| `VLLM_USE_V2_MODEL_RUNNER` | `0` | Enable Model Runner V2 (v0.20.0+). Architectural redesign: persistent state, async-native loop, modular runner. Under active migration, not yet default. |
| `VLLM_USE_RUST_FRONTEND` | `False` | Use Rust frontend |
| `VLLM_RUST_FRONTEND_PATH` | `auto` | Rust frontend binary path |
| `VLLM_SERVER_DEV_MODE` | `False` | Server dev mode |
| `VLLM_V1_USE_OUTLINES_CACHE` | `False` | V1 outlines cache |
| `VLLM_TPU_BUCKET_PADDING_GAP` | `0` | TPU bucket padding gap |
| `VLLM_TPU_MOST_MODEL_LEN` | — | TPU most model length |
| `VLLM_TPU_USING_PATHWAYS` | `False` | TPU using Pathways |
| `VLLM_PLUGINS` | — | vLLM plugins |
| `VLLM_LORA_RESOLVER_CACHE_DIR` | — | LoRA resolver cache |
| `VLLM_LORA_RESOLVER_HF_REPO_LIST` | — | LoRA resolver HF repos |
| `VLLM_USE_AOT_COMPILE` | `False` | AOT compile |
| `VLLM_USE_BYTECODE_HOOK` | `True` | Bytecode hook |
| `VLLM_FORCE_AOT_LOAD` | `False` | Force AOT load |
| `VLLM_USE_MEGA_AOT_ARTIFACT` | `False` | Mega AOT artifact |
| `VLLM_USE_TRITON_AWQ` | `False` | Triton AWQ |
| `VLLM_DISABLED_KERNELS` | `[]` | Disabled kernels |

### Media

| Variable | Default | Impact |
|---|---|---|
| `VLLM_ASSETS_CACHE` | `~/.cache/vllm/assets` | Assets cache |
| `VLLM_ASSETS_CACHE_MODEL_CLEAN` | `False` | Clean assets cache |
| `VLLM_IMAGE_FETCH_TIMEOUT` | `5` | Image fetch timeout |
| `VLLM_VIDEO_FETCH_TIMEOUT` | `30` | Video fetch timeout |
| `VLLM_AUDIO_FETCH_TIMEOUT` | `10` | Audio fetch timeout |
| `VLLM_MEDIA_CACHE` | `""` | Media cache |
| `VLLM_MEDIA_CACHE_MAX_SIZE_MB` | `5120` | Media cache max size |
| `VLLM_MEDIA_CACHE_TTL_HOURS` | `24` | Media cache TTL |
| `VLLM_MEDIA_FETCH_MAX_RETRIES` | `3` | Media fetch retries |
| `VLLM_MEDIA_URL_ALLOW_REDIRECTS` | `True` | Allow media URL redirects |
| `VLLM_MEDIA_LOADING_THREAD_COUNT` | `8` | Media loading threads |
| `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` | `25` | Max audio clip size |
| `VLLM_MAX_AUDIO_DECODE_DURATION_S` | `600` | Max audio decode duration |
| `VLLM_MAX_AUDIO_PREPROCESS_WORKERS` | `min(cpu_count, 2)` | Audio preprocess workers |
| `VLLM_VIDEO_LOADER_BACKEND` | `opencv` | Video loader backend |
| `VLLM_MEDIA_CONNECTOR` | `http` | Media connector |
| `VLLM_MM_HASHER_ALGORITHM` | `blake3` | MM hasher algorithm |

### Platform-Specific (ROCm)

| Variable | Default | Impact |
|---|---|---|
| `VLLM_ROCM_SLEEP_MEM_CHUNK_SIZE` | `256` | ROCm sleep mem chunk |
| `VLLM_ROCM_USE_AITER` | `False` | Use AITER |
| `VLLM_ROCM_USE_AITER_PAGED_ATTN` | `False` | AITER paged attention |
| `VLLM_ROCM_USE_AITER_LINEAR` | `True` | AITER linear |
| `VLLM_ROCM_USE_AITER_LINEAR_HIPBMM` | `False` | AITER HIPBMM |
| `VLLM_ROCM_USE_AITER_MOE` | `True` | AITER MoE |
| `VLLM_ROCM_AITER_MOE_DISPATCH_POLICY` | `0` | AITER MoE dispatch |
| `VLLM_ROCM_USE_AITER_RMSNORM` | `True` | AITER RMSNorm |
| `VLLM_ROCM_USE_AITER_MLA` | `True` | AITER MLA |
| `VLLM_ROCM_USE_AITER_MHA` | `True` | AITER MHA |
| `VLLM_ROCM_USE_AITER_FP4_ASM_GEMM` | `False` | AITER FP4 ASM GEMM |
| `VLLM_ROCM_USE_AITER_TRITON_ROPE` | `False` | AITER Triton ROPE |
| `VLLM_ROCM_USE_AITER_FP8BMM` | `True` | AITER FP8 BMM |
| `VLLM_ROCM_USE_AITER_FP4BMM` | `True` | AITER FP4 BMM |
| `VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION` | `False` | AITER unified attention |
| `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS` | `False` | AITER fusion shared experts |
| `VLLM_ROCM_USE_AITER_TRITON_GEMM` | `True` | AITER Triton GEMM |
| `VLLM_ROCM_USE_SKINNY_GEMM` | `True` | Skinny GEMM |
| `VLLM_ROCM_FP8_PADDING` | `True` | FP8 padding |
| `VLLM_ROCM_MOE_PADDING` | `True` | MoE padding |
| `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT` | `False` | Shuffle KV cache layout |

### Usage / Telemetry

| Variable | Default | Impact |
|---|---|---|
| `VLLM_USAGE_STATS_SERVER` | `https://stats.vllm.ai` | Usage stats server |
| `VLLM_NO_USAGE_STATS` | `False` | Disable usage stats |
| `VLLM_DO_NOT_TRACK` | `False` | Do not track |
| `VLLM_USAGE_SOURCE` | `production` | Usage source |
