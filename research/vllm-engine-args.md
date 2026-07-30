# vLLM Engine Arguments

Date fetched: 2026-07-28

---

# Engine Arguments

Engine arguments control the behavior of the vLLM engine.

* For offline inference, they are part of the arguments to LLM class.
* For online serving, they are part of the arguments to `vllm serve`.

The engine argument classes, EngineArgs and AsyncEngineArgs, are a combination of the configuration classes defined in vllm.config. Therefore, if you are interested in developer documentation, we recommend looking at these configuration classes as they are the source of truth for types, defaults and docstrings.

When passing JSON CLI arguments, the following sets of arguments are equivalent:

* `--json-arg '{"key1": "value1", "key2": {"key3": "value2"}}'`
* `--json-arg.key1 value1 --json-arg.key2.key3 value2`

Additionally, list elements can be passed individually using `+`:

* `--json-arg '{"key4": ["value3", "value4", "value5"]}'`
* `--json-arg.key4+ value3 --json-arg.key4+='value4,value5'`

## EngineArgs
#### `--gdn-prefill-backend`

Possible choices: `flashinfer`, `triton`, `cutedsl`

Select GDN prefill backend.

### ModelConfig
#### `--tokenizer-mode`

Possible choices: `auto`, `deepseek_v32`, `deepseek_v4`, `hf`, `inkling`, `mistral`, `slow`

Tokenizer mode:

* "auto" will use the tokenizer from `mistral_common` for Mistral models if available, otherwise it will use the "hf" tokenizer.
* "hf" will use the fast tokenizer if available.
* "slow" will always use the slow tokenizer.
* "mistral" will always use the tokenizer from `mistral_common`.
* "deepseek\_v32" will always use the tokenizer from `deepseek_v32`.
* "deepseek\_v4" will always use the tokenizer from `deepseek_v4`.
* Other custom values can be supported via plugins.

To swap the Rust BPE backend that powers HF fast tokenizers for the fastokens implementation, set `VLLM_USE_FASTOKENS=1` instead — that override applies to any mode that loads an HF fast tokenizer (`hf`, `deepseek_v32`, `deepseek_v4`, …).

Default: `auto`

#### `--dtype`

Possible choices: `auto`, `bfloat16`, `float`, `float16`, `float32`, `half`

Data type for model weights and activations:

* "auto" will use FP16 precision for FP32 and FP16 models, and BF16 precision for BF16 models.
* "half" for FP16\. Recommended for AWQ quantization.
* "float16" is the same as "half".
* "bfloat16" for a balance between precision and range.
* "float" is shorthand for FP32 precision.
* "float32" for FP32 precision.

Default: `auto`

#### `--max-model-len`

Model context length (prompt and output). If unspecified, will be automatically derived from the model config.

When passing via `--max-model-len`, supports k/m/g/K/M/G in human-readable format. Examples:

* 1k -> 1000
* 1K -> 1024
* 25.6k -> 25,600
* \-1 or 'auto' -> Automatically choose the maximum model length that fits in GPU memory. This will use the model's maximum context length if it fits, otherwise it will find the largest length that can be accommodated.

Parse human-readable integers like '1k', '2M', etc. Including decimal values with decimal multipliers. Also accepts -1 or 'auto' as a special value for auto-detection.

`Examples:
- '1k' -> 1,000
- '1K' -> 1,024
- '25.6k' -> 25,600
- '-1' or 'auto' -> -1 (special value for auto-detection)
`

#### `--quantization`, `-q`

Method used to quantize the weights. If `None`, we first check the `quantization_config` attribute in the model config file. If that is `None`, we assume the model weights are not quantized and use `dtype` to determine the data type of the weights.

#### `--quantization-config`

User-facing quantization configuration. Carries per-layer-kind specs (linear, moe) and ignore patterns; see :class:`QuantizationConfigArgs`. Auto-populated from the matching online shorthand when `quantization` is one of the values in `ONLINE_QUANT_SHORTHAND_NAMES`.

Should either be a valid JSON string or JSON keys passed individually.

#### `--allow-deprecated-quantization`, `--no-allow-deprecated-quantization`

Whether to allow deprecated quantization methods.

Default: `False`

#### `--enforce-eager`, `--no-enforce-eager`

Whether to always use eager-mode PyTorch. If True, we will disable CUDA graph and always execute the model in eager mode. If False, we will use CUDA graph and eager execution in hybrid for maximal performance and flexibility.

Default: `False`

#### `--enable-return-routed-experts`, `--no-enable-return-routed-experts`

Whether to return routed experts.

Default: `False`

#### `--max-logprobs`

Maximum number of log probabilities to return when `logprobs` is specified in `SamplingParams`. The default value comes the default for the OpenAI Chat Completions API. -1 means no cap, i.e. all (output\_length \* vocab\_size) logprobs are allowed to be returned and it may cause OOM.

Default: `20`

#### `--logprobs-mode`

Possible choices: `processed_logits`, `processed_logprobs`, `raw_logits`, `raw_logprobs`

Indicates the content returned in the logprobs and prompt\_logprobs. Supported mode: 1) raw\_logprobs, 2) processed\_logprobs, 3) raw\_logits, 4) processed\_logits. Raw means the values before applying any logit processors, like bad words. Processed means the values after applying all processors, including temperature and top\_k/top\_p. Note: for prompt\_logprobs, processed\_ _and raw\__ yield identical results because prompt tokens do not go through sampling processors.

Default: `raw_logprobs`

#### `--use-fp64-gumbel`, `--no-use-fp64-gumbel`

Whether to use FP64 (instead of FP32) random noise for Gumbel-max and equivalent exponential-race sampling. FP64 preserves lower-tail sampling events that fp32 uniform/exponential draws can truncate, at the cost of significantly lower throughput on most GPUs.

Default: `False`

#### `--disable-sliding-window`, `--no-disable-sliding-window`

Whether to disable sliding window. If True, we will disable the sliding window functionality of the model, capping to sliding window size. If the model does not support sliding window, this argument is ignored.

Default: `False`

#### `--disable-cascade-attn`, `--no-disable-cascade-attn`

Disable cascade attention for V1\. While cascade attention does not change the mathematical correctness, disabling it could be useful for preventing potential numerical issues. This defaults to True, so users must opt in to cascade attention by setting this to False. Even when this is set to False, cascade attention will only be used when the heuristic tells that it's beneficial.

Default: `True`

#### `--skip-tokenizer-init`, `--no-skip-tokenizer-init`

Skip initialization of tokenizer and detokenizer. Expects valid `prompt_token_ids` and `None` for prompt from the input. The generated output will contain token ids.

Default: `False`

#### `--enable-prompt-embeds`, `--no-enable-prompt-embeds`

If `True`, enables passing text embeddings as inputs via the `prompt_embeds` key.

WARNING: The vLLM engine may crash if incorrect shape of embeddings is passed. Only enable this flag for trusted users!

Default: `False`

#### `--model-class-overrides`

Override the model class used for one or more architectures, mapping the architecture name to a `"module:class"` target (the same format accepted by `ModelRegistry.register_model`). This registers the target class at runtime, e.g. `{"GlmMoeDsaForCausalLM": "vllm.models.deepseek_v32.nvidia.model:DeepseekV32ForCausalLM"}`. This argument is for development and debugging purposes only.

Should either be a valid JSON string or JSON keys passed individually.

Default: `{}`

#### `--pooler-config`

Pooler config which controls the behaviour of output pooling in pooling models.

Should either be a valid JSON string or JSON keys passed individually.

#### `--generation-config`

The folder path to the generation config. Defaults to `"auto"`, the generation config will be loaded from model path. If set to `"vllm"`, no generation config is loaded, vLLM defaults will be used. If set to a folder path, the generation config will be loaded from the specified folder path. If `max_new_tokens` is specified in generation config, then it sets a server-wide limit on the number of output tokens for all requests.

Default: `auto`

#### `--override-generation-config`

Overrides or sets generation config. e.g. `{"temperature": 0.5}`. If used with `--generation-config auto`, the override parameters will be merged with the default config from the model. If used with `--generation-config vllm`, only the override parameters are used.

Should either be a valid JSON string or JSON keys passed individually.

Default: `{}`

#### `--enable-sleep-mode`, `--no-enable-sleep-mode`

Enable sleep mode for the engine (only cuda and hip platforms are supported).

Default: `False`

#### `--enable-cumem-allocator`, `--no-enable-cumem-allocator`

Enable the custom cumem allocator to leverage advanced GPU memory allocation features such as multi-node NVLink support.

Sleep mode automatically enables this allocator. Only cuda and hip platforms are supported.

Default: `False`

#### `--model-impl`

Possible choices: `auto`, `terratorch`, `transformers`, `vllm`

Which implementation of the model to use:

* "auto" will try to use the vLLM implementation, if it exists, and fall back to the Transformers implementation if no vLLM implementation is available.
* "vllm" will use the vLLM model implementation.
* "transformers" will use the Transformers model implementation.
* "terratorch" will use the TerraTorch model implementation.

Default: `auto`

#### `--override-attention-dtype`

Override dtype for attention

#### `--renderer-num-workers`

Number of worker threads in the renderer thread pool. The pool is consumed by the async renderer path (e.g. the OpenAI-compatible API server started by `vllm serve`) to parallelize tokenization, chat template rendering, and multimodal preprocessing across concurrent requests.

The offline `LLM` entrypoint uses the synchronous renderer path and processes prompts (including multimodal preprocessing) serially, so this setting has no effect there.

Default: `1`

### LoadConfig
#### `--load-format`

The format of the model weights to load.

* "auto" will try to load the weights in the safetensors format and fall back to the pytorch bin format if safetensors format is not available.
* "pt" will load the weights in the pytorch bin format.
* "safetensors" will load the weights in the safetensors format.
* "instanttensor" will load the Safetensors weights on CUDA devices using InstantTensor, which enables distributed loading with pipelined prefetching and fast direct I/O.
* "npcache" will load the weights in pytorch format and store a numpy cache to speed up the loading.
* "dummy" will initialize the weights with random values, which is mainly for profiling.
* "tensorizer" will use CoreWeave's tensorizer library for fast weight loading. See the Tensorize vLLM Model script in the Examples section for more information.
* "runai\_streamer" will load the Safetensors weights using Run:ai Model Streamer.
* "runai\_streamer\_sharded" will load weights from pre-sharded checkpoint files using Run:ai Model Streamer.
* "bitsandbytes" will load the weights using bitsandbytes quantization.
* "sharded\_state" will load weights from pre-sharded checkpoint files, supporting efficient loading of tensor-parallel models.
* "mistral" will load weights from consolidated safetensors files used by Mistral models.
* "modelexpress" will load weights using ModelExpress.
* Other custom values can be supported via plugins.

Default: `auto`

#### `--safetensors-load-strategy`

Possible choices: `eager`, `lazy`, `prefetch`, `torchao`, `None`

Specifies the loading strategy for safetensors weights.

* None (default): Uses memory-mapped (lazy) loading. When an NFS filesystem is detected and the total checkpoint size fits within 90%%%% of available RAM, prefetching is enabled automatically.
* "lazy": Weights are memory-mapped from the file. This enables on-demand loading and is highly efficient for models on local storage. Unlike the default (None), auto-prefetch on NFS is not performed.
* "eager": The entire file is read into CPU memory upfront before loading. This is recommended for models on network filesystems (e.g., Lustre, NFS) as it avoids inefficient random reads, significantly speeding up model initialization. However, it uses more CPU RAM.
* "prefetch": Checkpoint files are read into the OS page cache before workers load them, speeding up the model loading phase. Useful on network or high-latency storage.
* "torchao": Weights are loaded in upfront and then reconstructed into torchao tensor subclasses. This is used when the checkpoint was quantized using torchao and saved using safetensors. Needs `torchao >= 0.14.0`.

#### `--safetensors-prefetch-num-threads`

Number of worker threads used to prefetch safetensors checkpoint files into the OS page cache when safetensors prefetching is enabled.

Default: `8`

#### `--safetensors-prefetch-block-size`

Read size in bytes for each safetensors checkpoint file prefetch.

Parse human-readable integers like '1k', '2M', etc. Including decimal values with decimal multipliers.

`Examples:
- '1k' -> 1,000
- '1K' -> 1,024
- '25.6k' -> 25,600
`

Default: `16777216`

#### `--ignore-patterns`

The list of patterns to ignore when loading the model. Default to "original/\*_/_" to avoid repeated loading of llama's checkpoints.

Default: `['original/**/*']`

#### `--pt-load-map-location`

The map location for loading pytorch checkpoint, to support loading checkpoints can only be loaded on certain devices like "cuda", this is equivalent to `{"": "cuda"}`. Another supported format is mapping from different devices like from GPU 1 to GPU 0: `{"cuda:1": "cuda:0"}`. Note that when passed from command line, the strings in dictionary need to be double quoted for json parsing. For more details, see the original doc for `map_location` parameter in torch.load parameter.

Default: `cpu`

### AttentionConfig
#### `--attention-backend`

Attention backend to use. Use "auto" or None for automatic selection.

### MambaConfig
#### `--mamba-backend`

Mamba SSU backend to use.

Default: `MambaBackendEnum.TRITON`

#### `--enable-mamba-cache-stochastic-rounding`, `--no-enable-mamba-cache-stochastic-rounding`

Enable stochastic rounding when writing SSM state to fp16 cache. Uses random bits to unbias the rounding error, which can improve numerical stability for long sequences.

Default: `False`

#### `--mamba-cache-philox-rounds`

Number of Philox PRNG rounds for stochastic rounding random number generation. 0 uses the Triton default. Higher values improve randomness quality at the cost of compute.

Default: `0`

### StructuredOutputsConfig
#### `--reasoning-parser`

Select the reasoning parser depending on the model that you're using. This is used to parse the reasoning content into OpenAI API format.

Default: `""`

### ParallelConfig
#### `--distributed-executor-backend`

Possible choices: `external_launcher`, `mp`, `ray`, `uni`

Backend to use for distributed model workers, either "ray" or "mp" (multiprocessing). If the product of pipeline\_parallel\_size and tensor\_parallel\_size is less than or equal to the number of GPUs available, "mp" will be used to keep processing on a single host. Otherwise, an error will be raised. To use "mp" you must also set nnodes, and to use "ray" you must manually set distributed\_executor\_backend to "ray".

Note: TPU platform only supports Ray for distributed inference.

#### `--pipeline-parallel-size`, `-pp`

Number of pipeline parallel groups.

Default: `1`

#### `--numa-bind`, `--no-numa-bind`

Enable NUMA binding for GPU worker subprocesses.

By default, workers are pinned to their GPU's NUMA-local CPUs and memory; on PCT-capable Xeons they also auto-bind to the SKU's PCT priority cores.

Default: `False`

#### `--numa-bind-nodes`

NUMA node to bind each GPU worker to.

Specify one NUMA node per visible GPU, for example `[0, 0, 1, 1]` for a 4-GPU system with GPUs 0-1 on NUMA node 0 and GPUs 2-3 on NUMA node 1\. If unset and `numa_bind=True`, vLLM auto-detects the GPU-to-NUMA topology. The values are passed to `numactl --membind` and `--cpunodebind`, so they must be valid `numactl` NUMA node indices.

#### `--numa-bind-cpus`

Optional CPU lists to bind each GPU worker to.

Specify one CPU list per visible GPU, for example `["0-3", "4-7", "8-11", "12-15"]`. When set, vLLM uses `numactl --physcpubind` instead of `--cpunodebind`. This is useful for custom policies such as binding to PCT or other high-frequency cores. Each entry must use `numactl --physcpubind` CPU-list syntax, for example `"0-3"` or `"0,2,4-7"`.

#### `--device-ids`

Comma-separated physical GPU device IDs or UUIDs to use (e.g. --device-ids "2,3,5,7"). Avoids setting CUDA\_VISIBLE\_DEVICES, preserving full GPU topology visibility for GPU-NIC affinity and DeepGEMM. Note: has no effect with Ray executors; use Ray placement groups for GPU selection instead.

#### `--tensor-parallel-size`, `-tp`

Number of tensor parallel groups.

Default: `1`

#### `--decode-context-parallel-size`, `-dcp`

Number of ranks that shard the decode KV cache. DCP does not expand the process world size. Without PCP, DCP reuses TP ranks. With PCP, DCP either spans the PCP axis or the full TP x PCP block.

Default: `1`

#### `--dcp-comm-backend`

Possible choices: `a2a`, `ag_rs`

Communication backend for Decode Context Parallel (DCP). - "ag\_rs": AllGather + ReduceScatter (default, existing behavior) - "a2a": All-to-All exchange of partial outputs + LSE, then combine with Triton kernel. Reduces NCCL calls from 3 to 2 per layer for MLA models.

Default: `ag_rs`

#### `--cp-kv-cache-interleave-size`

Interleave size of kv\_cache storage while using DCP. Store interleave\_size tokens on dcp\_rank i, then store next interleave\_size tokens on dcp\_rank i+1\. Interleave\_size=1: token-level alignment, where token `i` is stored on dcp\_rank `i %% dcp_world_size`. Interleave\_size=block\_size: block-level alignment, where tokens are first populated to the preceding ranks. Tokens are then stored in (rank i+1, block j) only after (rank i, block j) is fully occupied. Block\_size should be greater than or equal to cp\_kv\_cache\_interleave\_size. Block\_size should be divisible by cp\_kv\_cache\_interleave\_size.

Default: `1`

#### `--prefill-context-parallel-size`, `-pcp`

Number of ranks that split prefill sequence computation. PCP expands the process world size but does not increase the KV-cache shard count.

Default: `1`

#### `--data-parallel-size`, `-dp`

Number of data parallel groups. MoE layers will be sharded according to the product of the tensor, prefill-context, and data parallel sizes.

Default: `1`

#### `--data-parallel-backend`, `-dpb`

Backend for data parallel, either "mp" or "ray".

Default: `mp`

#### `--data-parallel-hybrid-lb`, `--no-data-parallel-hybrid-lb`, `-dph`

Whether to use "hybrid" DP LB mode. Applies only to online serving and when data\_parallel\_size > 0\. Enables running an AsyncLLM and API server on a "per-node" basis where vLLM load balances between local data parallel ranks, but an external LB balances between vLLM nodes/replicas. Set explicitly in conjunction with --data-parallel-start-rank.

Default: `False`

#### `--data-parallel-external-lb`, `--no-data-parallel-external-lb`, `-dpe`

Whether to use "external" DP LB mode. Applies only to online serving and when data\_parallel\_size > 0\. This is useful for a "one-pod-per-rank" wide-EP setup in Kubernetes. Supported only for MoE deployments; non-MoE models should use independent vLLM instances without --data-parallel-\* arguments. Set implicitly when --data-parallel-rank is provided explicitly to vllm serve.

Default: `False`

#### `--data-parallel-multi-port-external-lb`, `-dpm`

Run a node-local supervisor that launches one external-LB API server per local data parallel rank and exposes aggregated health on a supervisor port.

Default: `False`

#### `--enable-expert-parallel`, `--no-enable-expert-parallel`, `-ep`

Use expert parallelism instead of tensor parallelism for MoE layers.

Default: `False`

#### `--enable-ep-weight-filter`, `--no-enable-ep-weight-filter`

Skip non-local expert weights during model loading when expert parallelism is active. Each rank only reads its own expert shard from disk, which can drastically reduce storage I/O for MoE models with per-expert weight tensors (e.g. DeepSeek, Mixtral, Kimi-K2.5). Has no effect on 3D fused-expert checkpoints (e.g. GPT-OSS) or non-MoE models.

Default: `False`

#### `--all2all-backend`

Possible choices: `allgather_reducescatter`, `deepep_high_throughput`, `deepep_low_latency`, `deepep_v2`, `flashinfer_all2allv`, `flashinfer_nvlink_one_sided`, `flashinfer_nvlink_two_sided`, `mori_high_throughput`, `mori_low_latency`, `naive`, `nixl_ep`, `pplx`

All2All backend for MoE expert parallel communication. Available options:

* "allgather\_reducescatter": All2all based on allgather and reducescatter
* "deepep\_high\_throughput": Use deepep high-throughput kernels
* "deepep\_low\_latency": Use deepep low-latency kernels
* "mori\_high\_throughput": MoRI EP with InterNodeV1 for multi-node
* "mori\_low\_latency": MoRI EP with InterNodeV1LL for multi-node
* "nixl\_ep": Use nixl-ep kernels
* "flashinfer\_nvlink\_two\_sided": Use flashinfer two-sided kernels for mnnvl
* "flashinfer\_nvlink\_one\_sided": Use flashinfer high-throughput a2a kernels

Default: `allgather_reducescatter`

#### `--enable-dbo`, `--no-enable-dbo`

Enable dual batch overlap for the model executor.

Default: `False`

#### `--ubatch-size`

Number of ubatch size.

Default: `0`

#### `--enable-elastic-ep`, `--no-enable-elastic-ep`

Enable elastic expert parallelism with stateless NCCL groups for DP/EP.

Default: `False`

#### `--dbo-decode-token-threshold`

The threshold for dual batch overlap for batches only containing decodes. If the number of tokens in the request is greater than this threshold, microbatching will be used. Otherwise, the request will be processed in a single batch.

Default: `32`

#### `--dbo-prefill-token-threshold`

The threshold for dual batch overlap for batches that contain one or more prefills. If the number of tokens in the request is greater than this threshold, microbatching will be used. Otherwise, the request will be processed in a single batch.

Default: `512`

#### `--disable-nccl-for-dp-synchronization`, `--no-disable-nccl-for-dp-synchronization`

Forces the dp synchronization logic in vllm/v1/worker/dp\_utils.py to use Gloo instead of NCCL for its all reduce.

Defaults to True when async scheduling is enabled, False otherwise.

#### `--enable-eplb`, `--no-enable-eplb`

Enable expert parallelism load balancing for MoE layers.

Default: `False`

#### `--eplb-config`

Expert parallelism configuration.

Should either be a valid JSON string or JSON keys passed individually.

Default: `EPLBConfig(window_size=1000, step_interval=3000, num_redundant_experts=0, log_balancedness=False, log_balancedness_interval=1, use_async=True, policy='default', communicator=None)`

#### `--expert-placement-strategy`

Possible choices: `linear`, `round_robin`

The expert placement strategy for MoE layers:

* "linear": Experts are placed in a contiguous manner. For example, with 4 experts and 2 ranks, rank 0 will have experts \[0, 1\] and rank 1 will have experts \[2, 3\].
* "round\_robin": Experts are placed in a round-robin manner. For example, with 4 experts and 2 ranks, rank 0 will have experts \[0, 2\] and rank 1 will have experts \[1, 3\]. This strategy can help improve load balancing for grouped expert models with no redundant experts.

Default: `linear`

#### `--max-parallel-loading-workers`

Maximum number of parallel loading workers when loading model sequentially in multiple batches. To avoid RAM OOM when using tensor parallel and large models.

#### `--disable-custom-all-reduce`, `--no-disable-custom-all-reduce`

Disable the custom all-reduce kernel and fall back to NCCL.

Default: `False`

#### `--worker-cls`

The full name of the worker class to use. If "auto", the worker class will be determined based on the platform.

Default: `auto`

### CacheConfig
#### `--block-size`

Size of a contiguous cache block in number of tokens. Accepts None (meaning "use default"). After construction, always int.

#### `--gpu-memory-utilization`

The fraction of GPU memory to be used for the model executor, which can range from 0 to 1\. For example, a value of 0.5 would imply 50%% GPU memory utilization. If unspecified, will use the default value of 0.92\. This is a per-instance limit, and only applies to the current vLLM instance. It does not matter if you have another vLLM instance running on the same GPU. For example, if you have two vLLM instances running on the same GPU, you can set the GPU memory utilization to 0.5 for each instance.

Default: `0.92`

#### `--kv-cache-memory-bytes`

Size of KV Cache per GPU in bytes. By default, this is set to None and vllm can automatically infer the kv cache size based on gpu\_memory\_utilization. However, users may want to manually specify the kv cache memory size. kv\_cache\_memory\_bytes allows more fine-grain control of how much memory gets used when compared with using gpu\_memory\_utilization. Note that kv\_cache\_memory\_bytes (when not-None) ignores gpu\_memory\_utilization

Parse human-readable integers like '1k', '2M', etc. Including decimal values with decimal multipliers.

`Examples:
- '1k' -> 1,000
- '1K' -> 1,024
- '25.6k' -> 25,600
`

#### `--kv-cache-dtype`

Possible choices: `auto`, `bfloat16`, `float16`, `fp8`, `fp8_ds_mla`, `fp8_e4m3`, `fp8_e5m2`, `fp8_inc`, `fp8_per_token_head`, `int4_per_token_head`, `int8_per_token_head`, `nvfp4`, `turboquant_3bit_nc`, `turboquant_4bit_nc`, `turboquant_k3v4_nc`, `turboquant_k8v4`

Data type for kv cache storage. If "auto", will use model data type. CUDA 11.8+ supports fp8 (=fp8\_e4m3) and fp8\_e5m2\. ROCm (AMD GPU) supports fp8 (=fp8\_e4m3). Intel Gaudi (HPU) supports fp8 (using fp8\_inc). Some models (namely DeepSeekV3.2) default to fp8, set to bfloat16 to use bfloat16 instead, this is an invalid option for models that do not default to fp8.

Default: `auto`

#### `--num-gpu-blocks-override`

Number of GPU blocks to use. This overrides the profiled `num_gpu_blocks` if specified. Does nothing if `None`. Used for testing preemption.

#### `--enable-prefix-caching`, `--no-enable-prefix-caching`

Whether to enable prefix caching.

#### `--prefix-caching-hash-algo`

Possible choices: `sha256`, `sha256_cbor`, `xxhash`, `xxhash_cbor`

Set the hash algorithm for prefix caching:

* "sha256" uses Pickle for object serialization before hashing. This is the current default, as SHA256 is the most secure choice to avoid potential hash collisions.
* "sha256\_cbor" provides a reproducible, cross-language compatible hash. It serializes objects using canonical CBOR and hashes them with SHA-256.
* "xxhash" uses Pickle serialization with xxHash (128-bit) for faster, non-cryptographic hashing. Requires the optional `xxhash` package. IMPORTANT: Use of a hashing algorithm that is not considered cryptographically secure theoretically increases the risk of hash collisions, which can cause undefined behavior or even leak private information in multi-tenant environments. Even if collisions are still very unlikely, it is important to consider your security risk tolerance against the performance benefits before turning this on.
* "xxhash\_cbor" combines canonical CBOR serialization with xxHash for reproducible hashing. Requires the optional `xxhash` package.

Default: `sha256`

#### `--calculate-kv-scales`, `--no-calculate-kv-scales`

Deprecated: This option is deprecated and will be removed in v0.19\. It enables dynamic calculation of `k_scale` and `v_scale` when kv\_cache\_dtype is fp8\. If `False`, the scales will be loaded from the model checkpoint if available. Otherwise, the scales will default to 1.0.

Default: `False`

#### `--kv-cache-dtype-skip-layers`

Layer patterns to skip KV cache quantization. Accepts layer indices (e.g., '0', '2', '4') or attention type names (e.g., 'sliding\_window').

Default: `[]`

#### `--kv-sharing-fast-prefill`, `--no-kv-sharing-fast-prefill`

In some KV sharing setups, e.g. YOCO (https://arxiv.org/abs/2405.05254), some layers can skip tokens corresponding to prefill. This flag enables attention metadata for eligible layers to be overridden with metadata necessary for implementing this optimization in some models (e.g. Gemma3n) NOTE: KV cache sharing is not supported for MRv2 (v2 model runner).

Default: `False`

#### `--mamba-cache-dtype`

Possible choices: `auto`, `bfloat16`, `float16`, `float32`

The data type to use for the Mamba cache (both the conv as well as the ssm state). If set to 'auto', the data type will be inferred from the model config.

Default: `auto`

#### `--mamba-ssm-cache-dtype`

Possible choices: `auto`, `bfloat16`, `float16`, `float32`

The data type to use for the Mamba cache (ssm state only, conv state will still be controlled by mamba\_cache\_dtype). If set to 'auto', the data type for the ssm state will be determined by mamba\_cache\_dtype.

Default: `auto`

#### `--mamba-block-size`

Size of a contiguous cache block in number of tokens for mamba cache. Can be set only when prefix caching is enabled. Value must be a multiple of 8 to align with causal\_conv1d kernel.

#### `--prefix-match-unit`

The finest token boundary (in tokens) a prefix-cache hit can land on.

Prefix-cache keys are computed every `prefix_match_unit` tokens. It can be set finer than the physical KV cache block sizes (e.g. 32 vs a 1024-token hybrid-model block) as long as every KV cache group's `block_size` is divisible by it, enabling cache hits at boundaries inside a physical block. It controls matching granularity only, not how often states are stored.

This equals to the `hash_block_size` used throughout the KV cache code.

#### `--mamba-cache-mode`

Possible choices: `align`, `all`, `none`

The cache strategy for Mamba layers. - "none": set when prefix caching is disabled. - "all": cache the mamba state of all tokens at position i \* block\_size. This is the default behavior (for models that support it) when prefix caching is enabled. - "align": only cache the mamba state of the last token of each scheduler step and when the token is at position i \* block\_size.

Default: `none`

#### `--kv-offloading-size`

Size of the KV cache offloading buffer in GiB. When TP > 1, this is the total buffer size summed across all TP ranks. By default, this is set to None, which means no KV offloading is enabled. When set, vLLM will enable KV cache offloading to CPU using the kv\_offloading\_backend.

#### `--kv-offloading-backend`

Possible choices: `lmcache`, `native`

The backend to use for KV cache offloading. Supported backends include 'native' (vLLM native CPU offloading), 'lmcache'. KV offloading is only activated when kv\_offloading\_size is set.

Default: `native`

### OffloadConfig
#### `--offload-backend`

Possible choices: `auto`, `prefetch`, `uva`

The backend for weight offloading. Options: - "auto": Selects based on which sub-config has non-default values (prefetch if offload\_group\_size > 0, uva if cpu\_offload\_gb > 0). - "uva": UVA (Unified Virtual Addressing) zero-copy offloading. - "prefetch": Async prefetch with group-based layer offloading.

Default: `auto`

#### `--cpu-offload-gb`

The space in GiB to offload to CPU, per GPU. Default is 0, which means no offloading. Intuitively, this argument can be seen as a virtual way to increase the GPU memory size. For example, if you have one 24 GB GPU and set this to 10, virtually you can think of it as a 34 GB GPU. Then you can load a 13B model with BF16 weight, which requires at least 26GB GPU memory. Note that this requires fast CPU-GPU interconnect, as part of the model is loaded from CPU memory to GPU memory on the fly in each model forward pass. This uses UVA (Unified Virtual Addressing) for zero-copy access.

Default: `0`

#### `--cpu-offload-params`

The set of parameter name segments to target for CPU offloading. Unmatched parameters are not offloaded. If this set is empty, parameters are offloaded non-selectively until the memory limit defined by `cpu_offload_gb` is reached. Examples: - For parameter name "mlp.experts.w2\_weight": - "experts" or "experts.w2\_weight" will match. - "expert" or "w2" will NOT match (must be exact segments). This allows distinguishing parameters like "w2\_weight" and "w2\_weight\_scale".

Default: `set()`

#### `--offload-group-size`

Group every N layers together. Offload last `offload_num_in_group` layers of each group. Default is 0 (disabled). Example: group\_size=8, num\_in\_group=2 offloads layers 6,7,14,15,22,23,... Unlike cpu\_offload\_gb, this uses explicit async prefetching to hide transfer latency.

Default: `0`

#### `--offload-num-in-group`

Number of layers to offload per group. Must be <= offload\_group\_size. Default is 1.

Default: `1`

#### `--offload-prefetch-step`

Number of layers to prefetch ahead. Higher values hide more latency but use more GPU memory. Default is 1.

Default: `1`

#### `--offload-params`

The set of parameter name segments to target for prefetch offloading. Unmatched parameters are not offloaded. If this set is empty, ALL parameters of each offloaded layer are offloaded. Uses segment matching: "w13\_weight" matches "mlp.experts.w13\_weight" but not "mlp.experts.w13\_weight\_scale".

Default: `set()`

### MultiModalConfig
#### `--language-model-only`, `--no-language-model-only`

If True, disables all multimodal inputs by setting all modality limits to 0\. Equivalent to setting `--limit-mm-per-prompt` to 0 for every modality.

Default: `False`

#### `--limit-mm-per-prompt`

The maximum number of input items and options allowed per prompt for each modality.

Defaults to 999 for each modality.

Legacy format (count only):

Configurable format (with options): {"video": {"count": 1, "num\_frames": 32, "width": 512, "height": 512}, "image": {"count": 5, "width": 512, "height": 512}}

Mixed format (combining both): {"image": 16, "video": {"count": 1, "num\_frames": 32, "width": 512, "height": 512}}

Should either be a valid JSON string or JSON keys passed individually.

Default: `{}`

#### `--enable-mm-embeds`, `--no-enable-mm-embeds`

If `True`, enables passing multimodal embeddings: for `LLM` class, this refers to tensor inputs under `multi_modal_data`; for the OpenAI-compatible server, this refers to chat messages with content `"type": "*_embeds"`.

When enabled with `--limit-mm-per-prompt` set to 0 for a modality, precomputed embeddings skip count validation for that modality, saving memory by not loading encoder modules while still enabling embeddings as an input. Limits greater than 0 still apply to embeddings.

WARNING: The vLLM engine may crash if incorrect shape of embeddings is passed. Only enable this flag for trusted users!

Default: `False`

#### `--media-io-kwargs`

Additional args passed to process media inputs, keyed by modalities. For example, to set num\_frames for video, set `--media-io-kwargs '{"video": {"num_frames": 40} }'`

Should either be a valid JSON string or JSON keys passed individually.

Default: `{}`

#### `--mm-processor-kwargs`

Arguments to be forwarded to the model's processor for multi-modal data, e.g., image processor. Overrides for the multi-modal processor obtained from `transformers.AutoProcessor.from_pretrained`.

The available overrides depend on the model that is being run.

For example, for Phi-3-Vision: `{"num_crops": 4}`.

Should either be a valid JSON string or JSON keys passed individually.

#### `--mm-processor-cache-gb`

The size (in GiB) of the multi-modal processor cache, which is used to avoid re-processing past multi-modal inputs.

This cache is duplicated for each API process and engine core process, resulting in a total memory usage of `mm_processor_cache_gb * (api_server_count + data_parallel_size)`.

Set to `0` to disable this cache completely (not recommended).

Default: `4`

#### `--mm-processor-cache-type`

Possible choices: `lru`, `shm`

Type of cache to use for the multi-modal preprocessor/mapper. If `shm`, use shared memory FIFO cache. If `lru`, use mirrored LRU cache.

Default: `lru`

#### `--mm-shm-cache-max-object-size-mb`

Size limit (in MiB) for each object stored in the multi-modal processor shared memory cache. Only effective when `mm_processor_cache_type` is `"shm"`.

Default: `128`

#### `--mm-encoder-only`, `--no-mm-encoder-only`

When enabled, skips the language component of the model.

This is usually only valid in disaggregated Encoder process.

Default: `False`

#### `--mm-encoder-tp-mode`

Possible choices: `data`, `weights`

Indicates how to optimize multi-modal encoder inference using tensor parallelism (TP).

* `"weights"`: Within the same vLLM engine, split the weights of each layer across TP ranks. (default TP behavior)
* `"data"`: Within the same vLLM engine, split the batched input data across TP ranks to process the data in parallel, while hosting the full weights on each TP rank. This batch-level DP is not to be confused with API request-level DP (which is controlled by `--data-parallel-size`). This is only supported on a per-model basis and falls back to `"weights"` if the encoder does not support DP.

Default: `weights`

#### `--mm-encoder-attn-backend`

Optional override for the multi-modal encoder attention backend when using vision transformers. Accepts any value from `vllm.v1.attention.backends.registry.AttentionBackendEnum` (e.g. `FLASH_ATTN`).

#### `--mm-encoder-attn-dtype`

Possible choices: `fp8`, `None`

Optional dtype override for ViT encoder attention. Set to `"fp8"` to enable FP8 quantization via the FlashInfer cuDNN backend. When set to `"fp8"` without a scale file, dynamic scaling is used automatically. See docs/features/quantization/fp8\_vit\_attn.md for details.

#### `--mm-encoder-fp8-scale-path`

Path to a JSON file containing per-layer FP8 Q/K/V scales for ViT encoder attention. When provided (with `mm_encoder_attn_dtype="fp8"`), static scaling is used. When omitted, dynamic scaling is used.

#### `--mm-encoder-fp8-scale-save-path`

When set with dynamic FP8 scaling (`mm_encoder_attn_dtype="fp8"` and no `mm_encoder_fp8_scale_path`), saves the calibrated scales to this file after the amax history buffer is full. The saved file can then be used as `mm_encoder_fp8_scale_path` in subsequent runs.

#### `--mm-encoder-fp8-scale-save-margin`

Safety margin multiplied onto scales when auto-saving. A value > 1 leaves headroom so that inputs with larger activations than the calibration set do not overflow FP8 range. Default 1.5.

Default: `1.5`

#### `--interleave-mm-strings`, `--no-interleave-mm-strings`

Enable fully interleaved support for multimodal prompts, while using --chat-template-content-format=string.

Default: `False`

#### `--skip-mm-profiling`, `--no-skip-mm-profiling`

When enabled, skips multimodal memory profiling and only profiles with language backbone model during engine initialization.

This reduces engine startup time but shifts the responsibility to users for estimating the peak memory usage of the activation of multimodal encoder and embedding cache.

Default: `False`

#### `--video-pruning-rate`

Sets pruning rate for video pruning via Efficient Video Sampling. Value sits in range \[0;1) and determines fraction of media tokens from each video to be pruned.

#### `--mm-tensor-ipc`

Possible choices: `direct_rpc`, `torch_shm`

IPC (inter-process communication) method for multimodal tensors. - "direct\_rpc": Use msgspec serialization via RPC - "torch\_shm": Use torch.multiprocessing shared memory for zero-copy IPC Defaults to "direct\_rpc".

Default: `direct_rpc`

#### `--mm-ipc-gpu-memory-gb`

Amount of GPU memory (in GiB) sequestered on the engine's device for GPU-side multimodal work in the API-server (frontend) process, such as hardware video decoding.

This budget is carved out of the engine's KV-cache memory so the headroom physically exists, and frontend GPU decode paths acquire from a blocking byte-counting semaphore of this size before allocating on the device.

Set to `0` (default) to disable frontend GPU multimodal memory gating.

Default: `0`

### LoRAConfig
#### `--enable-lora`, `--no-enable-lora`

If True, enable handling of LoRA adapters.

#### `--max-loras`

Max number of LoRAs in a single batch.

Default: `1`

#### `--max-lora-rank`

Possible choices: `1`, `8`, `16`, `32`, `64`, `128`, `256`, `320`, `512`

Max LoRA rank.

Default: `16`

#### `--lora-dtype`

Data type for LoRA. If auto, will default to base model dtype.

Default: `auto`

#### `--enable-tower-connector-lora`, `--no-enable-tower-connector-lora`

If `True`, LoRA support for the tower (vision encoder) and connector of multimodal models will be enabled. This is an experimental feature and currently only supports some MM models such as the Qwen VL series. The default is False.

Default: `False`

#### `--max-cpu-loras`

Maximum number of LoRAs to store in CPU memory. Must be >= than `max_loras`.

#### `--fully-sharded-loras`, `--no-fully-sharded-loras`

By default, only half of the LoRA computation is sharded with tensor parallelism. Enabling this will use the fully sharded layers. At high sequence length, max rank or tensor parallel size, this is likely faster.

Default: `False`

#### `--lora-target-modules`

Restrict LoRA to specific module suffixes (e.g., \["o\_proj", "qkv\_proj"\]). If None, all supported LoRA modules are used. This allows deployment-time control over which modules have LoRA applied, useful for performance tuning.

#### `--default-mm-loras`

Dictionary mapping specific modalities to LoRA model paths; this field is only applicable to multimodal models and should be leveraged when a model always expects a LoRA to be active when a given modality is present. Note that currently, if a request provides multiple additional modalities, each of which have their own LoRA, we do NOT apply default\_mm\_loras because we currently only support one lora adapter per prompt. When run in offline mode, the lora IDs for n modalities will be automatically assigned to 1-n with the names of the modalities in alphabetic order.

Should either be a valid JSON string or JSON keys passed individually.

#### `--specialize-active-lora`, `--no-specialize-active-lora`

Whether to construct lora kernel grid by the number of active LoRA adapters. When set to True, separate cuda graphs will be captured for different counts of active LoRAs (powers of 2 up to max\_loras), which can improve performance for variable LoRA usage patterns at the cost of increased startup time and memory usage. Only takes effect when cudagraph\_specialize\_lora is True.

Default: `False`

#### `--enable-mixed-moe-lora-format`, `--no-enable-mixed-moe-lora-format`

If True, force the engine to use the universal 2D MoE LoRA wrapper (`FusedMoEWithLoRA`) regardless of the model's `is_3d_moe_weight` flag, so that 2D-format and 3D-format MoE LoRA adapters can be served in the same deployment. Only meaningful for MoE models; ignored otherwise. Default False keeps the existing model-driven behavior.

Default: `False`

#### `--enable-moe-shared-loras`, `--no-enable-moe-shared-loras`

If True, load MoE expert adapters in the "shared-outer" layout, where the gate/up (`w1`/`w3`) lora\_A and the down (`w2`) lora\_B are shared across all experts (stored once with expert-dim 1) instead of per-expert. The shared factors are broadcast to the expert count at kernel time. Only meaningful for MoE models whose adapters use this layout; ignored otherwise.

Default: `False`

### SchedulerConfig
#### `--max-num-batched-tokens`

Maximum number of tokens that can be processed in a single iteration.

The default value here is mainly for convenience when testing. In real usage, this should be set in `EngineArgs.create_engine_config`.

Parse human-readable integers like '1k', '2M', etc. Including decimal values with decimal multipliers.

`Examples:
- '1k' -> 1,000
- '1K' -> 1,024
- '25.6k' -> 25,600
`

#### `--max-num-scheduled-tokens`

Maximum number of tokens that the scheduler may issue in a single iteration.

This is usually equal to max\_num\_batched\_tokens, but can be smaller in cases when the model might append tokens into the batch (such as speculative decoding). Defaults to max\_num\_batched\_tokens.

Parse human-readable integers like '1k', '2M', etc. Including decimal values with decimal multipliers.

`Examples:
- '1k' -> 1,000
- '1K' -> 1,024
- '25.6k' -> 25,600
`

#### `--max-num-seqs`

Maximum number of sequences to be processed in a single iteration.

The default value here is mainly for convenience when testing. In real usage, this should be set in `EngineArgs.create_engine_config`.

#### `--max-num-partial-prefills`

For chunked prefill, the maximum number of sequences that can be partially prefilled concurrently.

Default: `1`

#### `--max-long-partial-prefills`

For chunked prefill, the maximum number of prompts longer than long\_prefill\_token\_threshold that will be prefilled concurrently. Setting this less than max\_num\_partial\_prefills will allow shorter prompts to jump the queue in front of longer prompts in some cases, improving latency.

Default: `1`

#### `--long-prefill-token-threshold`

For chunked prefill, a request is considered long if the prompt is longer than this number of tokens. 0 disables the cap (default).

Default: `0`

#### `--scheduling-policy`

Possible choices: `fcfs`, `priority`

The scheduling policy to use:

* "fcfs" means first come first served, i.e. requests are handled in order of arrival.
* "priority" means requests are handled based on given priority (lower value means earlier handling) and time of arrival deciding any ties).

Default: `fcfs`

#### `--enable-chunked-prefill`, `--no-enable-chunked-prefill`

If True, prefill requests can be chunked based on the remaining `max_num_batched_tokens`.

The default value here is mainly for convenience when testing. In real usage, this should be set in `EngineArgs.create_engine_config`.

#### `--disable-chunked-mm-input`, `--no-disable-chunked-mm-input`

If set to true and chunked prefill is enabled, we do not want to partially schedule a multimodal item. Only used in V1 This ensures that if a request has a mixed prompt (like text tokens TTTT followed by image tokens IIIIIIIIII) where only some image tokens can be scheduled (like TTTTIIIII, leaving IIIII), it will be scheduled as TTTT in one step and IIIIIIIIII in the next.

Default: `False`

#### `--scheduler-reserve-full-isl`, `--no-scheduler-reserve-full-isl`

If True, the scheduler checks whether the full input sequence length fits in the KV cache before admitting a new request, rather than only checking the first chunk. Prevents over-admission and KV cache thrashing with chunked prefill.

Default: `True`

#### `--watermark`

Fraction of total KV cache blocks to keep free (the watermark) when admitting waiting or preempted requests into the running queue. This headroom helps avoid frequent KV cache eviction and the resulting repeated preemption of requests when GPU memory is scarce. Must be in the range \[0.0, 1.0); 0.0 (the default) disables the watermark.

Default: `0.0`

#### `--prefill-schedule-interval`

For data-parallel deployments, only admit new prefill requests once every N engine steps, aligned across DP ranks, to better balance per-step forward-pass times.

Default: `1`

#### `--disable-hybrid-kv-cache-manager`, `--no-disable-hybrid-kv-cache-manager`

If set to True, KV cache manager will allocate the same size of KV cache for all attention layers even if there are multiple type of attention layers like full attention and sliding window attention. If set to None, the default value will be determined based on the environment and starting configuration.

#### `--async-scheduling`, `--no-async-scheduling`

If set to False, disable async scheduling. Async scheduling helps to avoid gaps in GPU utilization, leading to better latency and throughput.

#### `--stream-interval`

The interval (or buffer size) for streaming in terms of token length. A smaller value (1) makes streaming smoother by sending each token immediately, while a larger value (e.g., 10) reduces host overhead and may increase throughput by batching multiple tokens before sending.

Default: `1`

### CompilationConfig
#### `--cudagraph-capture-sizes`

Sizes to capture cudagraph. - None (default): capture sizes are inferred from vllm config. - list\[int\]: capture sizes are specified as given.

#### `--max-cudagraph-capture-size`

The maximum cudagraph capture size.

If cudagraph\_capture\_sizes is specified, this will be set to the largest size in that list (or checked for consistency if specified). If cudagraph\_capture\_sizes is not specified, the list of sizes is generated automatically following the pattern:

`[1, 2, 4] + list(range(8, 256, 8)) + list(
range(256, max_cudagraph_capture_size + 1, 16))
`

If not specified, max\_cudagraph\_capture\_size is set to min(max\_num\_seqs\*2, 512) by default. This voids OOM in tight memory scenarios with small max\_num\_seqs, and prevents capture of many large graphs (>512) that would greatly increase startup time with limited performance benefit.

### KernelConfig
#### `--ir-op-priority`

vLLM IR op priority for dispatching/lowering during the forward pass. Platform defaults appended automatically during VllmConfig.**post\_init**.

Should either be a valid JSON string or JSON keys passed individually.

Default: `IrOpPriorityConfig(rms_norm=[], fused_add_rms_norm=[])`

#### `--enable-flashinfer-autotune`, `--no-enable-flashinfer-autotune`

If True, run FlashInfer autotuning during kernel warmup.

#### `--enable-bf16x3-router-gemm`, `--no-enable-bf16x3-router-gemm`

If True, use the experimental SM100 BF16x3 CuteDSL router GEMM.

Default: `False`

#### `--moe-backend`

Possible choices: `aiter`, `auto`, `cutlass`, `deep_gemm`, `deep_gemm_mega_moe`, `emulation`, `flashinfer_b12x`, `flashinfer_cutedsl`, `flashinfer_cutlass`, `flashinfer_trtllm`, `flydsl`, `hpc`, `humming`, `marlin`, `triton`, `triton_unfused`

Backend for MoE expert computation kernels. Available options:

* "auto": Automatically select the best backend based on model and hardware
* "triton": Use Triton-based fused MoE kernels
* "deep\_gemm": Use DeepGEMM kernels (FP8 block-quantized only)
* "deep\_gemm\_mega\_moe": Use DeepGEMM mega MoE kernels
* "cutlass": Use vLLM CUTLASS kernels
* "flashinfer\_trtllm": Use FlashInfer with TRTLLM-GEN kernels
* "flashinfer\_cutlass": Use FlashInfer with CUTLASS kernels
* "flashinfer\_cutedsl": Use FlashInfer with CuteDSL kernels (FP4 only)
* "flashinfer\_b12x": Use FlashInfer CuteDSL fused MoE for SM12x (RTX Pro 6000 / DGX Spark)
* "marlin": Use Marlin kernels (weight-only quantization)
* "humming": Use Humming Mixed Precision kernels
* "triton\_unfused": Use Triton unfused MoE kernels
* "aiter": Use AMD AITer kernels (ROCm only)
* "flydsl": Use AMD FlyDSL kernels (ROCm only)
* "hpc": Use HPC kernels (FP8 and Hopper only)
* "emulation": use BF16/FP16 GEMM, dequantizing weights and running QDQ on activations.

Default: `auto`

#### `--linear-backend`

Possible choices: `aiter`, `auto`, `conch`, `cutlass`, `deep_gemm`, `emulation`, `exllama`, `fbgemm`, `flashinfer_b12x`, `flashinfer_cudnn`, `flashinfer_cutedsl`, `flashinfer_cutlass`, `flashinfer_trtllm`, `humming`, `machete`, `marlin`, `torch`, `triton`, `xpu`, `xpu_woq`

Backend for quantized linear layer GEMM kernels. Available options:

* "auto": Automatically select the best backend based on model and hardware
* "cutlass": Use CUTLASS-based kernels
* "flashinfer\_cutlass": Use FlashInfer with CUTLASS kernels
* "flashinfer\_cutedsl": Use FlashInfer with CuTe-DSL kernels (NVFP4, MXFP8)
* "flashinfer\_trtllm": Use FlashInfer with TensorRT-LLM kernels
* "flashinfer\_cudnn": Use FlashInfer with cuDNN kernels
* "flashinfer\_b12x": Use FlashInfer b12x CuteDSL NVFP4 GEMM (SM120+)
* "marlin": Use Marlin kernels
* "triton": Use Triton-based kernels
* "deep\_gemm": Use DeepGEMM kernels
* "torch": Use PyTorch native scaled\_mm kernels
* "aiter": Use AMD AITer kernels (ROCm only)
* "machete": Use Machete kernels (mixed-precision)
* "fbgemm": Use FBGEMM kernels
* "conch": Use Conch mixed-precision kernels
* "exllama": Use Exllama mixed-precision kernels
* "emulation": Use slow dequant-to-BF16 emulation (for testing only)
* "xpu": Use XPU kernels
* "xpu\_woq": Use XPU kernels for weight-only quantization (e.g. W8A16)

Default: `auto`

### VllmConfig
#### `--speculative-config`, `-sc`

Speculative decoding configuration.

Should either be a valid JSON string or JSON keys passed individually.

#### `--spec-method`

Possible choices: `bailing_hybrid_mtp`, `custom_class`, `deepseek_mtp`, `dflash`, `draft_model`, `dspark`, `eagle`, `eagle3`, `ernie_mtp`, `exaone4_5_mtp`, `exaone_moe_mtp`, `extract_hidden_states`, `gemma4_mtp`, `glm4_moe_lite_mtp`, `glm4_moe_mtp`, `glm_ocr_mtp`, `hy_v3_mtp`, `inkling_mtp`, `longcat_flash_mtp`, `medusa`, `mimo_mtp`, `mimo_v2_mtp`, `minimax_m3_mtp`, `mlp_speculator`, `mtp`, `nemotron_h_mtp`, `ngram`, `ngram_gpu`, `pangu_ultra_moe_mtp`, `qwen3_5_mtp`, `qwen3_next_mtp`, `step3p5_mtp`, `suffix`, `None`

The name of the speculative method to use. If users provide and set the `model` param, the speculative method type will be detected automatically if possible, if `model` param is not provided, the method name must be provided.

If using `ngram` method, the related configuration `prompt_lookup_max` and `prompt_lookup_min` should be considered.

#### `--spec-model`

The name of the draft model, eagle head, or additional weights, if provided.

#### `--spec-tokens`

The number of speculative tokens, if provided. It will default to the number in the draft model config if present, otherwise, it is required.

#### `--kv-transfer-config`

The configurations for distributed KV cache transfer.

Should either be a valid JSON string or JSON keys passed individually.

#### `--ec-transfer-config`

The configurations for distributed EC cache transfer.

Should either be a valid JSON string or JSON keys passed individually.

#### `--compilation-config`, `-cc`

`torch.compile` and cudagraph capture configuration for the model.

As a shorthand, one can append compilation arguments via -cc.parameter=argument such as `-cc.mode=3` (same as `-cc='{"mode":3}'`).

You can specify the full compilation config like so: `{"mode": 3, "cudagraph_capture_sizes": [1, 2, 4, 8]}`

Should either be a valid JSON string or JSON keys passed individually.

Default: `{'mode': None, 'debug_dump_path': None, 'cache_dir': '', 'compile_cache_save_format': 'binary', 'backend': 'inductor', 'custom_ops': [], 'ir_enable_torch_wrap': None, 'splitting_ops': None, 'compile_mm_encoder': False, 'cudagraph_mm_encoder': False, 'encoder_cudagraph_token_budgets': [], 'encoder_cudagraph_max_vision_items_per_batch': 0, 'encoder_cudagraph_max_frames_per_batch': None, 'compile_sizes': None, 'compile_ranges_endpoints': None, 'inductor_compile_config': {'enable_auto_functionalized_v2': False, 'combo_kernels': True, 'benchmark_combo_kernel': True}, 'inductor_passes': {}, 'cudagraph_mode': None, 'cudagraph_num_of_warmups': 0, 'cudagraph_capture_sizes': None, 'cudagraph_copy_inputs': False, 'cudagraph_specialize_lora': True, 'use_inductor_graph_partition': None, 'pass_config': {}, 'max_cudagraph_capture_size': None, 'dynamic_shapes_config': {'type': <DynamicShapesType.BACKED: 'backed'>, 'evaluate_guards': False, 'assume_32_bit_indexing': False}, 'local_cache_dir': None, 'fast_moe_cold_start': None, 'static_all_moe_layers': []}`

#### `--attention-config`, `-ac`

Attention configuration.

Should either be a valid JSON string or JSON keys passed individually.

Default: `AttentionConfig(backend=None, backend_per_kind={}, flash_attn_version=None, use_prefill_decode_attention=False, flash_attn_max_num_splits_for_cuda_graph=32, tq_max_kv_splits_for_cuda_graph=32, use_trtllm_attention=None, disable_flashinfer_q_quantization=False, mla_prefill_backend=None, use_prefill_query_quantization=False, use_fp4_indexer_cache=False, indexer_kv_dtype='bf16', use_non_causal=False, sparse_mla_force_mqa=False, flex_attn_block_m=None, flex_attn_block_n=None, flex_attn_q_block_size=None, flex_attn_kv_block_size=None)`

#### `--reasoning-config`

The configurations for reasoning model.

Should either be a valid JSON string or JSON keys passed individually.

#### `--kernel-config`

Kernel configuration.

Should either be a valid JSON string or JSON keys passed individually.

Default: `KernelConfig(ir_op_priority=IrOpPriorityConfig(rms_norm=[], fused_add_rms_norm=[]), enable_flashinfer_autotune=None, enable_cutedsl_warmup=True, enable_bf16x3_router_gemm=False, moe_backend='auto', linear_backend='auto')`

#### `--additional-config`

Additional config for specified platform. Different platforms may support different configs. Make sure the configs are valid for the platform you are using. Contents must be hashable.

Default: `{}`

#### `--structured-outputs-config`

Structured outputs configuration.

Should either be a valid JSON string or JSON keys passed individually.

Default: `StructuredOutputsConfig(backend='auto', disable_any_whitespace=False, disable_additional_properties=False, reasoning_parser='', reasoning_parser_plugin='', enable_in_reasoning=False)`

#### `--optimization-level`

The optimization level. These levels trade startup time cost for performance, with -O0 having the best startup time and -O3 having the best performance. -O2 is used by default. See OptimizationLevel for full description.

Default: `2`

#### `--performance-mode`

Possible choices: `balanced`, `interactivity`, `throughput`

Performance mode for runtime behavior, 'balanced' is the default. 'interactivity' favors low end-to-end per-request latency at small batch sizes (fine-grained CUDA graphs, latency-oriented kernels). 'throughput' favors aggregate tokens/sec at high concurrency (larger CUDA graphs, more aggressive batching, throughput-oriented kernels).

Default: `balanced`
