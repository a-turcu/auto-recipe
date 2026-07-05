# Landscape Analysis: vLLM Configuration, Benchmarking & Evaluation Tools

> **Core question:** How do I find the optimal vLLM configuration, specific for my system and for my desired LLM?

---

## Existing Landscape

### 1. vLLM Recipes (`recipes.vllm.ai`)

**What it is:** Community-maintained recipe catalog for vLLM, answering "How do I run model X on hardware Y for task Z?"

**How it works:**
- Recipes are structured YAML files at `models/<hf_org>/<hf_repo>.yaml`
- A **taxonomy** defines controlled vocabulary: hardware profiles (GPU types + VRAM), tasks, strategy IDs
- **7 deployment strategies** pre-defined: `single_node_tp/tep/dep`, `multi_node_tp/tep/dep`, `pd_cluster`
- `command-synthesis.js` is the core engine — pure functions that take `(recipe, variant, strategy, hwProfile, features)` and output a `vllm serve` command
- Hardware is never blocked by VRAM (multi-node scales it); only precision constraints (e.g. NVFP4 requires Blackwell) disable options
- Default hardware is always H200/B200
- VRAM formula: `ceil(params × bytes × 1.2)` (bytes per param: bf16=2, fp8/int8/awq/gptq=1, int4/nvfp4=0.5)

**Gap:** Static recipe catalog — curated by humans, not an auto-optimizer. Users pick from pre-made recipes rather than getting a personalized optimal config for their specific system.

---

### 2. Spark Arena (`spark-arena.com`)

**What it is:** Community-driven LLM leaderboard specifically for NVIDIA DGX Spark (GB10). Benchmarking/results site, not a config optimizer.

**How it works:**
- `llama-benchy` — Python tool benchmarks OpenAI-compatible endpoints, measuring PP/TG throughput at different context depths, concurrency levels, prefix caching effects
- `sparkrun` — CLI launches/manages/stops LLM workloads on DGX Spark
- `spark-vllm-docker` — Docker containers with tuned vLLM configs
- Results published as recipes + benchmark charts (PP/TG throughput vs concurrency graphs)
- Community-submitted, focused exclusively on DGX Spark hardware

**Gap:** Hardware-specific (DGX Spark only), no optimization/selection logic — just a results display platform.

---

### 3. vLLM Built-in Benchmarking (`vllm bench`)

vLLM ships with `vllm bench serve` and `vllm bench sweep serve` for benchmarking, but has limitations noted in llama-benchy's README:
- Prompt processing speeds are inaccurate with prefix caching enabled
- TTFT measures first data chunk, not first usable token
- Random prompts don't adequately test speculative decoding/MTP

---

### 4. GuideLLM

**What it is:** SLO-aware benchmarking and evaluation platform for optimizing real-world LLM inference. Part of the vLLM project ecosystem. Closest existing tool to the vision of this project.

**How it works:**
- Simulates end-to-end interactions with OpenAI-compatible and vLLM-native servers
- Generates workload patterns reflecting production usage (synchronous, concurrent, throughput, constant, poisson, sweep profiles)
- Supports real and synthetic datasets (HuggingFace, local files, synthetic text/image/audio/video) with multimodal inputs
- Measures full latency distributions: TTFT, ITL, end-to-end behavior, token-level statistics
- Produces standardized exportable reports in JSON, CSV, HTML formats
- High-throughput architecture with multiprocessing, threading, async execution

**Key differentiators:**
| Feature | GuideLLM |
|---|---|
| CLI + Python API | ✅ |
| High-performance load generation | ✅ |
| Full metrics (TTFT, ITL, distributions) | ✅ |
| Multi-modal data (text, image, audio, video) | ✅ |
| Multiple data sources (HF, files, synthetic) | ✅ |
| Traffic profiles (sync, concurrent, rate-based, sweep) | ✅ |
| Multiple output types (console, json, csv, html) | ✅ |
| Supports /completions, /chat/completions, /audio, /embeddings | ✅ |

**Comparison vs other benchmarking tools:**

| Tool | CLI | API | High Perf | Full Metrics | Data Modalities | Profiles | Backends |
|---|---|---|---|---|---|---|---|
| **GuideLLM** | ✅ | ✅ | ✅ | ✅ | Text, Image, Audio, Video | Sync, Concurrent, Throughput, Constant, Poisson, Sweep | OpenAI-compatible |
| **inference-perf** | ✅ | ❌ | ✅ | ❌ | Text | Concurrent, Constant, Poisson, Sweep | OpenAI-compatible |
| **genai-bench** | ✅ | ❌ | ❌ | ❌ | Text, Image, Embedding | Concurrent | OpenAI-compatible, Cloud |
| **llm-perf** | ❌ | ❌ | ✅ | ❌ | Text | Concurrent | OpenAI-compatible, Cloud |
| **vllm/benchmarks** | ✅ | ❌ | ❌ | ❌ | Text | Sync, Throughput, Constant, Sweep | OpenAI-compatible, vLLM |

**Gap:** GuideLLM benchmarks and recommends (batch size, sequence length, GPU selection) but focuses on *serving performance* tuning, not config generation across the full vLLM flag space. No cross-engine comparison, no hardware auto-detection.

---

### 5. LM Evaluation Harness (`lm-evaluation-harness`)

**What it is:** A unified framework for few-shot evaluation of language models on academic benchmarks. The standard tool for measuring model *quality/accuracy* (as opposed to inference *performance*).

**How it works:**
- 60+ standard academic benchmarks with hundreds of subtasks (MMLU, GSM8K, HellaSwag, ARC, etc.)
- Supports models via HuggingFace transformers, vLLM, SGLang, TensorRT-LLM, OpenAI API, Anthropic, and more
- Backend for HuggingFace's Open LLM Leaderboard
- Used in hundreds of papers and by NVIDIA, Cohere, BigScience, Nous Research, Mosaic ML

**Key features:**
- Tensor parallelism + data parallelism for multi-GPU eval
- Support for quantized models (GPTQ, AWQ, GGUF)
- PEFT/LoRA adapter evaluation
- API-based model evaluation (OpenAI, Anthropic, LiteLLM, etc.)
- YAML config file support for reproducible evaluation runs
- Wildcard task selection (`--tasks lambada_openai_mt_*`)
- Caching and HF Hub result logging

**Relevance to auto-vllm:** LM Evaluation Harness is complementary — it measures *what* a model outputs (accuracy), not *how fast* it runs (performance). A complete optimization workflow should run both: (1) evaluate accuracy across configs to ensure quality isn't degraded, (2) benchmark performance to find the fastest config that preserves accuracy.

**Gap:** Pure accuracy/quality evaluation — no performance benchmarking, no config optimization, no hardware detection. Supports vLLM as an inference backend but doesn't help tune vLLM.

---

### 6. Other Notable Mentions

| Tool | What it does |
|---|---|
| **InferenceX** (`inferencex.semianalysis.com/gpu-specs`) | GPU spec reference used by vLLM recipes for hardware metadata |
| **Hugging Face Spaces** | Has a "Model Benchmarking" category but nothing specifically for vLLM config optimization |

---

## `vllm bench sweep` — Deep Dive

Built-in vLLM benchmarking command that automates running benchmarks across many configurations.

### Three Subcommands

#### 1. `vllm bench sweep serve` — Parameter sweep for serving configs

Starts a `vllm serve` process, then iteratively runs `vllm bench serve` against it for each parameter combination.

- **`--serve-params`** (JSON) — which vLLM server settings to vary (`max_num_seqs`, `max_num_batched_tokens`, `gpu_memory_utilization`, `quantization`, `attention-backend`)
- **`--bench-params`** (JSON) — which benchmark settings to vary (`random_input_len`, `random_output_len`, dataset)
- Takes the **Cartesian product** of serve-params × bench-params
- Each combo runs 3 times by default, results saved to `--output-dir`
- Starts the server once, reuses it, resets caches between runs

#### 2. `vllm bench sweep serve_workload` — Latency/throughput tradeoff explorer

Explores different workload levels to find the latency-throughput frontier:
- Runs at serial (1 request at a time, lowest latency)
- Runs at batch (all requests at once, highest throughput)
- Samples intermediate values uniformly
- Vary by `max_concurrency` or `request_rate` (`--workload-var`)

#### 3. `vllm bench sweep startup` — Cold/warm startup comparison

Compares engine startup times across parameter combinations (TP size, memory utilization, etc.).

### Visualization

| Command | Purpose |
|---|---|
| `vllm bench sweep plot` | Plots performance curves from sweep results (latency vs concurrency, throughput vs concurrency, etc.) |
| `vllm bench sweep plot_pareto` | Generates Pareto frontier chart showing configs that balance per-user throughput (tokens/s/user) vs per-GPU throughput (tokens/s/GPU) |

---

## Other Inference Engines

### SGLang

| Feature | What they offer |
|---|---|
| **Recipes** | None — static deployment guides in `cookbook/autoregressive/` with verified launch commands per model, but no recommendation system |
| **Benchmarking** | 4 tools at different granularity: `bench_serving` (online serving, TTFT/TPOT/ITL/throughput/concurrency), `bench_one_batch_server` (e2e single-batch latency), `bench_offline_throughput` (max throughput, no network), `bench_one_batch` (kernel-level latency). 50+ benchmark scripts for accuracy (MMLU, GSM8K, etc.), structured output, agentic workflows, adaptive speculative decoding |
| **Auto-tuning** | None — detailed manual tuning guide covering `--mem-fraction-static`, `--schedule-conservativeness`, `--chunked-prefill-size`, etc. with diagnostic workflow |
| **Hardware detection** | None |

### Ollama

| Feature | What they offer |
|---|---|
| **Recipes** | `Modelfile` — manual model packaging/config format (`FROM`, `PARAMETER`, `TEMPLATE`, `ADAPTER`), no recommendation system |
| **Benchmarking** | None — no `ollama bench` command. Runtime metrics in API responses (`prompt_eval_duration`, `eval_count`, `total_duration`) that you can use to compute tokens/sec manually. Community tool `ollama-grid-search` exists externally |
| **Auto-tuning** | Automatic context-length tuning based on VRAM detection (<24GB -> 4k, 24-48GB -> 32k, >=48GB -> 256k). GPU auto-selection via env vars |

### Hugging Face Ecosystem

| Tool | Benchmarking | Optimization | Recipes |
|---|---|---|---|
| **Optimum** | No | Quantization (INT8/INT4/AWQ/GPTQ), ONNX export, graph optimization | No |
| **TGI** | Yes — `text-generation-benchmark` for throughput/latency under load | Quantization, batching | No |
| **Evaluate / LightEval** | No — measures model *quality* (MMLU, GSM8K), not inference *performance* | No | No |
| **Inference API** | No | No | No |

### Other Notable Tools

| Tool | What it does |
|---|---|
| **TensorRT-LLM** | Build-time benchmarking (`benchmark` binary), auto-tuning via JSON build config, best NVIDIA GPU performance but manual |
| **llama-benchy** | llama-bench-style benchmarking for **any OpenAI-compatible endpoint** (vLLM, SGLang, etc.). Measures PP/TG at different context depths, concurrency, prefix caching. Used by Spark Arena |
| **MLC LLM** | Benchmarking + auto-tuning for mobile/edge devices |
| **TVM/Relay** | Performance modeling and auto-tuning across hardware |
| **LM Evaluation Harness** | 60+ academic benchmarks for model quality evaluation, supports multiple backends (HF, vLLM, SGLang, API models). Standard for accuracy measurement |

---

## The Gap

No tool currently does all of this:

1. **Auto-detect hardware** (GPU type, VRAM, topology)
2. **Analyze target model** (architecture, VRAM needs, supported quantizations)
3. **Generate candidate configs** across inference engines (vLLM, SGLang, TensorRT-LLM)
4. **Run benchmarks** automatically (grid search or smart search)
5. **Rank and recommend** the optimal config based on user's objective (latency vs throughput)
6. **Cross-engine comparison** (which engine is best for this model+hardware?)
7. **Verify accuracy isn't degraded** by config changes, using LM Evaluation Harness or similar

GuideLLM comes closest (steps 3-5 for serving configs), but doesn't do hardware detection, cross-engine comparison, or accuracy verification.

---

## Proposed Approach

### Phase 1: Discovery (static analysis)

1. Detect user's hardware (GPU type, VRAM, PCIe topology, NVLink presence)
2. User inputs their model (HF repo or local path) — infer architecture, parameter count, context length
3. Use VRAM formula (`ceil(params × bytes × 1.2)`) to compute minimum hardware requirements
4. Generate candidate configurations across strategies (TP, DEP, TEP, pipeline) based on hardware constraints
5. Apply known optimizations per model type (MoE vs dense, quantization compatibility, attention backend selection)

### Phase 2: Benchmarking (empirical tuning)

1. Deploy candidate configs
2. Run `llama-benchy`-style benchmarks across context depths, concurrency levels
3. Measure PP, TG, TTFT, prefix caching effects
4. Rank configurations by the user's objective (tokens/sec, latency, throughput)
5. Return the optimal config

### Optional Phase 3: Accuracy validation

1. Run LM Evaluation Harness on a relevant subset of tasks for top candidate configs
2. Flag any config that degrades accuracy beyond a threshold
3. Feed accuracy data back into the ranking

### Key Differentiators vs Existing Tools

| | vLLM Recipes | Spark Arena | vLLM Bench Sweep | GuideLLM | Your Tool |
|---|---|---|---|---|---|
| Config optimization | Pre-made recipes | No | Manual JSON | Auto-recommend | **Auto-generate + optimize** |
| Hardware-specific | Generic profiles | DGX Spark only | None | None | **Auto-detect exact hardware** |
| Benchmarking | No | Leaderboard display | Sweep + plot | Modeling + recs | **Run benchmarks + recommend** |
| Model-specific | Catalog of models | Leaderboard | Single model | Single model | **Any model, get config** |
| Cross-engine | vLLM only | vLLM only | vLLM only | vLLM focused | **vLLM, SGLang, TensorRT-LLM** |
| Personalized | No | No | Manual effort | Yes | **Tailored to system+model** |
| Accuracy validation | No | No | No | No | **Optionally verify quality** |

---

## References

- vLLM Recipes: https://recipes.vllm.ai
- vLLM Recipes GitHub: https://github.com/vllm-project/recipes
- Spark Arena: https://spark-arena.com
- llama-benchy: https://github.com/eugr/llama-benchy
- SGLang: https://github.com/sgl-project/sglang
- Ollama: https://github.com/ollama/ollama
- GuideLLM: https://github.com/vllm-project/guidellm
- TensorRT-LLM: https://github.com/NVIDIA/TensorRT-LLM
- InferenceX GPU Specs: https://inferencex.semianalysis.com/gpu-specs
- LM Evaluation Harness: https://github.com/EleutherAI/lm-evaluation-harness
