# DGX Spark Blog Learnings: vLLM on GB10

> **Source:** https://vllm.ai/blog/2026-06-01-vllm-dgx-spark (Inferact, June 1 2026)
> **Model benchmarked:** Nemotron-3-Super-120B-A12B-NVFP4 (120B params, ~12B active, MoE, NVFP4)
> **Hardware:** DGX Spark GB10, sm_121, 128GB unified CPU+GPU memory
> **Scope:** Online inference serving (`vllm serve`) — NOT offline batch serving

---

## Scope Note: Online Serving vs Offline Batch

This analysis filters for **online inference serving** flags only. The blog's findings are entirely about `vllm serve` with streaming OpenAI-compatible API, continuous batching, and per-request latency/throughput — no batch offline serving. This matters because:

- **Offline batch** optimizes for max tokens/sec with no latency constraints — flags like `--max-num-batched-tokens` matter enormously
- **Online serving** optimizes for TTFT + steady decode under variable load — `--max-num-seqs`, `--gpu-memory-utilization`, and JIT warmup dominate

The blog's "configuration slider" explicitly contrasts **straightforward demo** (predictable serving, stable TTFT) vs **tuned throughput** (async scheduling, speculative decoding) — both are online serving paths.

---

## Key Learnings

### 1. Unified Memory is the Dominant Constraint

GB10 has a **single 128GB unified CPU+GPU memory pool**. Model weights, KV cache, OS, container runtime, and kernel page cache all share this pool. This fundamentally changes how serving flags should be tuned compared to traditional GPUs with dedicated VRAM.

- `--gpu-memory-utilization 0.85` — leaves 15% headroom for OS, container runtime, KV cache growth, and other processes sharing the pool
- This is **higher** than the 0.80-0.97 range noted in our research (which targets dedicated VRAM GPUs), but the reason is different: on Spark it's about leaving room for non-vLLM consumers of the unified pool, not about avoiding OOM during KV cache growth

### 2. `--max-num-seqs` Should Stay Very Low (4)

> "Above four concurrent decode streams the per-token bandwidth tax can outweigh continuous-batching gains, and time-to-first-token spikes."

This **partially infirms** our research. In `research/llm-inference-performance.md` we stated:
> "`--max-num-batched-tokens` — The single most impactful throughput knob. Set to 8192+ for large GPU / small model."

On GB10, **max-num-seqs is the binding constraint, not max-num-batched-tokens**. The unified memory bandwidth (not compute) is the bottleneck for decode. Adding concurrent streams beyond 4 causes:
- Per-token bandwidth tax to outweigh continuous-batching gains
- TTFT spikes
- No meaningful throughput improvement

This is a **hardware-specific insight**: GB10 is optimized for **small-batch, low-concurrency** inference, not high-throughput serving. Our research treated `max-num-seqs` and `max-num-batched-tokens` as roughly interchangeable knobs — this shows they're not on bandwidth-constrained hardware.

### 3. Measured Decode Throughput: 22.7-23.7 tok/s

Benchmark results for Nemotron-3-Super-120B-A12B-NVFP4 on single Spark:

| Scenario | Prompt tokens | Generated tokens | Decode tok/s |
|----------|-------------|-------------------|-------------|
| Typical judge call | 58 | 2 | ~23 |
| Medium prompt, short gen | 1,834 | 32 | 23.7 |
| Long prompt, short gen | 7,234 | 32 | 22.7 |
| Medium prompt, long gen | 1,834 | 108 | 23.4 |
| Long prompt, long gen | 7,234 | 124 | 22.9 |

**Decode stays in a narrow 22.7-23.7 tok/s band** regardless of prompt length or output length. This confirms that decode on GB10 is **active-parameter-bound + bandwidth-bound**, not compute-bound.

**Prefill scales near-linearly** with prompt length (140 -> ~1,900 tok/s as prompt grows), because prefill is compute-bound and parallelizable across tensor cores.

### 4. JIT Pre-warming is Critical

> "The first request after vllm serve boots triggers Inductor and FlashInfer JIT codegen and can take roughly 25 seconds."

**Confirms** our research note about CUDA graphs and compilation optimization. Our `research/llm-inference-performance.md` mentions:
- `--optimization-level` (-O1 vs -O2)
- `--cudagraph-capture-sizes`
- `torch.compile` graph optimization passes

The blog adds a practical operational detail: **fire a warm-up ping at startup** (`max_tokens=3`) to trigger JIT during startup, not during user-facing latency. Without this, first-request latency is ~25s instead of <0.5s.

### 5. CUDA Graphs: Enabled by Default, Don't Disable

> "Current vLLM builds should use CUDA graphs by default unless a specific deployment has a reason to disable them."

**Confirms** our research which identified CUDA graph tuning as a high-impact missing knob. The blog treats it as a default-to-enable setting for GB10.

### 6. `--kv-cache-dtype fp8` Has a Performance Cost on Spark

> "It may affect model predictability and can carry a noticeable performance cost on Spark for some workloads; avoid it unless memory pressure requires it and quality checks pass."

**Partially infirms** our research. In `llm-inference-performance.md` we listed `--kv-cache-dtype fp8` as #2 highest-impact knob ("Halves KV cache memory, enabling 2x concurrency"). On GB10, the FP8 KV cache path has a **measurable performance penalty** that may not be worth the memory savings — especially since `--gpu-memory-utilization 0.85` already provides adequate headroom.

This is a **hardware-specific tradeoff**: on dedicated-VRAM GPUs, FP8 KV cache is almost always worth it. On GB10's unified memory, it depends on whether you're actually memory-bound.

### 7. Model Selection is the Biggest Lever

> "Before flag tuning, model choice is the largest performance lever on Spark."

The blog identifies **100-130B MoE NVFP4 models with ~10-15B active parameters** as the sweet spot. Dense models and high-concurrency serving "can run, but are less aligned with the system's memory bandwidth and unified-memory characteristics."

This **adds a new dimension** to our research. Our `research.md` focuses on config optimization for a given model+hardware. The blog emphasizes that **model architecture fit** (MoE active params, NVFP4 support, sm_121 kernel support) matters more than any flag tuning. Our auto-vllm tool should factor model-hardware compatibility as a **pre-benchmarking filter**, not just a post-hoc ranking criterion.

### 8. FlashInfer CUTLASS Paths Now Outperform Older Guidance

> "Recent FlashInfer CUTLASS paths are much stronger than older Spark guidance suggests."

Suggests that **kernel selection guidance for GB10 may be outdated**. Our research notes `--moe-backend` and `--linear-backend` as critical missing knobs — the blog confirms this but adds that `auto` backend selection may now be good enough for GB10, unlike older guidance that recommended explicit backend pinning.

### 9. KV Cache Utilization Stays Surprisingly Low

> "KV-cache utilization typically stays below five percent during single-user tests and below thirty percent under small-batch demo traffic."

This is **surprising** given the 128GB unified pool. Even with 120B NVFP4 models, KV cache doesn't consume much of the available memory. This suggests that for GB10, **KV cache is not the memory bottleneck** — model weights and active-parameter decode computation are. This reinforces why `--kv-cache-dtype fp8` may not be worth the performance cost on this hardware.

### 10. No Mention of Several High-Impact Knobs from Our Research

The blog's recommended Docker invocation does **not** include:

- `--max-num-batched-tokens` — not mentioned at all
- `--numa-bind` — not applicable (GB10 is a single NUMA domain?)
- `--optimization-level` — not mentioned (likely defaults to good-enough)
- `--enable-flashinfer-autotune` — not mentioned
- `--async-scheduling` — not mentioned
- Environment variables like `VLLM_FLOAT32_MATMUL_PRECISION`, `VLLM_USE_DEEP_GEMM`, etc. — not mentioned

This suggests either:
1. The official vLLM Docker image for Spark has sensible defaults baked in
2. These knobs are less impactful on GB10 than on data-center GPUs
3. The blog focuses on the "predictable demo" path, not the "maximum throughput" path

The blog's "configuration slider" shows a spectrum from **straightforward demo** to **tuned throughput**, implying that the flags we identified as high-impact (async scheduling, speculative decoding, explicit backend selection) are valid **but should be validated per-model**.

---

## Summary: Confirm vs Infirm

| Our Research Claim | Blog Verdict | Details |
|---|---|---|
| `--max-num-batched-tokens` is the #1 throughput knob | **Infirm for GB10** | On GB10, `--max-num-seqs` is the binding constraint. Unified memory bandwidth limits concurrency, not batch token count. |
| `--kv-cache-dtype fp8` halves KV cache, 2x concurrency | **Infirm for GB10** | Has noticeable performance cost on Spark. Not worth it unless actually memory-constrained. |
| CUDA graph tuning is high-impact | **Confirm** | CUDA graphs should be enabled; JIT pre-warming is operationally critical (25s cold start). |
| `--gpu-memory-utilization` 0.80-0.97 | **Confirm** | Blog uses 0.85, within our range. Reason differs: unified memory headroom vs VRAM safety margin. |
| `--max-num-seqs` should be tuned | **Confirm, with caveat** | On GB10, keep it very low (4). Higher concurrency hurts more than it helps. |
| Kernel selection (`--moe-backend`, `--linear-backend`) matters | **Confirm** | But `auto` may be good enough now; explicit pinning less critical than older guidance suggested. |
| Model selection matters | **Confirm, and it's #1** | Model-hardware compatibility (MoE active params, NVFP4, sm_121) is the biggest lever, bigger than any flag. |
| `--async-scheduling`, speculative decoding for throughput | **Confirm** | Blog shows these as valid throughput-path options, but requires per-model validation. |
| `--numa-bind` gives 5-15% on multi-socket | **Not applicable** | GB10 is likely single NUMA domain (Grace Blackwell SoC) |
| Environment variables matter | **Confirm implicitly** | Official Docker image likely has best defaults; env vars less critical for Spark than custom builds. |

---

## Actionable Updates for auto-vllm

1. **GB10-specific `max-num-seqs` cap:** For GB10/Spark hardware, recommend `--max-num-seqs <= 4` as a hard cap, not just a suggestion. This contradicts our generic recommendation to increase batch size for throughput.

2. **GB10-specific KV cache dtype advice:** For GB10, `--kv-cache-dtype fp8` should be **disabled by default** and only enabled if KV cache utilization exceeds ~60% after benchmarking.

3. **JIT pre-warming step:** Add a warm-up phase to the benchmarking pipeline — fire a small request after server startup to trigger JIT before measuring latency.

4. **Model-hardware compatibility filter:** Before generating configs, check if the target model is a good fit for GB10 (NVFP4 MoE with 10-15B active params is ideal). Flag dense models or non-NVFP4 models as "suboptimal fit."

5. **Unified memory vs dedicated VRAM distinction:** Our VRAM formula (`ceil(params × bytes × 1.2)`) assumes dedicated GPU memory. For GB10, the formula should account for shared CPU/GPU pool and non-vLLM overhead.

6. **GB10 `--gpu-memory-utilization` default:** Use 0.85 as the starting point for GB10 (vs 0.90-0.97 for dedicated VRAM GPUs).

7. **Kernel selection de-prioritization for GB10:** Since `auto` backend selection appears good enough, deprioritize explicit `--moe-backend`/`--linear-backend` pinning for GB10 unless benchmarking reveals a specific issue.
