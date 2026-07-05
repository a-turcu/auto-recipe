# Spheron Blog Post Extractions — June 2026

Extracted from 6 Spheron Network blog posts. The following pages were fetched:

| Source | URL | Date |
|--------|-----|------|
| vLLM Production Deployment | `spheron.network/blog/vllm-production-deployment-2026/` | May 14, 2026 |
| Best GPU for AI Inference | `spheron.network/blog/best-gpu-for-ai-inference-2026/` | Apr 15, 2026 |
| Engine Benchmarks | `spheron.network/blog/vllm-vs-tensorrt-llm-vs-sglang-benchmarks/` | Mar 23, 2026 |
| vLLM vs SGLang Deep Dive | `spheron.network/blog/vllm-vs-sglang-2026/` | Jun 23, 2026 |
| Serving Optimization | `spheron.network/blog/llm-serving-optimization-continuous-batching-paged-attention/` | Apr 4, 2026 |
| KV Cache Optimization | `spheron.network/blog/kv-cache-optimization-guide/` | Mar 28, 2026 |

---

## 1. vLLM Production Deployment

**Current release:** v0.20.2 (May 2026). Model Runner V2 (MRV2) available since v0.17.0+, enabled with `VLLM_USE_V2_MODEL_RUNNER=1`, delivers up to 56% higher throughput on GB200 (results vary by hardware).

**Highest-impact production knobs (confirmed with benchmark data):**

| Flag | Default → Recommended | Effect |
|------|----------------------|--------|
| `--dtype fp8` | float16 → fp8 | ~1.5-2x throughput, ~50% VRAM reduction (H100/Blackwell only) |
| `--gpu-memory-utilization` | 0.90 → 0.92-0.95 | More VRAM for KV cache pool |
| `--max-num-seqs` | 1024 → 2048+ | High-concurrency throughput |
| `--max-num-batched-tokens` | dynamic → 65536 | Max tokens per forward pass |
| `--enable-chunked-prefill` | off → on | Reduces TTFT p95 on mixed workloads |
| `--kv-cache-dtype fp8` | auto → fp8 | Halves KV cache VRAM |
| `--tensor-parallel-size N` | 1 | Split layers across GPUs (requires NVLink) |
| `--performance-mode` | (new in v0.17.0) | Pre-tuned profile: `balanced`, `interactivity`, `throughput` |

**Monitoring with Prometheus endpoint (`/metrics`):**

| Metric | Meaning | Action if high |
|--------|---------|---------------|
| `vllm:num_requests_waiting` | Queue depth | Scale out or increase `--max-num-seqs` |
| `vllm:kv_cache_usage_perc` | KV cache fill | Reduce `--max-num-seqs` or `--max-model-len` |
| `vllm:time_to_first_token_seconds` | User-facing latency | Primary SLA metric |
| `vllm:e2e_request_latency_seconds` | Total duration | Track p95/p99 |

**Decision rule:** high `num_requests_waiting` + high `kv_cache_usage_perc` → memory-bound (reduce `--max-model-len`, add `--kv-cache-dtype fp8`). High wait + low cache → compute-bound (add GPUs/instances).

**Other notable vLLM features (v0.17.0-v0.20.2):**
- FlashAttention 4 backend — default on Blackwell SM100/SM103 GPUs, auto-detected
- DSA (DeepSeek Sparse Attention) — `--attention-backend dsa`, two-stage indexer-then-attend, cuts attention FLOPs ~98% at 128K context
- Expert parallelism — `--enable-expert-parallel` for MoE models
- Speculative decoding — Eagle3, EAGLE2, MTP draft heads
- Structured outputs — xgrammar default for guided decoding (JSON schema, regex)

**Hardware dependency for tensor parallelism:** NVLink SXM (~900 GB/s) vs PCIe (~64 GB/s) — TP scales well only with NVLink.

---

## 2. GPU Selection for Inference

Inference is now ~2/3 of all AI compute (2026). Key insight: at low batch sizes inference is **memory-bandwidth-bound**; at high batch sizes it becomes **compute-bound**. The L40S has 3.9x less memory bandwidth than H100, yet matches it at batch 1-4 on 8B models.

**GPU tier reference:**

| GPU | VRAM | BW | FP8 TFLOPS | On-demand/hr | Best for |
|-----|------|----|------------|-------------|----------|
| L40S | 48 GB GDDR6 | 864 GB/s | 733 | $0.72 | 7B-13B moderate traffic |
| H100 SXM5 | 80 GB HBM3 | 3.35 TB/s | 1,979 | $2.50 | 13B-70B production |
| H200 | 141 GB HBM3e | 4.8 TB/s | 1,979 | $4.54 | 70B-200B, long context (128K+) |
| B200 | 192 GB HBM3e | 8.0 TB/s | 4,500 | $6.02 | 160B+ or FP4 70B |
| B300 | 288 GB HBM3e | 8.0 TB/s | ~7,500 est. | limited EA | Max throughput frontier |

**Cost efficiency formula:** `Cost/1M tokens = ($/hr) ÷ (tok/s × 3,600) × 1,000,000`

**Cost per 1M tokens — 70B models:**

| Config | $/hr | Est tok/s | Cost/M tokens |
|--------|------|-----------|---------------|
| H100 on-demand FP8 | $2.50 | ~3,066 | ~$0.227 |
| H100 spot FP8 | $1.03 | ~3,066 | ~$0.095 |
| B200 on-demand FP8 | $6.02 | ~6,972 | ~$0.239 |
| B200 spot FP8 | $2.12 | ~6,972 | ~$0.084 |
| B200 spot FP4 | $2.12 | ~12,841 | ~$0.047 |

**Quantization guidance:**
- **FP8** — safe default, <1-2% quality loss, H100/Blackwell. Single most impactful config change.
- **FP4** — Blackwell-only (B200, RTX 5090), ~1.5-2x FP8 throughput, needs task-specific validation
- **INT4 (AWQ)** — for A100/L40S/RTX 4090 where FP8 unavailable

**Decision framework:**
1. Model fits 48 GB (7B-34B INT4) → L40S at $0.72/hr
2. 70B+ at FP8, or MIG needed → H100 SXM
3. 70B+ at FP16, or 128K+ long context → H200
4. Max single-GPU throughput or >141 GB needed → B200
5. Multi-GPU TP for 400B+ → H200 or B200 with NVLink

---

## 3. Engine Benchmarks: vLLM vs TRT-LLM vs SGLang

Benchmarked on H100 SXM5 80GB, Llama 3.3 70B FP8. Framework versions: vLLM v0.18.0, TRT-LLM v1.2.0, SGLang v0.5.9.

**Throughput (tok/s):**

| Concurrency | vLLM | TRT-LLM | SGLang |
|-------------|------|---------|--------|
| 1 | 120 | 130 | 125 |
| 10 | 650 | 710 | 680 |
| 50 | 1,850 | 2,100 | 1,920 |
| 100 | 2,400 | 2,780 | 2,460 |

TRT-LLM leads at every level: +8% at 1 req, +13% at 50 req, +16% at 100 req.

**TTFT p50/p95 at 10 concurrent req (ms):**

| | vLLM p50 | vLLM p95 | TRT-LLM p50 | TRT-LLM p95 | SGLang p50 | SGLang p95 |
|---|---------|---------|------------|------------|-----------|-----------|
| 1 req | 45 | 68 | 38 | 55 | 42 | 61 |
| 10 req | 120 | 195 | 105 | 170 | 112 | 178 |
| 50 req | 380 | 720 | 340 | 620 | 360 | 680 |
| 100 req | 740 | 1,450 | 680 | 1,280 | 710 | 1,380 |

**Cold start time:** vLLM ~62s, TRT-LLM ~28min (compiled engine), SGLang ~58s. TRT-LLM PyTorch backend cuts cold start to ~90s at throughput cost.

**Peak VRAM at 100 req:** vLLM 78GB, TRT-LLM 79GB, SGLang 78GB (difference <4GB across all three).

**Decision table:**

| Condition | Recommended Engine |
|-----------|-------------------|
| Need to support many models | vLLM |
| Single model in long-term production | TRT-LLM |
| Shared system prompts / RAG | SGLang |
| Online in <2 min from cold | vLLM, SGLang, or TRT-LLM PyTorch backend |
| Max throughput at 100+ concurrent | TRT-LLM |
| Experimenting / prototyping | vLLM |
| Limited DevOps capacity | vLLM |
| Multi-turn conversations at scale | SGLang |

---

## 4. vLLM vs SGLang Deep Dive

**Core decision rule:** If >60% of requests share a common prefix → SGLang (20-40% lower TTFT). Below 60% → within 5% of each other.

**Architecture comparison:**

| Feature | vLLM (PagedAttention) | SGLang (RadixAttention) |
|---------|----------------------|------------------------|
| KV cache allocation | Fixed-size blocks, on-demand | Radix tree, shared across requests |
| Prefix reuse | APC (opt-in, flat prefix only) | On by default, arbitrary boundaries |
| Multi-turn efficiency | Recomputes history w/o APC | Accumulates cached KV across turns |
| Default activation | Always on | Always on |

**TTFT reduction by prefix overlap ratio (c=50):**

| Prefix overlap | Cache hit rate | TTFT reduction vs vLLM no-APC |
|----------------|---------------|-------------------------------|
| 20% | ~28% | ~7% |
| 40% | ~54% | ~15% |
| 60% | ~71% | ~24% |
| 80% | ~84% | ~37% |
| 95% | ~93% | ~44% |

**Structured output:** Both default to xgrammar. SGLang's grammar-cache reuse drops per-request overhead closer to zero on repeated schemas. After warmup: +2% overhead (SGLang) vs +6% (vLLM) on simple JSON schemas.

**Speculative decoding:** vLLM has mature Eagle3/EAGLE2 with MRV2 (30-45% decode speedup at batch 1-4). SGLang support is experimental at v0.5.9.

**Blackwell readiness:** vLLM has FlashAttention-4 native (SM100/SM103 in v0.17.0+). SGLang is catching up.

**Flag mapping vLLM → SGLang:**
- `--model` → `--model-path`
- `--quantization fp8` → `--quantization fp8`
- `--gpu-memory-utilization 0.92` → `--mem-fraction-static 0.92`
- `--max-model-len 8192` → `--context-length 8192`
- `--max-num-seqs 256` → (no direct equivalent; SGLang uses dynamic scheduling)
- `--tensor-parallel-size N` → `--tp N`
- `--enable-prefix-caching` → (RadixAttention is on by default)

**Cost per 1M tokens on H100 (c=50):**
- Unique prompts: $0.61 (vLLM) vs $0.59 (SGLang)
- Prefix-heavy (80% shared): $0.54 (vLLM APC on) vs $0.44 (SGLang)
- H200 SGLang prefix-heavy: $0.51/1M (on-demand), $0.29/1M (spot)

---

## 5. LLM Serving Optimization

**Three compounding techniques:**

| Technique | Problem Solved | Impact | vLLM Config |
|-----------|---------------|--------|-------------|
| Continuous batching | Idle GPU slots from variable-length requests | +2-3x vs static | On by default |
| PagedAttention | KV cache fragmentation + pre-allocation waste | +2-4x concurrent req | `--gpu-memory-utilization` |
| Chunked prefill | Head-of-line blocking from long prefills | -50-70% TTFT p95 | `--enable-chunked-prefill` |

**Static batching waste:** Requests that finish early hold GPU slots open. Measured padding overhead: 60-80% for typical batch sizes. GPU utilization: 30-40%.

**Continuous batching GPU utilization:** climbs to 75-85%.

**Throughput vs concurrency (Llama 3.3 70B FP8, H100):**

| Concurrent | Static (tok/s) | Continuous (tok/s) |
|------------|---------------|-------------------|
| 1 | 118 | 122 |
| 4 | 290 | 480 |
| 16 | 510 | 1,050 |
| 32 | 620 | 1,420 |
| 64 | 680 | 1,750 |
| 128 | 700 | 1,900 |

**Chunked prefill TTFT impact (50 req, 10% long-context):**

| Input length | No CF p50 | With CF p50 | No CF p95 | With CF p95 |
|-------------|-----------|------------|-----------|------------|
| 1K | 380ms | 390ms | 720ms | 480ms |
| 8K | 420ms | 430ms | 1,100ms | 620ms |
| 32K | 680ms | 720ms | 2,800ms | 890ms |

p95 improvement at 32K: 68% reduction (2,800ms → 890ms). Cannot be used with draft-model speculative decoding in v0.18.0.

**KV cache block size formula:**
```
block_size_bytes = L × H_kv × head_dim × 16 × bytes_per_element × 2 (K+V)
```
For Llama 3.3 70B (80L, 8 KV heads, 128 head_dim): ~5 MB/block BF16, ~2.5 MB/block FP8.

**KV cache pool sizing (`--gpu-memory-utilization`):**

| Utilization | Pool size | Max concurrent at 4K | Max at 32K |
|-------------|-----------|---------------------|-----------|
| 0.80 | ~8 GB | ~12 | ~2 |
| 0.90 | ~9 GB | ~16 | ~3 |
| 0.95 | ~9.5 GB | ~20 | ~4 |

**Cost impact of proper tuning:** 1,800 tok/s sustained → 4× H100 ($5,789/mo) at 40% utilization vs 2× H100 ($2,894/mo) at 85% utilization. 50% cost reduction.

---

## 6. KV Cache Optimization

**KV cache memory formula:**
```
KV_bytes = 2 × L × H_kv × D × S × B × bytes_per_element
```
L=layers, H_kv=KV heads, D=head_dim, S=seq_len, B=batch_size

**KV/token for common models at BF16:**
- Llama 3.1 8B (32L, 8 KV): ~0.131 MB/token
- Llama 3.1 70B (80L, 8 KV): ~0.327 MB/token
- Llama 3.1 405B (126L, 8 KV): ~0.516 MB/token

**KV cache memory — Llama 3.1 70B variants:**

| Context | 1 user BF16 | 8 users BF16 | 8 users FP8 KV | 8 users NVFP4 (BW) |
|---------|------------|-------------|----------------|-------------------|
| 4K | 1.3 GB | 10.7 GB | 5.3 GB | 2.7 GB |
| 32K | 10.7 GB | 85.9 GB | 42.9 GB | 21.5 GB |
| 128K | 42.9 GB | 343 GB | 171 GB | 85.9 GB |

**Stacked optimization gains (Llama 3.1 70B FP8 on H100):**

| Config | Users | KV VRAM | Notes |
|--------|-------|---------|-------|
| Naive pre-alloc, BF16 KV | 4 | ~40 GB | Baseline |
| + PagedAttention (vLLM default) | 8 | ~22 GB | 2x users |
| + FP8 KV cache | 16 | ~11 GB | 4x vs baseline |
| + Prefix caching (LMCache) | 16 | ~11 GB | TTFT win (~11s → ~1.5s) |
| + NVFP4 KV (Blackwell) | 32 | ~5.5 GB | 8x vs baseline |

**KV cache quantization knobs:**
- `--kv-cache-dtype fp8`: halves VRAM vs BF16, safe for production, H100/A100/Blackwell
- `--kv-cache-dtype nvfp4`: additional 50% vs FP8 (75% vs BF16), **Blackwell only**
- CPU offloading: `--swap-space 32`, 2-10ms swap latency, needs 64+ GB host DRAM
- Prefix caching: `--enable-prefix-caching` (zero-config in-memory), LMCache for cross-instance persistence

**Architecture-level KV reductions (free):**
- **GQA:** Llama 3 uses 8 KV heads vs 64 query heads → 8x reduction vs MHA
- **Flash Attention:** avoids materializing full attention matrix in HBM
- **MLA (DeepSeek V4/V3):** compresses KV to latent dimension, ~15-20x further reduction vs GQA

**Workload → GPU sizing profiles:**

| Profile | VRAM needed | Recommended GPU | On-demand/hr |
|---------|------------|----------------|-------------|
| 8B, 8K ctx, 16 users, FP8 KV | ~18 GB | A100 80GB | ~$1.05 |
| 70B, 32K ctx, 8 users, FP8 KV | ~113 GB | 2× H100 SXM5 | ~$4.80 |
| 70B, 128K ctx, 4 users, FP8 KV | ~156 GB | 3× H100 SXM5 | ~$7.20 |
| 70B, 32K ctx, 8 users, NVFP4 KV | ~92 GB | B200 SXM6 | ~$2.07 (spot) |
