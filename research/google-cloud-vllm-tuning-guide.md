# Google Cloud: vLLM Performance Tuning Guide — Extractions

**Source:** `cloud.google.com/blog/topics/developers-practitioners/vllm-performance-tuning-the-ultimate-guide-to-xpu-inference-configuration`
**Date:** August 26, 2025
**Authors:** Eric Hanley, Brittany Rockwell (Google Cloud)

---

## Summary

This guide presents a **bottoms-up methodology** to select the best accelerator (GPU or TPU) and tune vLLM for a given model + workload + latency SLA. It walks through the full decision pipeline: gather workload parameters → calculate VRAM → identify candidate accelerators → benchmark with `auto_tune.sh` → compare cost/performance.

The core thesis: *"There is no a priori ideal setup from a cost/performance perspective; we can't say model X should always be run on accelerator Y."*

---

## 1. Workload Characterization (Inputs to Tuning)

Before any tuning, the guide requires these parameters:

| Parameter | Example value (guide) |
|-----------|----------------------|
| Model | `google/gemma-3-27b-it` |
| Precision | BF16 |
| Target requests/sec | 100 req/s |
| Average input length | 1,500 tokens |
| Average output length | 200 tokens |
| Max total sequence length | 2,000 tokens |
| Prefix cache hit rate | 50% (from application logs) |
| Latency SLA | P99 E2E < 10,000 ms |

These parameters go into the `auto_tune.sh` script and the HBM Calculator.

---

## 2. VRAM Calculation

**Formula:**
```
Required xPU memory = model_weight + non_torch_memory + pytorch_activation_peak_memory + (kv_cache_memory_per_batch × batch_size)
```

- `model_weight` = num_params × bytes_per_param (2 for BF16)
- `non_torch_memory` ≈ ~1 GB buffer for overhead
- `pytorch_activation_peak_memory` = intermediate activations
- `kv_cache_memory_per_batch` = KV cache per sequence

A Colab HBM Calculator is provided:
- [Colab: HBM Calculator](https://colab.research.google.com/github/ericehanley/rightsize-vllm/blob/main/HBM_Calculator.ipynb)

**Result for gemma-3-27b-it at BF16 with 1,500 in / 200 out:** minimum ~57 GB VRAM with batch size 1. Realistic batch sizes (128-512) push this much higher.

**Implication:** Model cannot fit on a single TPU v5e chip (16 GB) or v6e chip (32 GB). Tensor parallelism required for TPUs.

---

## 3. Candidate Accelerator Identification

The guide evaluates:

| Candidate | Accelerators | Total VRAM | TP setting |
|-----------|-------------|-----------|------------|
| g2-standard-48 | 4× GPU (GDDR6) | 96 GB | TP=4 |
| a2-ultragpu-1g | 1× GPU (HBM) | 80 GB | TP=1 |
| a3-highgpu-1g | 1× GPU (HBM) | 80 GB | TP=1 |
| TPU v5e (v5litepod-8) | 8 chips (16 GB each) | 128 GB | TP=8 |
| TPU v6e/Trillium (v6e-4) | 4 chips (32 GB each) | 128 GB | TP=4 |

**Key note on TP and TPUs:** Tensor parallelism adds inter-accelerator communication overhead that hurts latency. v6e-4 pays a performance penalty for this (4 chips needed), while single-GPU instances do not.

---

## 4. The `auto_tune.sh` Script (Built into vLLM)

This is the guide's main contribution for our project. The script lives at `vllm/benchmarks/auto_tune/auto_tune.sh` in the vLLM repo.

**What it does:**

1. Downloads the model
2. Starts a vLLM server at `gpu_memory_utilization=0.98`
3. If CUDA OOM occurs, decreases utilization by 1% until stable
4. For each permutation of `num_seqs_list` × `num_batched_tokens_list`:
   - Spins up a server
   - Benchmarks with infinite request rate first
   - If P99 latency exceeds `MAX_LATENCY_ALLOWED_MS`, iteratively decreases request rate until SLA is met
   - Records the highest sustainable throughput at the given latency
5. Outputs results to `result.txt`

**Configuration parameters set in the script:**

| Parameter | Meaning | Example |
|-----------|---------|---------|
| `MODEL` | HuggingFace model name | `google/gemma-3-27b-it` |
| `SYSTEM` | `GPU` or `TPU` | `GPU` |
| `TP` | Tensor parallelism size | 1 (GPU) or 4 (TPU) |
| `INPUT_LEN` | Average input tokens | 1500 |
| `OUTPUT_LEN` | Average output tokens | 200 |
| `MAX_MODEL_LEN` | Max total sequence length | 2000 |
| `MIN_CACHE_HIT_PCT` | Prefix cache hit % estimate | 50 |
| `MAX_LATENCY_ALLOWED_MS` | P99 E2E latency SLA | 10000 |
| `NUM_SEQS_LIST` | Values of `--max-num-seqs` to sweep | `"128 256"` |
| `NUM_BATCHED_TOKENS_LIST` | Values of `--max-num-batched-tokens` to sweep | `"512 1024 2048"` |

**Auto-search for `gpu_memory_utilization`:** The script starts at 0.98 and backs off by 1% increments on OOM until the server starts. This is the key mechanism for finding the maximum safe memory utilization.

**TPU-specific troubleshooting:** TPU engine compilation can take >10 minutes. The script's health-check loop (default 10s sleep × 60 = 10 min timeout) may need adjustment to 30s sleep for TPUs.

---

## 5. Benchmark Results (Example)

### GPU candidate (anonymized, single accelerator)

Best result: `max_num_seqs=256, max_num_batched_tokens=512`

```
request_rate: 6 req/s   (max sustainable within 10s P99 SLA)
e2el: 7612.31 ms        (P99 latency at this rate)
throughput: 4.17 req/s  (actual processed, not sent)
```

### TPU v6e-4 (Trillium)

Best result: `max_num_seqs=256, max_num_batched_tokens=512`

```
request_rate: 9 req/s   (max sustainable within 10s P99 SLA)
e2el: 8423.40 ms        (P99 latency at this rate)
throughput: 5.63 req/s  (actual processed)

Detailed metrics for this run:
  Mean TTFT: 178.27 ms
  Median TTFT: 152.43 ms
  P99 TTFT: 379.75 ms
  Mean TPOT: 37.28 ms
  P99 TPOT: 41.47 ms
  Mean E2EL: 7,597.10 ms
  P99 E2EL: 8,423.40 ms
  Output token throughput: 1,126.50 tok/s
  Total token throughput: 9,569.63 tok/s
```

---

## 6. Cost-Performance Comparison

**Scaling to 100 req/s target:**

| Metric | GPU candidate | TPU v6e-4 |
|--------|--------------|-----------|
| Per-instance throughput | 4.17 req/s | 5.63 req/s |
| Instances needed (100 req/s) | 24 | 18 |
| Spot price/hr per unit | $2.25 | $2.24 (4 chips × $0.56) |
| Total spot cost/hr | $54.00 | $40.32 |
| Monthly cost (730h) | ~$39,400 | ~$29,400 |
| Performance-per-dollar | 0.08 req/s/$-hr | 0.14 req/s/$-hr |

**Result:** TPU v6e-4 delivers ~1.75x better performance-per-dollar for this specific workload. However, the guide explicitly caveats that different workload parameters (input/output length, prefix cache rate, latency SLA) could flip this result.

---

## 7. Relevance to auto-vllm

1. **The `auto_tune.sh` approach is the closest production implementation** to what auto-vllm's Phase 1 aims to do: given model + workload parameters, sweep key knobs (`--max-num-seqs`, `--max-num-batched-tokens`, `--gpu-memory-utilization`) and measure throughput under a latency constraint.

2. **The script already exists in vLLM** at `benchmarks/auto_tune/auto_tune.sh`. This could serve as a reference implementation or a building block for auto-vllm's recipe discovery.

3. **Workload characterization is the prerequisite** — the guide requires the user to specify input length, output length, prefix cache hit rate, and latency SLA before tuning begins. This confirms our research finding that recipes must be workload-parameterized, not universal.

4. **Prefix cache hit rate matters** — the guide treats `MIN_CACHE_HIT_PCT` as a tuning parameter (not a fixed assumption), acknowledging that it changes memory/latency calculations.

5. **The search space is small but effective** — only two parameters are swept (`max_num_seqs`, `max_num_batched_tokens`) with 2-3 values each, plus the auto-search on `gpu_memory_utilization`. This suggests a narrow but high-impact search space.

6. **Latency-constrained optimization** — the script optimizes for throughput *given a latency cap*, not raw throughput. This matches real production requirements.

7. **TPU support** — vLLM's `auto_tune.sh` already handles both GPU and TPU, with different system types, TP settings, and timeout adjustments. This confirms our project should not be GPU-only.

8. **Cost-per-dollar as the final decision metric** — the guide's conclusion is based on `req/s per dollar-hour`, not absolute throughput. This matches auto-vllm's goal of ranking configurations by cost-effectiveness.
