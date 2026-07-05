# vLLM Model Runner V2 on GPU Cloud: Deploy MRV2 for Faster LLM Inference (2026)

> **Source:** https://www.spheron.network/blog/vllm-model-runner-v2-mrv2-deployment-guide/
> **Author:** Spheron Network blog, 2026

vLLM shipped a ground-up rewrite of its model execution layer. This guide covers what changed in MRV2, benchmark numbers, and how to deploy it on Spheron H100/A100 instances.

## What Changed in MRV2

### Problem with Legacy Runner

The original vLLM model runner had Python-bound execution. Every decode step required a round trip through the Python scheduler before GPU work could begin — the CPU had to finish scheduling the next batch, allocate KV cache blocks, and construct attention metadata. During that CPU handoff, the GPU was idle.

The KV cache allocator reserved memory in fixed-size blocks (default 16 tokens). If a sequence used 14 tokens in a block, 2 token slots were wasted. At scale, fragmentation ate 20-35% of available KV cache.

### GPU-Native Triton Kernels

MRV2 replaces Python-controlled kernel dispatch with Triton kernels compiled to PTX directly. Attention computation, KV cache reads, and output projection all happen without CPU-side orchestration per decode step. The kernel receives a pre-compiled execution graph and runs through it autonomously.

### Async Scheduling Architecture

MRV2 decouples CPU scheduling from GPU execution. While the GPU runs decode step for batch N, the CPU simultaneously prepares the schedule for batch N+1. In the legacy runner this was sequential: GPU finishes, CPU schedules, GPU starts. MRV2 makes it a pipeline.

### When This Shipped

MRV2 was formally announced in the official vLLM blog in March 2026. Available in vLLM v0.17+ but not the default. Enable with `VLLM_USE_V2_MODEL_RUNNER=1`.

## Performance Benchmarks

Headline numbers from the official vLLM MRV2 blog (March 2026):

| Metric | MRV1 (Legacy) | MRV2 | Delta | Hardware |
|--------|---------------|------|-------|----------|
| Output throughput (tok/s) | baseline | +56% vs baseline | +56% | Qwen3-0.6B, 1x GB200 |
| TPOT improvement | baseline | -6.3% vs baseline | -6.3% | GLM-4.7-FP8, 4x GB200 |
| GPU utilization (%) | ~71% | ~89% | +18pp | (estimated, varies by model) |
| KV cache waste | 20-35% | <12% | -23pp | (allocator improvement) |

The blog notes: "Your results on H100 hardware will differ by model and workload." Smaller models (7B-13B) may see larger percentage gains "because they were more CPU-bound in MRV1."

### Speculative Decoding with MRV2

MRV2 captures both draft model and target model decode steps into a single CUDA Graph. MRV2 also runs draft model prefill and target model decode in overlapping GPU streams. This reduces speculative decoding overhead by 15-20% compared to MRV1.

Before/after for Llama 3.3 70B FP8 on H100, batch size 4:

| Configuration | TPOT (ms) | Output tok/s |
|---------------|-----------|-------------|
| MRV2, no speculative | 43.3 | 2,155 |
| MRV1 + Eagle3 | ~22 | ~2,800 |
| MRV2 + Eagle3 | ~18 | ~3,200 |

MRV2 + Eagle3 reduces TPOT by another 18% versus MRV1 + Eagle3 at the same batch size.

## Hybrid Memory Allocator

MRV2's hybrid allocator groups layers by attention type (full attention vs sliding window) and shares block IDs within each group. KV cache memory waste drops from 20-35% to under 12%. For an 80GB H100 with 72GB available, this is roughly 12-16GB of additional KV cache space.

The `--block-size` flag is still tunable. For long-context workloads (32K+ tokens), setting `--block-size 32` or `--block-size 64` reduces per-sequence metadata overhead.

## Monitoring

MRV2 adds new Prometheus metrics:
- `vllm:num_requests_running` — sequences active in GPU pipeline
- `vllm:kv_cache_usage_perc` — hybrid allocator's view of KV cache usage (above 0.90 means fully committed)
- `vllm:num_requests_waiting` — queue depth

## Recommended Docker Invocations

Enable MRV2: `-e VLLM_USE_V2_MODEL_RUNNER=1`

Single H100, Llama 3.3 70B FP8:
```
docker run --gpus all --ipc=host -e VLLM_USE_V2_MODEL_RUNNER=1 -p 8000:8000 \
  vllm/vllm-openai:v0.17.0 \
  --model meta-llama/Llama-3.3-70B-Instruct \
  --dtype fp8 \
  --gpu-memory-utilization 0.92 \
  --max-model-len 32768 \
  --max-num-seqs 256
```

Multi-GPU with TP:
```
docker run --gpus all --ipc=host -e VLLM_USE_V2_MODEL_RUNNER=1 -p 8000:8000 \
  vllm/vllm-openai:v0.17.0 \
  --model meta-llama/Llama-3.3-70B-Instruct \
  --dtype float16 \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --max-num-seqs 512
```

MoE with EPLB (DeepSeek V3, 8x H100):
```
docker run --gpus all --ipc=host -e VLLM_USE_V2_MODEL_RUNNER=1 -p 8000:8000 \
  vllm/vllm-openai:v0.17.0 \
  --model deepseek-ai/DeepSeek-V3 \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --dtype fp8 \
  --max-model-len 32768
```

Eagle3 speculative decoding:
```
docker run --gpus all --ipc=host -e VLLM_USE_V2_MODEL_RUNNER=1 -p 8000:8000 \
  vllm/vllm-openai:v0.17.0 \
  --model meta-llama/Llama-3.3-70B-Instruct \
  --dtype fp8 \
  --gpu-memory-utilization 0.94 \
  --speculative-model yuhuili/EAGLE3-LLaMA3.3-Instruct-70B \
  --num-speculative-tokens 5
```

## Verification

Confirm MRV2 is active at startup: `docker logs <container_id> 2>&1 | grep "ModelRunner"` should output `Using ModelRunnerV2`.
