# NVIDIA Megatron Bridge — Auto Recipe Skill

**Source:** https://docs.nvidia.com/nemo/megatron-bridge/nightly/skills/nemo-mbridge-recipe-recommender/SKILL.html

**What it is:** An agent skill for Megatron Bridge (NeMo training framework) that indexes every shipped recipe and helps users pick the right starting config, adjust parallelism, and avoid common pitfalls.

---

## What the source says (no interpretation)

### Purpose
This skill indexes every shipped recipe and helps users pick the right starting config, adjust parallelism, and avoid common pitfalls.

### How to use the skill
1. Ask the user for: model name/size, GPU count & type, training goal (pretrain/SFT/PEFT), and sequence length (if non-default).
2. Look up the best-match recipe in the index.
3. Recommend the recipe function name + entry-point command.
4. Provide adjustment advice (parallelism resizing, batch tuning, pitfalls).

### First answer checklist
1. Distinguish **library recipes** (functional training, `src/megatron/bridge/recipes/`, use `run_recipe.py`) from **benchmark recipes** (throughput benchmarks, `src/megatron/bridge/perf_recipes/`, use `train.sh`).
2. For first-time Bridge smoke test, recommend `llama3_8b_pretrain_config` with mock data.
3. For SFT, select a finetuning preset (`--dataset squad` or `--dataset tulu3`); for pretrain use `--dataset mock`. Do not pair mock with SFT/PEFT.
4. After recipe + dataset, give required resizing rules: TP must divide `num_key_value_heads`, keep TP within one node, enable SP when TP>1, configure CP for long context, reduce `micro_batch_size` first on OOM.
5. State whether each override changes the convergence contract or only execution/performance.

### Configuration layers and change control
**Convergence configuration** (changes create new experiment): checkpoint, dataset, tokenizer, masking/packing, sequence length, global batch, loss, optimizer/LR/schedule, precision, PEFT adapters, MoE routing policy.

**Execution/performance configuration** (preserves objective): hardware count/topology, TP/PP/VP/CP/EP/ETP/DP/SP, recompute/offload, distributed optimizer/FSDP, communication overlap, fusions, attention backends, CUDA graphs, checkpoint I/O, MoE transport (all-to-all/DeepEP/HybridEP).

Mock data, forced balancing, and timing-only schedules are benchmark-only shortcuts — their losses and checkpoints are not convergence evidence.

### Recipe types
- **Library recipes**: Self-contained Python functions in `src/megatron/bridge/recipes/` returning `ConfigContainer`. Named by convention: `<model>_<size>_<mode>_config`.
- **Benchmark recipes**: Same Python function format but in `src/megatron/bridge/perf_recipes/<family>/<hardware>/<model>.py`. Named with GPU count and hardware encoded (e.g., `llama3_8b_pretrain_8gpu_h100_bf16_config`). Designed for upper-bound throughput measurements, not production training.

### Recipe index coverage
Library recipes exist for: Llama 2/3/3.1 (8B-405B), Qwen2/2.5/3 (dense + MoE), Qwen3-Next, DeepSeek V2/V3, GLM-4.5, Gemma 2/3, NemotronH/Nemotron, Moonlight, OLMoE, Ministral3, GPT-OSS, Kimi K2, multiple VLM families, and diffusion models (Wan, Flux).

Benchmark recipes span: Llama 3/3.1 (8B-405B), DeepSeek V3, Qwen3 MoE, Qwen3-VL, Kimi K2, NemotronH, GPT-OSS — across H100, B200, B300, GB200, GB300, R100.

### Decision tree

```
User wants to train a model
│
├─ Know the model name?
│   ├─ Yes → Look up in Library Recipe Index
│   │   ├─ Has a recipe for their size + mode? → Use it directly
│   │   └─ No exact match? → Use closest size, adjust parallelism
│   └─ No → Ask for model name, size, and HF model ID
│
├─ What's the training goal?
│   ├─ Pretrain → Use *_pretrain_config
│   ├─ SFT (full fine-tune) → Use *_sft_config
│   └─ PEFT (LoRA/DoRA) → Use *_peft_config (lowest GPU requirement)
│
├─ How many GPUs?
│   ├─ 1 GPU → Only PEFT recipes work (TP=1, PP=1)
│   ├─ 8 GPUs (1 node) → Most 8B–16B models, small MoE (EP=8)
│   ├─ 16–64 GPUs → 70B dense, medium MoE
│   └─ 128+ GPUs → 405B+, large MoE (DeepSeek V3, Kimi K2)
│
├─ Want throughput benchmarks?
│   ├─ Yes → Use benchmark recipes (perf_recipes/)
│   │   ├─ Exact exported recipe → train.sh --recipe <exact name>
│   │   └─ Selector/specialized workflow → setup_experiment.py
│   └─ No → Use library recipes (run_recipe.py)
│
└─ Long context?
    ├─ > 8K → Need CP, check *_16k / *_64k / *_128k variants
    └─ ≤ 8K → Default recipes work
```

### Parallelism resizing rules
1. TP must divide `num_key_value_heads` (GQA constraint).
2. TP should stay within a single node (NVLink); >8 requires inter-node NVLink (GB200 NVL72).
3. Minimize PP (pipeline bubbles); use VP to mitigate.
4. EP doesn't reduce dense-layer memory; for MoE OOM, increase EP first, not TP.
5. SP should be True whenever TP > 1.
6. CP requires all-to-all or ring attention; for GQA models, hierarchical CP allows CP > num_kv_heads.
7. Dense and expert meshes overlap: minimum world = PP × max(TP × CP, EP × ETP). DP and EDP must be integral; expert count must divide EP.

### Pitfalls
- TP > num_kv_heads → crash
- PP without VP → poor throughput
- EP too low for large MoE → OOM
- CUDA graphs + packed sequences → assertion failure
- Long context without CP → OOM on activations
- MoE `overlap_grad_reduce` on H100 → may hurt throughput
- FSDP + TP > 1 on H100 → possible comm bottleneck

---

## Decision Pipeline Comparison

| Dimension | NVIDIA Megatron Bridge | Our auto-recipe (auto-vllm) |
|---|---|---|
| **Domain** | Training (pretrain/SFT/PEFT) | Inference serving (vLLM) |
| **Core approach** | Index lookup + parallelism adjustment + human recommendation | Scrape + heuristic variant generation + empirical benchmarking |
| **Configuration source** | Curated Python functions per model/hardware (human-maintained) | Scraped YAML from recipes.vllm.ai + heuristic overrides |
| **Hardware handling** | Human-encoded GPU count in recipe name (e.g., `_8gpu_h100_`); user selects closest match | Auto-detect GPU type/VRAM via `check_fit` |
| **Personalization** | User picks closest recipe + manually resizes parallelism | Auto-generates candidates + benchmarks every variant on user's hardware |
| **Optimization method** | Rule-based parallelism adjustment rules | Empirical: deploy → benchmark → rank → refine loop |
| **Quality validation** | Convergence contract tracking (train loss sentinels) | Optional lm-eval accuracy check |
| **Decision tree shape** | Branching (~6 questions, model→goal→GPUs→benchmark→context) | Linear pipeline (scrape→generate→benchmark→rank) |
| **Maturity of config model** | Very mature: clearly separates convergence knobs from execution knobs | Simple heuristic list (4 heuristics); no convergence model |
| **MoE handling** | EP-centric with detailed overlap/transport rules (HybridEP, all-to-all, DeepEP) | Single `moe-backend grouped` flag heuristic |
| **Parallelism model** | Full multiaxial: TP/PP/CP/EP/VP/SP/ETP with composability rules | None currently (vLLM handles parallelism internally) |
| **Recipe granularity** | One recipe per (model, size, mode, GPU count, hardware type) combination | One recipe per (provider, model) from community catalog |
| **Refinement strategy** | Manual parallelism resizing by user | Automatic: benchmark → pick best → apply more heuristics → check 5% improvement threshold |
| **Benchmark approach** | Pre-benchmarked "canonical" throughput numbers per recipe | Run benchmarks fresh on user's hardware each time |
| **Scale** | Multi-node (1-2048 GPUs), Slurm clusters | Single-node (1-8 GPUs), Docker |
| **Key strength** | Deep parallelism expertise encoded as rules; trustable convergence semantics | Empirical personalization; finds what actually works on your exact hardware |

### Key takeaways for auto-recipe

1. **Config layer separation**: NVIDIA's distinction between "convergence" and "execution" knobs is valuable. For inference, we could separate "correctness" flags (precision, quantization) from "performance-only" flags (batching, scheduling, memory). Changes to correctness flags should trigger eval validation.

2. **Parallelism composability rules**: Their TP/PP/CP/EP rules (GQA constraints, intra-node TP limits, mesh overlap formula) could inform how we generate vLLM parallelism variants if we ever target multi-node.

3. **Recipe naming convention**: Encoding hardware in recipe names (as they do) makes recipe selection explicit. We could adopt this when scraping + annotating from recipes.vllm.ai.

4. **Pitfall cataloging**: Their structured pitfalls table (symptom → fix) is a model we should emulate in our report output.

5. **Key difference**: Their approach is fundamentally *curatorial* (index existing recipes, help user pick) while ours is *generative + empirical* (create variants, test them, rank results). These are complementary — we could adopt their config-layer sophistication while keeping our empirical loop.
