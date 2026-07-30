# vLLM Optimization Levels Design

Source: https://docs.vllm.ai/en/stable/design/optimization_levels/
Date fetched: 2026-07-28

---

## Overview

vLLM provides 4 optimization levels (`-O0` through `-O3`) that trade off startup time for performance. All defaults can be achieved by manually setting the underlying flags; user-set flags take precedence.

## CLI and Python API Usage

```bash
# CLI
vllm serve RedHatAI/Llama-3.2-1B-FP8 -O1

# Python API
from vllm.entrypoints.llm import LLM
llm = LLM(
    model="RedHatAI/Llama-3.2-1B-FP8",
    optimization_level=2  # equivalent to -O2
)
```

## Level Details

### `-O0`: No Optimization
Fastest startup — no autotuning, no compilation, no cudagraphs. Good for initial development and debugging.

**Settings:**
- `-cc.cudagraph_mode=NONE`
- `-cc.mode=NONE` (also results in `-cc.custom_ops=["none"]`)
- `-cc.pass_config.fuse_...=False` (all fusions disabled)
- `--kernel-config.enable_flashinfer_autotune=False`

### `-O1`: Fast Optimization
Prioritizes fast startup but enables basic optimizations like compilation and cudagraphs. Good balance for development scenarios.

**Settings** (adds on top of `-O0`):
- `-cc.cudagraph_mode=PIECEWISE`
- `-cc.mode=VLLM_COMPILE`
- `--kernel-config.enable_flashinfer_autotune=True`

**Fusions:**
- `-cc.pass_config.fuse_norm_quant=True`*
- `-cc.pass_config.fuse_act_quant=True`*
- `-cc.pass_config.fuse_act_padding=True`†
- `-cc.pass_config.fuse_mla_dual_rms_norm=True`†

\* These fusions are only enabled when either op uses a custom kernel, otherwise Inductor fusion is better.
† These fusions are ROCm-only and require AITER.

### `-O2`: Full Optimization (Default)
Prioritizes performance at the expense of additional startup time. Recommended for production workloads — hence the default. Fusions may take longer due to additional compile ranges.

**Settings** (adds on top of `-O1`):
- `-cc.cudagraph_mode=FULL_AND_PIECEWISE`
- `-cc.pass_config.fuse_allreduce_rms=True`
- `-cc.pass_config.fuse_rope_kvcache=True`†

† ROCm-only, requires AITER.

### `-O3`: Aggressive Optimization
Currently equal to `-O2`. May include additional time-consuming or experimental optimizations in the future.

---

## Troubleshooting

1. **Startup time too long**: Use `-O0` or `-O1`
2. **Compilation errors**: Use `debug_dump_path` for debugging info
3. **Performance issues**: Ensure using `-O2` for production`
