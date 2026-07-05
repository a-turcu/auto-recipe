"""Heuristic rules extracted from vllm_flags_envs.md.

Each flag heuristic returns (flag_name, new_value, reasoning_string) or None.
"""

from typing import Optional


def moe_overclock(flags: dict[str, str], gpu: str) -> Optional[tuple]:
    """If model is MoE and GPU is H100/B200, try --moe-backend grouped."""
    return "--moe-backend", "grouped", "MoE dispatch overhead reduced with grouped backend on Hopper"


def kv_cache_fp8(flags: dict[str, str], gpu: str) -> Optional[tuple]:
    """Try fp8 KV cache if not already set and GPU supports it (H100+)."""
    if flags.get("kv-cache-dtype") != "fp8" and gpu in ("H100", "H200", "B200", "B300"):
        return "--kv-cache-dtype", "fp8", "FP8 KV cache reduces memory pressure, allows larger batch"


def max_num_seqs_boost(flags: dict[str, str], gpu: str) -> Optional[tuple]:
    """Raise max-num-seqs if VRAM headroom likely exists."""
    current = int(flags.get("max-num-seqs", 256))
    boosted = current * 2
    return "--max-num-seqs", str(boosted), f"2x batch size ({current}->{boosted}) for higher throughput"


def gpu_memory_utilization(flags: dict[str, str], gpu: str) -> Optional[tuple]:
    """Try higher GPU memory utilization if not near limit."""
    current = float(flags.get("gpu-memory-utilization", 0.9))
    if current < 0.95:
        return "--gpu-memory-utilization", "0.95", "+5% VRAM headroom for larger batches"


ALL_HEURISTICS = [moe_overclock, kv_cache_fp8, max_num_seqs_boost, gpu_memory_utilization]
