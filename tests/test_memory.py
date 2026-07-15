from auto_recipe.memory import (
    get_gpu_vram,
    estimate_vram,
    check_fit,
    get_model_card,
    ModelCard,
    GPU_SPECS,
)


def test_get_gpu_vram_lookup():
    assert get_gpu_vram("H100") == 80
    assert get_gpu_vram("A100") == 80
    assert get_gpu_vram("RTX_4090") == 24


def test_get_gpu_vram_partial_match():
    assert get_gpu_vram("NVIDIA H100 80GB") == 80
    assert get_gpu_vram("RTX 4090") == 24


def test_get_gpu_vram_unknown():
    assert get_gpu_vram("Fake_GPU") is None


def test_estimate_vram_7b():
    card = ModelCard(
        total_params_b=7, active_params_b=7, is_moe=False,
        num_layers=32, hidden_size=4096, intermediate_size=11008,
        kv_heads=32, head_dim=128, vocab_size=32000, max_seq_len=8192,
    )
    v = estimate_vram(card, dtype="fp16", ctx_len=8192, batch_size=1)
    assert v.weights_gb == 14.0
    assert v.kv_cache_gb > 0
    assert v.total_gb > v.weights_gb


def test_estimate_vram_70b():
    card = ModelCard(
        total_params_b=70, active_params_b=70, is_moe=False,
        num_layers=80, hidden_size=8192, intermediate_size=28672,
        kv_heads=8, head_dim=128, vocab_size=128000, max_seq_len=131072,
    )
    v = estimate_vram(card, dtype="fp16", ctx_len=32768, batch_size=1)
    assert v.weights_gb == 140.0
    assert v.kv_cache_gb > 0


def test_check_fit_fits():
    result = check_fit("meta-llama/Llama-3.2-1B", "H100", ctx_len=4096)
    assert result.fits
    assert result.min_gpus == 1


def test_check_fit_too_big():
    result = check_fit("deepseek-ai/DeepSeek-R1", "H100", ctx_len=4096)
    assert not result.fits


def test_check_fit_moe_detection():
    card = get_model_card("deepseek-ai/DeepSeek-R1")
    assert card.is_moe


def test_model_card_from_config():
    card = get_model_card("meta-llama/Llama-3.2-1B")
    assert card.total_params_b > 0
    assert not card.is_moe
    assert card.num_layers > 0
