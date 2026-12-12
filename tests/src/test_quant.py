from __future__ import annotations

import math

import pytest
import torch

from src.models import build_model
from src.quant import (
    QuantConfig,
    build_param_layout,
    compress_vector,
    decompress_vector,
    dequantize_unpack_4bit,
    quantize_pack_4bit,
)


def test_quant_config_validation_and_properties() -> None:
    cfg = QuantConfig(enabled=True, bits=4, block_size=64, error_feedback=True, verify_tol_floor=0.25)
    cfg.validate()
    assert cfg.num_blocks(0) == 0
    assert cfg.wire_bytes(0) == 0
    assert cfg.compression_ratio(0) == 1.0

    # Exact ResNet-18 (11,181,642 params) wire budget at B=64 -> ~6.29 MB (~7.11x).
    n_res = 11_181_642
    assert cfg.wire_bytes(n_res) == 6_289_708
    assert math.isclose(cfg.compression_ratio(n_res), 7.1111, rel_tol=1e-3)

    with pytest.raises(ValueError, match="bits"):
        QuantConfig(bits=8).validate()
    with pytest.raises(ValueError, match="block_size"):
        QuantConfig(block_size=8).validate()
    with pytest.raises(ValueError, match="power of 2"):
        QuantConfig(block_size=48).validate()
    with pytest.raises(ValueError, match="verify_tol_floor"):
        QuantConfig(verify_tol_floor=-0.1).validate()


def test_quantize_unpack_roundtrip_exactness_and_precision() -> None:
    cfg = QuantConfig(enabled=True, bits=4, block_size=64)
    torch.manual_seed(123)

    for n in (0, 1, 17, 64, 65, 1001, 50_000):
        vec = torch.randn(n, dtype=torch.float32) * 0.05
        wire, rec = quantize_pack_4bit(vec, cfg)
        assert wire.dtype == torch.uint8
        assert wire.numel() == cfg.wire_bytes(n)
        assert rec.shape == (n,)
        dequant = dequantize_unpack_4bit(wire, n, cfg)
        assert torch.equal(rec, dequant)
        if n >= 1001:
            cos = float(torch.dot(dequant, vec) / (dequant.norm() * vec.norm()))
            assert cos > 0.99

    # All-zero, constant-block, and tiny 1e-6 tensors preserve accuracy without FP16 underflow.
    zeros = torch.zeros(130, dtype=torch.float32)
    w_z, r_z = quantize_pack_4bit(zeros, cfg)
    assert torch.equal(r_z, zeros)
    assert torch.equal(dequantize_unpack_4bit(w_z, 130, cfg), zeros)

    const_blk = torch.full((128,), 0.25, dtype=torch.float32)
    w_c, r_c = quantize_pack_4bit(const_blk, cfg)
    d_c = dequantize_unpack_4bit(w_c, 128, cfg)
    assert torch.equal(r_c, d_c)
    assert torch.allclose(d_c, const_blk, atol=1e-4)

    base = torch.randn(2048, dtype=torch.float32)
    tiny = base * 1e-6
    _, r_b = quantize_pack_4bit(base, cfg)
    w_t, r_t = quantize_pack_4bit(tiny, cfg)
    d_t = dequantize_unpack_4bit(w_t, 2048, cfg)
    assert torch.equal(r_t, d_t)
    rel_err_base = float((r_b - base).norm() / base.norm())
    rel_err_tiny = float((d_t - tiny).norm() / tiny.norm())
    assert math.isclose(rel_err_tiny, rel_err_base, rel_tol=1e-4)
    assert rel_err_tiny < 0.12


def test_dequantize_unpack_validates_dtype_length_and_param_count() -> None:
    cfg = QuantConfig(enabled=True, bits=4, block_size=64)
    wire, _ = quantize_pack_4bit(torch.randn(128, dtype=torch.float32), cfg)

    with pytest.raises(ValueError, match="param_count"):
        dequantize_unpack_4bit(wire, -1, cfg)
    with pytest.raises(ValueError, match="uint8"):
        dequantize_unpack_4bit(wire.to(torch.int32), 128, cfg)
    with pytest.raises(ValueError, match="wire bytes"):
        dequantize_unpack_4bit(wire[:-1], 128, cfg)
    with pytest.raises(ValueError, match="wire bytes"):
        dequantize_unpack_4bit(torch.cat([wire, torch.zeros(4, dtype=torch.uint8)]), 128, cfg)
    with pytest.raises(ValueError, match="wire bytes"):
        dequantize_unpack_4bit(torch.zeros(1, dtype=torch.uint8), 0, cfg)


def test_v2_preserve_small_tensors_q8_topk_and_analytical_rms() -> None:
    torch.manual_seed(77)
    model = build_model("cnn2x2_gn")
    layout = build_param_layout(model, preserve_max_numel=4096)
    n = layout.param_count
    assert layout.small_numel > 0 and layout.large_numel > 0

    # Construct a vector with 100x scale disparity across layers to test cross-layer dynamic-range preservation.
    vec = torch.randn(n, dtype=torch.float32) * 0.001
    l0_s, l0_e = layout.large_slices[0]
    vec[l0_s:l0_e] *= 100.0
    s0_s, s0_e = layout.small_slices[0]
    vec[s0_s:s0_e] = torch.linspace(-0.002, 0.002, s0_e - s0_s)

    cfg_flat = QuantConfig(enabled=True, mode="block_q4", bits=4, block_size=64, preserve_small_tensors=False)
    cfg_pl = QuantConfig(
        enabled=True, mode="block_q4", bits=4, block_size=64, preserve_small_tensors=True, analytical_verify_bound=True
    )
    w_flat, r_flat = compress_vector(vec, cfg_flat)
    w_pl, r_pl = compress_vector(vec, cfg_pl, layout=layout)
    d_pl, rms_pl = decompress_vector(w_pl, n, cfg_pl, layout=layout)
    assert torch.equal(r_pl, d_pl)
    # Small 1D/bias slice is bit-exact FP32 under preserve_small_tensors=True.
    assert torch.equal(d_pl[s0_s:s0_e], vec[s0_s:s0_e])
    # Per-layer scaling strictly lowers error on the small-magnitude layer compared with flat global amax.
    last_s, last_e = layout.large_slices[-1]
    err_flat = float((r_flat[last_s:last_e] - vec[last_s:last_e]).norm().item())
    err_pl = float((d_pl[last_s:last_e] - vec[last_s:last_e]).norm().item())
    assert err_pl < err_flat
    # Analytical RMS bound closely tracks true quantization L2 error.
    true_err = float((d_pl - vec).norm().item())
    assert 0.5 * true_err < rms_pl < 2.0 * true_err

    # 8-bit block quantization roundtrip and superior precision.
    cfg_q8 = QuantConfig(enabled=True, mode="block_q8", bits=8, block_size=64, preserve_small_tensors=True)
    cfg_q8.validate()
    w_q8, r_q8 = compress_vector(vec, cfg_q8, layout=layout)
    d_q8, rms_q8 = decompress_vector(w_q8, n, cfg_q8, layout=layout)
    assert torch.equal(r_q8, d_q8)
    assert float((d_q8 - vec).norm().item()) < 0.1 * true_err
    assert rms_q8 < 0.2 * rms_pl

    # Top-k sparsification matches flat block_q4 wire budget and reconstructs exact sparse vector.
    cfg_tk = QuantConfig(enabled=True, mode="topk", bits=4)
    cfg_tk.validate()
    assert cfg_tk.wire_bytes(n) <= cfg_flat.wire_bytes(n)
    w_tk, r_tk = compress_vector(vec, cfg_tk)
    d_tk, rms_tk = decompress_vector(w_tk, n, cfg_tk)
    assert torch.equal(r_tk, d_tk)
    assert rms_tk == 0.0
    assert int((d_tk != 0.0).sum().item()) == cfg_tk.topk_count(n)

    # Corrupt out-of-range Top-k index yields NaN rather than crashing.
    bad_tk = w_tk.clone()
    bad_tk[4:8] = torch.tensor([n + 5], dtype=torch.int32).view(torch.uint8)
    d_bad, _ = decompress_vector(bad_tk, n, cfg_tk)
    assert not bool(torch.isfinite(d_bad).all().item())
