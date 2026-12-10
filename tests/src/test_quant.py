from __future__ import annotations

import math

import pytest
import torch

from src.quant import QuantConfig, dequantize_unpack_4bit, quantize_pack_4bit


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
