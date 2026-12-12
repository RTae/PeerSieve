from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn

VALID_QUANT_MODES = ("block_q4", "block_q8", "topk")


@dataclass(frozen=True)
class ParamLayout:
    """Deterministic parameter slice layout separating tiny sensitive tensors from large weight tensors."""

    param_count: int
    small_slices: tuple[tuple[int, int], ...]
    large_slices: tuple[tuple[int, int], ...]

    @property
    def small_numel(self) -> int:
        """Return total number of scalar parameters preserved unquantized in FP32."""
        return sum(end - start for start, end in self.small_slices)

    @property
    def large_numel(self) -> int:
        """Return total number of scalar parameters compressed with per-tensor block quantization."""
        return sum(end - start for start, end in self.large_slices)


def build_param_layout(model: nn.Module, preserve_max_numel: int = 4096) -> ParamLayout:
    """Build a deterministic ParamLayout from model.parameters() with zero wire metadata overhead.

    Args:
        model: PyTorch module whose flattened parameter order matches model_to_vector(model).
        preserve_max_numel: Tensors with ndim <= 1 or numel <= this threshold stay exact in FP32.

    Returns:
        ParamLayout partitioning [0, param_count) into small (FP32) and large (per-tensor quantized) slices.
    """
    small: list[tuple[int, int]] = []
    large: list[tuple[int, int]] = []
    offset = 0
    for param in model.parameters():
        numel = int(param.numel())
        if numel <= 0:
            continue
        sl = (offset, offset + numel)
        if param.ndim <= 1 or numel <= preserve_max_numel:
            small.append(sl)
        else:
            large.append(sl)
        offset += numel
    return ParamLayout(param_count=offset, small_slices=tuple(small), large_slices=tuple(large))


@dataclass
class QuantConfig:
    """Configuration for block quantization (4-bit / 8-bit) and Top-k compression with error feedback."""

    enabled: bool = False
    bits: int = 4
    block_size: int = 64
    error_feedback: bool = True
    verify_tol_floor: float = 0.25
    mode: str = "block_q4"
    preserve_small_tensors: bool = False
    analytical_verify_bound: bool = False
    analytical_verify_sigma: float = 2.0
    topk_ratio: float = 0.0

    def validate(self) -> None:
        """Check that all compression configuration fields have valid values.

        Returns:
            None.
        """
        if self.mode not in VALID_QUANT_MODES:
            raise ValueError(f"Unknown quant mode {self.mode!r}; expected one of {VALID_QUANT_MODES}.")
        if self.mode == "block_q4" and self.bits != 4:
            raise ValueError(f"quant bits must be 4 for mode='block_q4', got {self.bits}.")
        if self.mode == "block_q8" and self.bits != 8:
            raise ValueError(f"quant bits must be 8 for mode='block_q8', got {self.bits}.")
        if self.mode in {"block_q4", "block_q8"}:
            if self.block_size < 16 or (self.block_size & (self.block_size - 1)) != 0:
                raise ValueError(f"quant block_size must be a power of 2 >= 16, got {self.block_size}.")
        if self.verify_tol_floor < 0.0:
            raise ValueError(f"quant verify_tol_floor must be >= 0.0, got {self.verify_tol_floor}.")
        if self.analytical_verify_sigma <= 0.0:
            raise ValueError(f"quant analytical_verify_sigma must be > 0.0, got {self.analytical_verify_sigma}.")
        if not (0.0 <= self.topk_ratio <= 1.0):
            raise ValueError(f"quant topk_ratio must be in [0.0, 1.0], got {self.topk_ratio}.")

    def num_blocks(self, param_count: int) -> int:
        """Return the number of blocks needed to cover param_count parameters.

        Args:
            param_count: Total number of scalar parameters in one vector.

        Returns:
            Number of contiguous blocks of size block_size (0 when param_count <= 0).
        """
        if param_count <= 0:
            return 0
        return (param_count + self.block_size - 1) // self.block_size

    def topk_count(self, param_count: int) -> int:
        """Return the number of (index, value) coordinates kept in Top-k sparsification mode.

        When topk_ratio == 0.0, automatically matches the flat block_q4 wire byte budget.

        Args:
            param_count: Total number of scalar parameters in one vector.

        Returns:
            Integer k in [0, param_count].
        """
        if param_count <= 0:
            return 0
        if self.topk_ratio > 0.0:
            return max(1, min(param_count, int(math.ceil(param_count * self.topk_ratio))))
        q4_blocks = self.num_blocks(param_count)
        q4_bytes = 4 + q4_blocks * 4 + (q4_blocks * self.block_size) // 2
        return max(1, min(param_count, (q4_bytes - 4) // 8))

    def _block_payload_bytes(self, numel: int, bits: int) -> int:
        """Return serialized wire bytes for one block-quantized slice (4B scale + metadata + codes)."""
        if numel <= 0:
            return 0
        nb = self.num_blocks(numel)
        code_bytes = (nb * self.block_size) // 2 if bits == 4 else (nb * self.block_size)
        return 4 + nb * 4 + code_bytes

    def wire_bytes(self, param_count: int, layout: ParamLayout | None = None) -> int:
        """Return serialized wire byte count for one compressed vector.

        Args:
            param_count: Total number of scalar parameters in one vector.
            layout: Optional ParamLayout used when preserve_small_tensors is True.

        Returns:
            Serialized byte size of one compressed vector.
        """
        if param_count <= 0:
            return 0
        if self.mode == "topk":
            k = self.topk_count(param_count)
            return 4 + k * 8
        bits = 4 if self.mode == "block_q4" else 8
        if self.preserve_small_tensors and layout is not None:
            if layout.param_count != param_count:
                raise ValueError(f"Layout param_count {layout.param_count} != {param_count}.")
            total = layout.small_numel * 4
            for start, end in layout.large_slices:
                total += self._block_payload_bytes(end - start, bits)
            return total
        return self._block_payload_bytes(param_count, bits)

    def compression_ratio(self, param_count: int, layout: ParamLayout | None = None) -> float:
        """Return FP32-to-compressed wire ratio for a vector of length param_count.

        Args:
            param_count: Total number of scalar parameters in one vector.
            layout: Optional ParamLayout used when preserve_small_tensors is True.

        Returns:
            Ratio of uncompressed FP32 bytes to compressed wire bytes.
        """
        if param_count <= 0:
            return 1.0
        return (param_count * 4) / float(self.wire_bytes(param_count, layout=layout))


@torch.no_grad()
def _quantize_pack_slice(
    flat: torch.Tensor,
    block_size: int,
    bits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 1D FP32 slice into 4-bit or 8-bit asymmetric blocks with global FP32 max scale."""
    n = int(flat.numel())
    n_blocks = (n + block_size - 1) // block_size
    padded_n = n_blocks * block_size
    code_bytes = (padded_n // 2) if bits == 4 else padded_n
    total_bytes = 4 + n_blocks * 4 + code_bytes
    if n == 0:
        return (
            torch.empty(0, dtype=torch.uint8, device=flat.device),
            torch.empty(0, dtype=torch.float32, device=flat.device),
        )

    g_vec = flat.abs().amax().reshape(1)
    g_val = float(g_vec.item())
    if g_val == 0.0 or not math.isfinite(g_val):
        return (
            torch.zeros(total_bytes, dtype=torch.uint8, device=flat.device),
            torch.zeros(n, dtype=torch.float32, device=flat.device),
        )

    pad = padded_n - n
    vp = torch.cat([flat, torch.zeros(pad, dtype=torch.float32, device=flat.device)], dim=0) if pad > 0 else flat
    blk = vp.view(n_blocks, block_size)

    qmax = 15.0 if bits == 4 else 255.0
    g_t = g_vec[0]
    bn = blk / g_t
    vmin_f16 = bn.amin(dim=1, keepdim=True).to(torch.float16)
    vmax_f16 = bn.amax(dim=1, keepdim=True).to(torch.float16)
    vmin = vmin_f16.float()
    vmax = vmax_f16.float()
    scale_f16 = ((vmax - vmin) / qmax).to(torch.float16)
    scale = scale_f16.float()
    safe_s = torch.where(scale > 0.0, scale, torch.ones_like(scale))

    q_int = torch.clamp(torch.round((bn - vmin) / safe_s), 0.0, qmax).to(torch.uint8)
    rec = ((vmin + q_int.float() * scale) * g_t).reshape(-1)[:n]

    q_flat = q_int.reshape(-1)
    packed = (q_flat[0::2] & 0x0F) | ((q_flat[1::2] & 0x0F) << 4) if bits == 4 else q_flat

    out = torch.empty(total_bytes, dtype=torch.uint8, device=flat.device)
    meta_half = 2 * n_blocks
    out[:4].copy_(g_vec.view(torch.uint8))
    out[4 : 4 + meta_half].copy_(vmin_f16.reshape(-1).view(torch.uint8))
    out[4 + meta_half : 4 + 2 * meta_half].copy_(scale_f16.reshape(-1).view(torch.uint8))
    out[4 + 2 * meta_half :].copy_(packed)
    return out, rec


@torch.no_grad()
def _dequantize_unpack_slice(
    buf: torch.Tensor,
    n: int,
    block_size: int,
    bits: int,
) -> tuple[torch.Tensor, float]:
    """Unpack one 4-bit or 8-bit block-quantized slice and return (reconstructed FP32, expected err_sq sum)."""
    if n == 0:
        return torch.empty(0, dtype=torch.float32, device=buf.device), 0.0
    n_blocks = (n + block_size - 1) // block_size
    meta_half = 2 * n_blocks
    g_t = buf[:4].view(torch.float32)[0]
    vmin = buf[4 : 4 + meta_half].view(torch.float16).float().view(n_blocks, 1)
    scale = buf[4 + meta_half : 4 + 2 * meta_half].view(torch.float16).float().view(n_blocks, 1)
    packed = buf[4 + 2 * meta_half :]

    if bits == 4:
        lo = (packed & 0x0F).to(torch.float32)
        hi = ((packed >> 4) & 0x0F).to(torch.float32)
        q_vals = torch.stack([lo, hi], dim=1).reshape(n_blocks, block_size)
    else:
        q_vals = packed.to(torch.float32).reshape(n_blocks, block_size)

    rec = ((vmin + q_vals * scale) * g_t).reshape(-1)[:n]
    g_val = float(g_t.item())
    if not math.isfinite(g_val) or g_val == 0.0:
        err_sq = 0.0
    else:
        # Uniform quantization rounding variance per coordinate is (scale * g)^2 / 12.
        err_sq = float(((scale * scale).sum() * block_size / 12.0).item()) * (g_val * g_val)
        if not math.isfinite(err_sq):
            err_sq = 0.0
    return rec, err_sq


@torch.no_grad()
def quantize_pack_4bit(vec: torch.Tensor, cfg: QuantConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Asymmetrically quantize a tensor into 4-bit blocks with FP16 metadata and pack nibbles.

    Args:
        vec: Input 1D parameter or delta tensor on CPU or CUDA.
        cfg: Validated QuantConfig specifying block_size.

    Returns:
        Tuple of (packed uint8 wire buffer, exact decompressed FP32 reconstruction on vec.device).
    """
    flat = vec.detach().reshape(-1).float()
    return _quantize_pack_slice(flat, cfg.block_size, bits=4)


@torch.no_grad()
def dequantize_unpack_4bit(wire_buf: torch.Tensor, param_count: int, cfg: QuantConfig) -> torch.Tensor:
    """Unpack a packed 4-bit wire buffer back into a 1D FP32 tensor bit-identical to sender rec.

    Args:
        wire_buf: Packed uint8 wire buffer produced by quantize_pack_4bit().
        param_count: Original scalar parameter count n before tail padding.
        cfg: Validated QuantConfig specifying block_size.

    Returns:
        Decompressed 1D FP32 tensor of shape (param_count,) on wire_buf.device.
    """
    if param_count < 0:
        raise ValueError(f"param_count must be >= 0, got {param_count}.")
    if wire_buf.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 wire_buf, got {wire_buf.dtype}.")
    buf = wire_buf.detach().reshape(-1).contiguous()
    expected_bytes = cfg._block_payload_bytes(param_count, bits=4)
    if buf.numel() != expected_bytes:
        raise ValueError(
            f"Expected {expected_bytes} wire bytes for param_count={param_count}, got {buf.numel()}."
        )
    rec, _ = _dequantize_unpack_slice(buf, param_count, cfg.block_size, bits=4)
    return rec


@torch.no_grad()
def compress_topk(vec: torch.Tensor, cfg: QuantConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress a 1D FP32 vector by keeping the top-k coordinates by magnitude.

    Args:
        vec: Input 1D parameter or residual delta tensor.
        cfg: Validated QuantConfig in 'topk' mode.

    Returns:
        Tuple of (uint8 wire buffer of length 4 + 8*k, exact sparse FP32 reconstruction).
    """
    flat = vec.detach().reshape(-1).float()
    n = int(flat.numel())
    if n == 0:
        return (
            torch.empty(0, dtype=torch.uint8, device=flat.device),
            torch.empty(0, dtype=torch.float32, device=flat.device),
        )
    k = cfg.topk_count(n)
    total_bytes = 4 + k * 8
    if not bool(torch.isfinite(flat).all().item()):
        return (
            torch.zeros(total_bytes, dtype=torch.uint8, device=flat.device),
            torch.zeros(n, dtype=torch.float32, device=flat.device),
        )
    _, idx = torch.topk(flat.abs(), k=k, largest=True, sorted=False)
    idx_i32 = idx.to(torch.int32)
    vals = flat[idx]
    rec = torch.zeros(n, dtype=torch.float32, device=flat.device)
    rec.index_copy_(0, idx, vals)

    out = torch.empty(total_bytes, dtype=torch.uint8, device=flat.device)
    k_t = torch.tensor([k], dtype=torch.int32, device=flat.device)
    out[:4].copy_(k_t.view(torch.uint8))
    out[4 : 4 + 4 * k].copy_(idx_i32.contiguous().view(torch.uint8))
    out[4 + 4 * k :].copy_(vals.contiguous().view(torch.uint8))
    return out, rec


@torch.no_grad()
def decompress_topk(wire_buf: torch.Tensor, param_count: int, cfg: QuantConfig) -> torch.Tensor:
    """Decompress a Top-k wire buffer into a dense 1D FP32 tensor bit-identical to sender rec.

    Args:
        wire_buf: Packed uint8 wire buffer produced by compress_topk().
        param_count: Original vector length n.
        cfg: Validated QuantConfig in 'topk' mode.

    Returns:
        Decompressed 1D FP32 tensor of shape (param_count,).
    """
    if param_count < 0:
        raise ValueError(f"param_count must be >= 0, got {param_count}.")
    if wire_buf.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 wire_buf, got {wire_buf.dtype}.")
    buf = wire_buf.detach().reshape(-1).contiguous()
    expected = cfg.wire_bytes(param_count)
    if buf.numel() != expected:
        raise ValueError(f"Expected {expected} wire bytes for topk param_count={param_count}, got {buf.numel()}.")
    if param_count == 0:
        return torch.empty(0, dtype=torch.float32, device=buf.device)
    k = cfg.topk_count(param_count)
    idx = buf[4 : 4 + 4 * k].view(torch.int32).to(torch.int64)
    if bool(((idx < 0) | (idx >= param_count)).any().item()):
        return torch.full((param_count,), float("nan"), dtype=torch.float32, device=buf.device)
    vals = buf[4 + 4 * k :].view(torch.float32)
    rec = torch.zeros(param_count, dtype=torch.float32, device=buf.device)
    rec.index_copy_(0, idx, vals)
    return rec


@torch.no_grad()
def compress_vector(
    vec: torch.Tensor,
    cfg: QuantConfig,
    layout: ParamLayout | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress a 1D tensor according to QuantConfig (block_q4, block_q8, or topk; flat or per-layer).

    Args:
        vec: Input 1D FP32 parameter or residual delta tensor.
        cfg: Validated QuantConfig.
        layout: Optional ParamLayout used when cfg.preserve_small_tensors is True.

    Returns:
        Tuple of (packed uint8 wire buffer, exact decompressed FP32 reconstruction on vec.device).
    """
    if cfg.mode == "topk":
        return compress_topk(vec, cfg)
    bits = 4 if cfg.mode == "block_q4" else 8
    flat = vec.detach().reshape(-1).float()
    n = int(flat.numel())
    if not (cfg.preserve_small_tensors and layout is not None):
        return _quantize_pack_slice(flat, cfg.block_size, bits=bits)
    if layout.param_count != n:
        raise ValueError(f"Layout param_count {layout.param_count} != tensor length {n}.")

    total_bytes = cfg.wire_bytes(n, layout=layout)
    out = torch.empty(total_bytes, dtype=torch.uint8, device=flat.device)
    rec = torch.empty(n, dtype=torch.float32, device=flat.device)
    cursor = 0

    for start, end in layout.small_slices:
        sl = flat[start:end].contiguous()
        rec[start:end].copy_(sl)
        n_bytes = (end - start) * 4
        out[cursor : cursor + n_bytes].copy_(sl.view(torch.uint8))
        cursor += n_bytes

    for start, end in layout.large_slices:
        w_l, r_l = _quantize_pack_slice(flat[start:end], cfg.block_size, bits=bits)
        rec[start:end].copy_(r_l)
        n_bytes = int(w_l.numel())
        out[cursor : cursor + n_bytes].copy_(w_l)
        cursor += n_bytes

    return out, rec


@torch.no_grad()
def decompress_vector(
    wire_buf: torch.Tensor,
    param_count: int,
    cfg: QuantConfig,
    layout: ParamLayout | None = None,
) -> tuple[torch.Tensor, float]:
    """Decompress a wire buffer and return both the reconstructed tensor and its analytical L2 RMS error.

    Args:
        wire_buf: Packed uint8 wire buffer produced by compress_vector().
        param_count: Original scalar parameter count n.
        cfg: Validated QuantConfig.
        layout: Optional ParamLayout used when cfg.preserve_small_tensors is True.

    Returns:
        Tuple of (reconstructed 1D FP32 tensor, analytical L2 RMS quantization error bound >= 0.0).
    """
    if param_count < 0:
        raise ValueError(f"param_count must be >= 0, got {param_count}.")
    if wire_buf.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 wire_buf, got {wire_buf.dtype}.")
    buf = wire_buf.detach().reshape(-1).contiguous()
    expected_bytes = cfg.wire_bytes(param_count, layout=layout)
    if buf.numel() != expected_bytes:
        raise ValueError(
            f"Expected {expected_bytes} wire bytes for param_count={param_count}, got {buf.numel()}."
        )
    if param_count == 0:
        return torch.empty(0, dtype=torch.float32, device=buf.device), 0.0
    if cfg.mode == "topk":
        return decompress_topk(buf, param_count, cfg), 0.0

    bits = 4 if cfg.mode == "block_q4" else 8
    if not (cfg.preserve_small_tensors and layout is not None):
        rec, err_sq = _dequantize_unpack_slice(buf, param_count, cfg.block_size, bits=bits)
    else:
        if layout.param_count != param_count:
            raise ValueError(f"Layout param_count {layout.param_count} != {param_count}.")
        rec = torch.empty(param_count, dtype=torch.float32, device=buf.device)
        cursor = 0
        err_sq = 0.0
        for start, end in layout.small_slices:
            n_bytes = (end - start) * 4
            rec[start:end].copy_(buf[cursor : cursor + n_bytes].view(torch.float32))
            cursor += n_bytes
        for start, end in layout.large_slices:
            seg_len = end - start
            n_bytes = cfg._block_payload_bytes(seg_len, bits)
            r_l, seg_err_sq = _dequantize_unpack_slice(
                buf[cursor : cursor + n_bytes], seg_len, cfg.block_size, bits=bits
            )
            rec[start:end].copy_(r_l)
            err_sq += seg_err_sq
            cursor += n_bytes

    rms_err = math.sqrt(max(err_sq, 0.0))
    # Cap analytical RMS error at 20% of ||rec||_2 so forged huge block scales cannot inflate verify tolerance.
    rec_norm = float(torch.linalg.vector_norm(rec).item())
    if math.isfinite(rec_norm) and rec_norm > 0.0:
        rms_err = min(rms_err, 0.20 * rec_norm)
    elif not math.isfinite(rec_norm):
        rms_err = 0.0
    return rec, rms_err
