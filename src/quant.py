from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass
class QuantConfig:
    """Configuration for 4-bit block-wise weight/delta compression with error feedback."""

    enabled: bool = False
    bits: int = 4
    block_size: int = 64
    error_feedback: bool = True
    verify_tol_floor: float = 0.25

    def validate(self) -> None:
        """Check that all block quantization configuration fields have valid values.

        Returns:
            None.
        """
        if self.bits != 4:
            raise ValueError(f"quant bits must be 4, got {self.bits}.")
        if self.block_size < 16 or (self.block_size & (self.block_size - 1)) != 0:
            raise ValueError(f"quant block_size must be a power of 2 >= 16, got {self.block_size}.")
        if self.verify_tol_floor < 0.0:
            raise ValueError(f"quant verify_tol_floor must be >= 0.0, got {self.verify_tol_floor}.")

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

    def wire_bytes(self, param_count: int) -> int:
        """Return serialized wire byte count for one compressed vector.

        Args:
            param_count: Total number of scalar parameters in one vector.

        Returns:
            Byte size equal to 4-byte global scale + 4 bytes per block + 4 bits per padded weight.
        """
        if param_count <= 0:
            return 0
        n_blocks = self.num_blocks(param_count)
        return 4 + n_blocks * 4 + (n_blocks * self.block_size) // 2

    def compression_ratio(self, param_count: int) -> float:
        """Return FP32-to-4-bit compression ratio for a vector of length param_count.

        Args:
            param_count: Total number of scalar parameters in one vector.

        Returns:
            Ratio of uncompressed FP32 bytes to compressed wire bytes.
        """
        if param_count <= 0:
            return 1.0
        return (param_count * 4) / float(self.wire_bytes(param_count))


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
    n = int(flat.numel())
    if n == 0:
        return (
            torch.empty(0, dtype=torch.uint8, device=flat.device),
            torch.empty(0, dtype=torch.float32, device=flat.device),
        )

    n_blocks = cfg.num_blocks(n)
    padded_n = n_blocks * cfg.block_size
    total_bytes = cfg.wire_bytes(n)

    g_vec = flat.abs().amax().reshape(1)
    g_val = float(g_vec.item())
    if g_val == 0.0 or not math.isfinite(g_val):
        return (
            torch.zeros(total_bytes, dtype=torch.uint8, device=flat.device),
            torch.zeros(n, dtype=torch.float32, device=flat.device),
        )

    pad = padded_n - n
    if pad > 0:
        vp = torch.cat([flat, torch.zeros(pad, dtype=torch.float32, device=flat.device)], dim=0)
    else:
        vp = flat
    blk = vp.view(n_blocks, cfg.block_size)

    # Normalize by one global FP32 max so tiny late-round deltas keep full FP16 block precision.
    g_t = g_vec[0]
    bn = blk / g_t
    vmin_f16 = bn.amin(dim=1, keepdim=True).to(torch.float16)
    vmax_f16 = bn.amax(dim=1, keepdim=True).to(torch.float16)
    vmin = vmin_f16.float()
    vmax = vmax_f16.float()
    scale_f16 = ((vmax - vmin) / 15.0).to(torch.float16)
    scale = scale_f16.float()
    safe_s = torch.where(scale > 0.0, scale, torch.ones_like(scale))

    q_int = torch.clamp(torch.round((bn - vmin) / safe_s), 0.0, 15.0).to(torch.uint8)
    rec = ((vmin + q_int.float() * scale) * g_t).reshape(-1)[:n]

    q_flat = q_int.reshape(-1)
    packed = (q_flat[0::2] & 0x0F) | ((q_flat[1::2] & 0x0F) << 4)

    out = torch.empty(total_bytes, dtype=torch.uint8, device=flat.device)
    meta_half = 2 * n_blocks
    out[:4].copy_(g_vec.view(torch.uint8))
    out[4 : 4 + meta_half].copy_(vmin_f16.reshape(-1).view(torch.uint8))
    out[4 + meta_half : 4 + 2 * meta_half].copy_(scale_f16.reshape(-1).view(torch.uint8))
    out[4 + 2 * meta_half :].copy_(packed)
    return out, rec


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
    expected_bytes = cfg.wire_bytes(param_count)
    if buf.numel() != expected_bytes:
        raise ValueError(
            f"Expected {expected_bytes} wire bytes for param_count={param_count}, got {buf.numel()}."
        )
    if param_count == 0:
        return torch.empty(0, dtype=torch.float32, device=wire_buf.device)

    n_blocks = cfg.num_blocks(param_count)
    meta_half = 2 * n_blocks
    g_t = buf[:4].view(torch.float32)[0]
    vmin = buf[4 : 4 + meta_half].view(torch.float16).float().view(n_blocks, 1)
    scale = buf[4 + meta_half : 4 + 2 * meta_half].view(torch.float16).float().view(n_blocks, 1)
    packed = buf[4 + 2 * meta_half :]

    lo = (packed & 0x0F).to(torch.float32)
    hi = ((packed >> 4) & 0x0F).to(torch.float32)
    q_vals = torch.stack([lo, hi], dim=1).reshape(n_blocks, cfg.block_size)
    return ((vmin + q_vals * scale) * g_t).reshape(-1)[:param_count]
