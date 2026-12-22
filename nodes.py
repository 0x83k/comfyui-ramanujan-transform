"""
ComfyUI custom node: Ramanujan-Fourier Transform
-------------------------------------------------
Images are byte maps in RAM — tensors [B, H, W, C].
Each row/column is treated as a discrete arithmetic signal and decomposed
into Ramanujan sum components, capturing multiplicative periodicities that
standard Fourier (DFT) misses.

Ramanujan sum:
    c_q(n) = Σ_{d | gcd(n,q)}  d · μ(q/d)
           = Σ_{k=1, gcd(k,q)=1}^{q}  e^(2πi k n/q)   (real-valued)

RFT forward:  â(q) = (1/N) Σ_n  x[n] · c_q(n)
RFT inverse:  x[n] ≈ Σ_q  â(q) · c_q(n) / ‖c_q‖²  (adjoint reconstruction)
"""

import torch
import numpy as np
import torch.nn.functional as F
from math import gcd
from functools import lru_cache


# ── Ramanujan arithmetic (all cached) ────────────────────────────────────────

def _primes_in(n):
    factors, d = [], 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors


@lru_cache(maxsize=8192)
def _mobius(n):
    if n == 1:
        return 1
    f = _primes_in(n)
    return 0 if len(f) != len(set(f)) else (-1) ** len(f)


@lru_cache(maxsize=8192)
def _totient(n):
    result, temp, p = n, n, 2
    while p * p <= temp:
        if temp % p == 0:
            while temp % p == 0:
                temp //= p
            result -= result // p
        p += 1
    if temp > 1:
        result -= result // temp
    return result


@lru_cache(maxsize=262144)
def _c(q: int, n: int) -> float:
    """c_q(n): periodic in n with period q, so reduce n mod q first."""
    g = gcd(n % q if q else 0, q) if q else 0
    total = 0
    for d in range(1, g + 1):
        if g % d == 0 and q % d == 0:
            total += d * _mobius(q // d)
    return float(total)


def _build_basis(N: int, Q: int) -> np.ndarray:
    """R[q-1, n] = c_q(n).  Shape: [Q, N], float32."""
    R = np.empty((Q, N), dtype=np.float32)
    for q in range(1, Q + 1):
        for n in range(N):
            R[q - 1, n] = _c(q, n)
    return R


# ── Node ─────────────────────────────────────────────────────────────────────

class RamanujanTransformNode:
    """
    Ramanujan-Fourier Transform for images.

    Modes
    -----
    spectrum  – heatmap of coefficient magnitudes per Ramanujan order q
    filter    – bandpass [q_min, q_max] in Ramanujan domain, reconstruct
    features  – Q greyscale feature maps (one per order), resized to image dims
    """

    _basis_cache: dict = {}   # (N, Q) → Tensor on CPU

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image":      ("IMAGE",),
                "mode":       (["filter", "spectrum", "features"],),
                "components": ("INT",     {"default": 32,  "min": 4,   "max": 128, "step": 4,
                                           "tooltip": "Q: number of Ramanujan orders to compute"}),
                "q_min":      ("INT",     {"default": 1,   "min": 1,   "max": 128, "step": 1,
                                           "tooltip": "Low cut-off order (filter mode)"}),
                "q_max":      ("INT",     {"default": 16,  "min": 1,   "max": 128, "step": 1,
                                           "tooltip": "High cut-off order (filter mode)"}),
                "axis":       (["horizontal", "vertical", "both"],),
                "normalize":  ("BOOLEAN", {"default": True,
                                           "tooltip": "Remap output to [0, 1]"}),
            }
        }

    RETURN_TYPES  = ("IMAGE",)
    RETURN_NAMES  = ("image",)
    FUNCTION      = "apply"
    CATEGORY      = "image/transform"

    # ── basis management ─────────────────────────────────────────────────────

    def _R(self, N: int, Q: int, device) -> torch.Tensor:
        key = (N, Q)
        if key not in self._basis_cache:
            self._basis_cache[key] = torch.from_numpy(_build_basis(N, Q))
        return self._basis_cache[key].to(device)

    # ── transform primitives ─────────────────────────────────────────────────

    @staticmethod
    def _fwd(x: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """RFT along last dim. x: [..., N] → [..., Q]"""
        return torch.einsum("qn,...n->...q", R, x) / x.shape[-1]

    @staticmethod
    def _inv(a: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """Adjoint reconstruction. [..., Q] → [..., N]
        Uses R^T normalised by per-row L2: exact for arithmetic fns,
        least-squares approximation for arbitrary signals."""
        norms_sq = (R * R).sum(dim=-1, keepdim=True).clamp(min=1e-8)   # [Q, 1]
        return torch.einsum("...q,qn->...n", a, R / norms_sq)

    # ── per-axis processing ───────────────────────────────────────────────────

    def _transform_rows(self, x, R, mask=None):
        """x: [B, C, H, W] → process along W"""
        B, C, H, W = x.shape
        flat = x.reshape(B * C * H, W)
        coeffs = self._fwd(flat, R)
        if mask is not None:
            coeffs = coeffs * mask
        return self._inv(coeffs, R).reshape(B, C, H, W), coeffs.reshape(B, C, H, -1)

    def _transform_cols(self, x, R, mask=None):
        """x: [B, C, H, W] → process along H"""
        B, C, H, W = x.shape
        flat = x.permute(0, 1, 3, 2).reshape(B * C * W, H)
        coeffs = self._fwd(flat, R)
        if mask is not None:
            coeffs = coeffs * mask
        recon = self._inv(coeffs, R).reshape(B, C, W, H).permute(0, 1, 3, 2)
        return recon, coeffs.reshape(B, C, W, -1)

    # ── modes ─────────────────────────────────────────────────────────────────

    def _filter(self, x, Q, q_min, q_max, axis, normalize):
        B, C, H, W = x.shape
        device = x.device

        mask_h = torch.zeros(Q, device=device)
        mask_h[max(0, q_min - 1):min(Q, q_max)] = 1.0
        mask_w = mask_h

        R_w = self._R(W, Q, device)
        R_h = self._R(H, Q, device)

        if axis in ("horizontal", "both"):
            x, _ = self._transform_rows(x, R_w, mask_w)
        if axis in ("vertical", "both"):
            x, _ = self._transform_cols(x, R_h, mask_h)

        if normalize:
            lo = x.reshape(B, -1).min(-1)[0].reshape(B, 1, 1, 1)
            hi = x.reshape(B, -1).max(-1)[0].reshape(B, 1, 1, 1)
            x = (x - lo) / (hi - lo + 1e-8)

        return x.permute(0, 2, 3, 1).clamp(0, 1)

    def _spectrum(self, x, Q, axis, B, C, H, W, device):
        R_w = self._R(W, Q, device)
        R_h = self._R(H, Q, device)

        specs = []
        if axis in ("horizontal", "both"):
            flat = x.reshape(B * C * H, W)
            coeffs = self._fwd(flat, R_w).abs().reshape(B, C, H, Q)
            specs.append(coeffs.mean(dim=2))   # [B, C, Q]
        if axis in ("vertical", "both"):
            flat = x.permute(0, 1, 3, 2).reshape(B * C * W, H)
            coeffs = self._fwd(flat, R_h).abs().reshape(B, C, W, Q)
            specs.append(coeffs.mean(dim=2))   # [B, C, Q]

        spectrum = torch.stack(specs).mean(0)   # [B, C, Q]
        hi = spectrum.reshape(B, -1).max(-1)[0].reshape(B, 1, 1) + 1e-8
        spectrum = spectrum / hi                # [B, C, Q], in [0,1]

        # Build bar-chart heatmap [B, Q, Q*C, 1] → RGB
        SZ = max(Q, 64)
        heatmap = torch.zeros(B, SZ, SZ, 3, device=device)

        # Use first 3 channels as RGB; grayscale if C==1
        n_ch = min(C, 3)
        colors = torch.eye(3, device=device)[:n_ch]   # each channel → one color

        for ci in range(n_ch):
            heights = (spectrum[:, ci, :] * SZ).long().clamp(0, SZ)   # [B, Q]
            # Map Q orders → SZ columns via interpolation index
            q_idx = torch.linspace(0, Q - 1, SZ, device=device).long()
            h_col = heights[:, q_idx]  # [B, SZ]
            # row 0 = top, row SZ-1 = bottom
            row_idx = torch.arange(SZ, device=device).reshape(1, SZ, 1)   # [1, SZ, 1]
            filled = (SZ - 1 - row_idx) < h_col.reshape(B, 1, SZ)         # [B, SZ, SZ]
            for rgb in range(3):
                heatmap[:, :, :, rgb] += filled.float() * colors[ci, rgb]

        return heatmap.clamp(0, 1)

    def _features(self, x, Q, axis, B, C, H, W, device):
        R_w = self._R(W, Q, device)

        # Horizontal coefficients: [B, C, H, Q]
        flat = x.reshape(B * C * H, W)
        coeffs = self._fwd(flat, R_w).abs().reshape(B, C, H, Q)

        if axis in ("vertical", "both"):
            R_h = self._R(H, Q, device)
            flat_v = x.permute(0, 1, 3, 2).reshape(B * C * W, H)
            # [B*C*W, Q] → [B, C, W, Q] → mean over W → [B, C, Q]
            coeffs_v = self._fwd(flat_v, R_h).abs().reshape(B, C, W, Q).mean(dim=2)
            # Broadcast [B, C, Q] → [B, C, H, Q] and blend
            coeffs = (coeffs + coeffs_v.unsqueeze(2).expand_as(coeffs)) * 0.5

        # Per-channel, per-q normalisation so every order is equally visible
        # coeffs: [B, C, H, Q]
        per_q_max = coeffs.reshape(B, C, -1, Q).max(dim=2)[0].clamp(min=1e-8)  # [B, C, Q]
        coeffs = coeffs / per_q_max.unsqueeze(2)   # [B, C, H, Q] each q in [0,1]

        # Map Ramanujan orders to RGB:  low-q → R,  mid-q → G,  high-q → B
        q1 = max(1, Q // 3)
        q2 = max(q1 + 1, 2 * Q // 3)
        r = coeffs[:, :, :, :q1].mean(dim=-1).mean(dim=1)   # [B, H]
        g = coeffs[:, :, :, q1:q2].mean(dim=-1).mean(dim=1)
        b = coeffs[:, :, :, q2:].mean(dim=-1).mean(dim=1)
        rgb_rows = torch.stack([r, g, b], dim=-1)            # [B, H, 3]

        # Also build a Q-strip image: each vertical band = one Ramanujan order
        # coeffs mean over channels and H: [B, Q] → tile to [B, H, W, 3]
        q_strip = coeffs.mean(dim=1)   # [B, H, Q]
        q_strip_img = F.interpolate(
            q_strip.unsqueeze(1),      # [B, 1, H, Q]
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)                   # [B, H, W]

        # Blend: q-strip luminance coloured by row-RGB
        lum = q_strip_img.unsqueeze(-1)              # [B, H, W, 1]
        col = rgb_rows.unsqueeze(2).expand(B, H, W, 3)  # [B, H, W, 3]
        out = lum * col
        return out.clamp(0, 1)

    # ── entry point ───────────────────────────────────────────────────────────

    def apply(self, image, mode, components, q_min, q_max, axis, normalize):
        B, H, W, C = image.shape
        device = image.device
        Q = min(components, min(H, W))

        x = image.permute(0, 3, 1, 2).float()   # [B, C, H, W]

        if mode == "filter":
            out = self._filter(x, Q, q_min, q_max, axis, normalize)
        elif mode == "spectrum":
            out = self._spectrum(x, Q, axis, B, C, H, W, device)
        else:  # features
            out = self._features(x, Q, axis, B, C, H, W, device)

        return (out,)


# ── registration ──────────────────────────────────────────────────────────────

NODE_CLASS_MAPPINGS = {
    "RamanujanTransform": RamanujanTransformNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RamanujanTransform": "Ramanujan Transform",
}
