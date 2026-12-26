"""Shared DSP primitives for VoLoRa Wavelet & Motion Estimation codecs.

Provides:
- Exact orthonormal-scaled 2D CDF 5/3 lifting & precomputed matrix DWT operators
- Fast Diamond Search integer motion estimation (seeded with optional Global MV)
- Lightweight 16x16 tile-seam edge-preserving deblocking filter
"""

from __future__ import annotations

import math
import numpy as np

_SQRT2 = math.sqrt(2.0)
_INV_SQRT2 = 1.0 / _SQRT2



def cdf53_fwd_1d(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1D forward CDF 5/3 lifting with L2 energy normalization along the last axis."""
    s = x[..., 0::2].astype(np.float32, copy=True)
    d = x[..., 1::2].astype(np.float32, copy=True)
    s_next = np.empty_like(s)
    s_next[..., :-1] = s[..., 1:]
    s_next[..., -1] = s[..., -1]
    d -= 0.5 * (s + s_next)

    d_prev = np.empty_like(d)
    d_prev[..., 1:] = d[..., :-1]
    d_prev[..., 0] = d[..., 0]
    s += 0.25 * (d_prev + d)

    s *= _SQRT2
    d *= _INV_SQRT2
    return s, d


def cdf53_inv_1d(s: np.ndarray, d: np.ndarray) -> np.ndarray:
    """1D exact inverse of orthonormal-scaled CDF 5/3 lifting."""
    s_out = s.astype(np.float32, copy=True) * _INV_SQRT2
    d_out = d.astype(np.float32, copy=True) * _SQRT2

    d_prev = np.empty_like(d_out)
    d_prev[..., 1:] = d_out[..., :-1]
    d_prev[..., 0] = d_out[..., 0]
    s_out -= 0.25 * (d_prev + d_out)

    s_next = np.empty_like(s_out)
    s_next[..., :-1] = s_out[..., 1:]
    s_next[..., -1] = s_out[..., -1]
    d_out += 0.5 * (s_out + s_next)

    out = np.empty(s_out.shape[:-1] + (s_out.shape[-1] * 2,), dtype=np.float32)
    out[..., 0::2] = s_out
    out[..., 1::2] = d_out
    return out


def _build_cdf53_level_mats(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Build exact N x N forward and inverse 1-level orthonormal CDF 5/3 matrices."""
    eye = np.eye(n, dtype=np.float32)
    s, d = cdf53_fwd_1d(eye)
    fwd = np.hstack([s, d]).T.copy()

    inv = np.zeros((n, n), dtype=np.float32)
    half = n // 2
    for i in range(n):
        vec = np.zeros(n, dtype=np.float32)
        vec[i] = 1.0
        inv[:, i] = cdf53_inv_1d(vec[:half], vec[half:])
    return fwd.astype(np.float32), inv.astype(np.float32)


_L16_FWD, _L16_INV = _build_cdf53_level_mats(16)
_L8_FWD, _L8_INV = _build_cdf53_level_mats(8)
_L4_FWD, _L4_INV = _build_cdf53_level_mats(4)

_L16_FWD_T = _L16_FWD.T.copy()
_L16_INV_T = _L16_INV.T.copy()
_L8_FWD_T = _L8_FWD.T.copy()
_L8_INV_T = _L8_INV.T.copy()
_L4_FWD_T = _L4_FWD.T.copy()
_L4_INV_T = _L4_INV.T.copy()

# Collapsed 3-level Base-only analysis (4x16) and synthesis (16x4) matrices for 16x16 Y
_BASE_ANA16 = (_L4_FWD @ _L8_FWD[:4, :] @ _L16_FWD[:8, :]).astype(np.float32)
_BASE_ANA16_T = _BASE_ANA16.T.copy()
_BASE_SYN16 = (_L16_INV[:, :8] @ _L8_INV[:, :4] @ _L4_INV).astype(np.float32)
_BASE_SYN16_T = _BASE_SYN16.T.copy()

# Collapsed 2-level Base-only analysis (2x8) and synthesis (8x2) matrices for 8x8 Cb/Cr
_BASE_ANA8 = (_L4_FWD[:2, :] @ _L8_FWD[:4, :]).astype(np.float32)
_BASE_ANA8_T = _BASE_ANA8.T.copy()
_BASE_SYN8 = (_L8_INV[:, :4] @ _L4_INV[:, :2]).astype(np.float32)
_BASE_SYN8_T = _BASE_SYN8.T.copy()

_L16_INV_LO = _L16_INV[:, :8].copy()
_L16_INV_LO_T = _L16_INV_LO.T.copy()
_L8_INV_LO = _L8_INV[:, :4].copy()
_L8_INV_LO_T = _L8_INV_LO.T.copy()


def dwt3_base_fwd_16x16(block: np.ndarray) -> np.ndarray:
    """Exact 3-level Base subbands (4x4: [ll3|hl3; lh3|hh3]) via single matmul."""
    return (_BASE_ANA16 @ block) @ _BASE_ANA16_T


def dwt3_base_inv_16x16(c3_4x4: np.ndarray) -> np.ndarray:
    """Exact 3-level Base-only inverse DWT via single matmul."""
    return (_BASE_SYN16 @ c3_4x4) @ _BASE_SYN16_T


def dwt2_base_fwd_8x8(block: np.ndarray) -> np.ndarray:
    """Exact 2-level Chroma LL2 (2x2) via single matmul."""
    return (_BASE_ANA8 @ block) @ _BASE_ANA8_T


def dwt2_base_inv_8x8(ll2_2x2: np.ndarray) -> np.ndarray:
    """Exact 2-level Chroma Base-only inverse DWT via single matmul."""
    return (_BASE_SYN8 @ ll2_2x2) @ _BASE_SYN8_T


def dwt3_enh_fwd_16x16(block: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast matrix DWT returning (hl2, lh2, hh2, hl1, lh1) for Enhancement coding."""
    c1 = (_L16_FWD @ block) @ _L16_FWD_T
    c2 = (_L8_FWD @ c1[:8, :8]) @ _L8_FWD_T
    return c2[:4, 4:], c2[4:, :4], c2[4:, 4:], c1[:8, 8:], c1[8:, :8]


def dwt3_enh_inv_16x16(
    hl2: np.ndarray,
    lh2: np.ndarray,
    hh2: np.ndarray,
    hl1: np.ndarray | None,
    lh1: np.ndarray | None,
) -> np.ndarray:
    """Fast matrix inverse DWT for Enhancement layer (zero LL2/HH1)."""
    c2 = np.zeros((8, 8), dtype=np.float32)
    c2[:4, 4:] = hl2
    c2[4:, :4] = lh2
    c2[4:, 4:] = hh2
    ll1 = (_L8_INV @ c2) @ _L8_INV_T
    if hl1 is None and lh1 is None:
        return (_L16_INV_LO @ ll1) @ _L16_INV_LO_T
    c1 = np.zeros((16, 16), dtype=np.float32)
    c1[:8, :8] = ll1
    if hl1 is not None:
        c1[:8, 8:] = hl1
    if lh1 is not None:
        c1[8:, :8] = lh1
    return (_L16_INV @ c1) @ _L16_INV_T


def dwt2_enh_fwd_8x8(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast matrix 2-level Chroma Enh returning (hl2, lh2)."""
    c1 = (_L8_FWD @ block) @ _L8_FWD_T
    c2 = (_L4_FWD @ c1[:4, :4]) @ _L4_FWD_T
    return c2[:2, 2:], c2[2:, :2]


def dwt2_enh_inv_8x8(hl2: np.ndarray, lh2: np.ndarray) -> np.ndarray:
    """Fast matrix 2-level Chroma Enh inverse DWT."""
    c2 = np.zeros((4, 4), dtype=np.float32)
    c2[:2, 2:] = hl2
    c2[2:, :2] = lh2
    ll1 = (_L4_INV @ c2) @ _L4_INV_T
    return (_L8_INV_LO @ ll1) @ _L8_INV_LO_T



_LDSP = ((0, -2), (0, 2), (-2, 0), (2, 0), (-1, -1), (1, -1), (-1, 1), (1, 1))
_SDSP = ((0, -1), (0, 1), (-1, 0), (1, 0))


def estimate_global_mv(curr_y: np.ndarray, ref_y: np.ndarray, max_shift: int = 6) -> tuple[int, int, bool]:
    """Estimate a single integer Global Motion Vector (gx, gy) for camera pan/drone drift."""
    h, w = curr_y.shape
    m = max_shift + 2
    if h <= 2 * m + 16 or w <= 2 * m + 16:
        return 0, 0, False

    c_crop = curr_y[m : h - m : 2, m : w - m : 2]
    r0 = ref_y[m : h - m : 2, m : w - m : 2]
    sad0 = float(np.mean(np.abs(c_crop - r0)))
    if sad0 < 2.5:
        return 0, 0, False

    best_dx, best_dy = 0, 0
    best_sad = sad0

    for dy in range(-max_shift, max_shift + 1, 2):
        for dx in range(-max_shift, max_shift + 1, 2):
            if dx == 0 and dy == 0:
                continue
            r_crop = ref_y[m + dy : h - m + dy : 2, m + dx : w - m + dx : 2]
            sad = float(np.mean(np.abs(c_crop - r_crop)))
            if sad < best_sad:
                best_sad = sad
                best_dx, best_dy = dx, dy

    cx, cy = best_dx, best_dy
    for dy in range(cy - 1, cy + 2):
        if abs(dy) > max_shift:
            continue
        for dx in range(cx - 1, cx + 2):
            if abs(dx) > max_shift or (dx == cx and dy == cy):
                continue
            r_crop = ref_y[m + dy : h - m + dy : 2, m + dx : w - m + dx : 2]
            sad = float(np.mean(np.abs(c_crop - r_crop)))
            if sad < best_sad:
                best_sad = sad
                best_dx, best_dy = dx, dy

    use_gmc = (best_dx != 0 or best_dy != 0) and (best_sad < sad0 * 0.88)
    return best_dx, best_dy, use_gmc


def search_mv_diamond(
    curr_tile: np.ndarray,
    ref_y: np.ndarray,
    ty: int,
    tx: int,
    search_range: int = 6,
    gmc: tuple[int, int] = (0, 0),
) -> tuple[int, int, float, float]:
    """Fast Diamond Search ME seeded with both (0,0) and optional Global MV (gx, gy)."""
    h, w = ref_y.shape
    y0, x0 = ty * 16, tx * 16
    sad_zero = float(np.abs(curr_tile - ref_y[y0 : y0 + 16, x0 : x0 + 16]).sum()) / 256.0
    if sad_zero < 2.0:
        return 0, 0, sad_zero, sad_zero

    best_dx, best_dy = 0, 0
    best_sad = sad_zero
    visited: set[tuple[int, int]] = {(0, 0)}

    gx, gy = gmc
    if (gx != 0 or gy != 0) and abs(gx) <= 7 and abs(gy) <= 7:
        ry, rx = y0 + gy, x0 + gx
        if 0 <= ry <= h - 16 and 0 <= rx <= w - 16:
            visited.add((gx, gy))
            sad_g = float(np.abs(curr_tile - ref_y[ry : ry + 16, rx : rx + 16]).sum()) / 256.0
            if sad_g < best_sad:
                best_sad = sad_g
                best_dx, best_dy = gx, gy
                if best_sad < 2.2:
                    return best_dx, best_dy, best_sad, sad_zero

    for _ in range(3):
        cx, cy = best_dx, best_dy
        improved = False
        for odx, ody in _LDSP:
            dx, dy = cx + odx, cy + ody
            if abs(dx) > search_range or abs(dy) > search_range or (dx, dy) in visited:
                continue
            ry, rx = y0 + dy, x0 + dx
            if ry < 0 or ry + 16 > h or rx < 0 or rx + 16 > w:
                continue
            visited.add((dx, dy))
            sad = float(np.abs(curr_tile - ref_y[ry : ry + 16, rx : rx + 16]).sum()) / 256.0
            if sad < best_sad:
                best_sad = sad
                best_dx, best_dy = dx, dy
                improved = True
        if not improved:
            break

    cx, cy = best_dx, best_dy
    for odx, ody in _SDSP:
        dx, dy = cx + odx, cy + ody
        if abs(dx) > 7 or abs(dy) > 7 or (dx, dy) in visited:
            continue
        ry, rx = y0 + dy, x0 + dx
        if ry < 0 or ry + 16 > h or rx < 0 or rx + 16 > w:
            continue
        sad = float(np.abs(curr_tile - ref_y[ry : ry + 16, rx : rx + 16]).sum()) / 256.0
        if sad < best_sad:
            best_sad = sad
            best_dx, best_dy = dx, dy

    return best_dx, best_dy, best_sad, sad_zero


def deblock_tile_seams(y: np.ndarray, strength: float = 10.0) -> np.ndarray:
    """Gentle edge-preserving deblocking ONLY along 16x16 tile boundaries."""
    out = y.copy()
    h, w = out.shape
    for x in range(16, w, 16):
        diff = out[:, x] - out[:, x - 1]
        mask = np.abs(diff) < strength
        delta = np.where(mask, 0.25 * diff, 0.0)
        out[:, x - 1] += delta
        out[:, x] -= delta
    for y_idx in range(16, h, 16):
        diff = out[y_idx, :] - out[y_idx - 1, :]
        mask = np.abs(diff) < strength
        delta = np.where(mask, 0.25 * diff, 0.0)
        out[y_idx - 1, :] += delta
        out[y_idx, :] -= delta
    return np.clip(out, 0.0, 255.0)
