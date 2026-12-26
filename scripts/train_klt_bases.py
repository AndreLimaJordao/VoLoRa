#!/usr/bin/env python3
"""Offline 8-Class Switched KLT (Karhunen-Loève Transform) Basis Trainer for VoLoRa-KLT-UEP.

Extracts 8x8 luma patches from the 24 real Kodak photographs (`data/kodak/*.png`) + VoLoRa
scenes, partitions them into 8 directional/structural classes, and computes the exact
orthonormal Karhunen-Loève Transform (PCA eigenvectors of the 64x64 covariance matrix)
for each class.

Output: `volora/models/volora_klt_bases.npz` (shape: (8, 64, 64) float32).
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from volora.sources import SCENES


def _classify_patch_orientation(p8: np.ndarray) -> int:
    """Assign an 8x8 patch to one of 8 structural/directional classes (0..7)."""
    gx = p8[:, 1:] - p8[:, :-1]
    gy = p8[1:, :] - p8[:-1, :]
    ex = float(np.mean(gx * gx))
    ey = float(np.mean(gy * gy))
    tot = ex + ey
    if tot < 25.0:
        return 0  # Smooth / flat / gentle gradient

    # Diagonal gradients
    d1 = p8[1:, 1:] - p8[:-1, :-1]  # +45 deg
    d2 = p8[1:, :-1] - p8[:-1, 1:]  # -45 deg
    ed1 = float(np.mean(d1 * d1))
    ed2 = float(np.mean(d2 * d2))

    # Dominant direction
    ratio_hv = ex / max(1e-5, ey)
    ratio_diag = ed1 / max(1e-5, ed2)

    if ratio_hv > 2.2:
        return 1  # Strong vertical edge (horizontal gradient)
    if ratio_hv < 0.45:
        return 2  # Strong horizontal edge (vertical gradient)
    if ratio_diag > 1.8:
        return 3  # Diagonal -45° edge
    if ratio_diag < 0.55:
        return 4  # Diagonal +45° edge

    # Split remaining isotropic / mixed patches by energy & high-freq texture
    var = float(np.var(p8))
    hf_ratio = tot / max(1.0, var)
    if hf_ratio > 0.85:
        return 5  # Fine texture / detail
    if var > 900.0:
        return 6  # High-contrast corner / object boundary
    return 7      # General natural structure


def _compute_klt_basis(patches_nx64: np.ndarray) -> np.ndarray:
    """Compute exact 64x64 orthonormal KLT basis (rows = eigenvectors sorted by eigenvalue desc)."""
    # Keep DC as basis vector 0 (exact constant 1/8) so DC quantization matches perceptual brightness
    dc_vec = np.full(64, 1.0 / 8.0, dtype=np.float64)
    centered = patches_nx64.astype(np.float64) - np.mean(patches_nx64, axis=1, keepdims=True)
    cov = (centered.T @ centered) / max(1, len(centered))
    # Project out DC subspace to guarantee exact orthogonality with dc_vec
    proj = np.eye(64, dtype=np.float64) - np.outer(dc_vec, dc_vec)
    cov_ac = proj @ cov @ proj
    eigvals, eigvecs = np.linalg.eigh(cov_ac)
    order = np.argsort(eigvals)[::-1]
    ac_vecs = eigvecs[:, order[:63]].T  # (63, 64)

    basis = np.vstack([dc_vec[None, :], ac_vecs])
    # Re-orthonormalize via QR for numerical perfection (B @ B.T == I)
    q, _ = np.linalg.qr(basis.T)
    basis_ortho = q.T.astype(np.float32)
    # Ensure row 0 has positive DC sign
    if basis_ortho[0].sum() < 0:
        basis_ortho[0] = -basis_ortho[0]
    return basis_ortho


def main() -> None:
    frames: list[np.ndarray] = []
    kodak_dir = REPO_ROOT / "data" / "kodak"
    if kodak_dir.exists():
        for f in sorted(kodak_dir.glob("*.png")):
            try:
                im = Image.open(f).convert("RGB")
                for sz in ((240, 160), (160, 112)):
                    arr = np.asarray(im.resize(sz, Image.Resampling.BILINEAR), dtype=np.uint8)
                    frames.append(arr)
                    frames.append(arr[:, ::-1, :].copy())
            except Exception:
                continue
    for _, gen in SCENES.items():
        frames.extend(gen(num_frames=16, width=160, height=112, fps=5.0))

    buckets: list[list[np.ndarray]] = [[] for _ in range(8)]
    all_patches: list[np.ndarray] = []
    for f in frames:
        y = (0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]).astype(np.float32)
        h, w = y.shape
        for y0 in range(0, h - 7, 6):
            for x0 in range(0, w - 7, 6):
                p8 = y[y0 : y0 + 8, x0 : x0 + 8]
                cls = _classify_patch_orientation(p8)
                flat = p8.ravel()
                buckets[cls].append(flat)
                all_patches.append(flat)

    all_arr = np.asarray(all_patches, dtype=np.float32)
    bases = np.zeros((8, 64, 64), dtype=np.float32)
    for cls in range(8):
        pts = np.asarray(buckets[cls], dtype=np.float32) if len(buckets[cls]) >= 128 else all_arr
        bases[cls] = _compute_klt_basis(pts)
        ortho_err = float(np.max(np.abs(bases[cls] @ bases[cls].T - np.eye(64, dtype=np.float32))))
        print(f"  [KLT class {cls}] patches={len(buckets[cls]):5d} | ortho_err={ortho_err:.2e}")

    out_path = REPO_ROOT / "volora" / "models" / "volora_klt_bases.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, bases=bases)
    print(f"[OK] 8 bases KLT salvas em: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
