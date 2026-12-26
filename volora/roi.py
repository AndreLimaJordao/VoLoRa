"""Region-of-Interest (ROI) salience detector for VoLoRa encoders.

Computes a per-block/per-tile importance map in `[0.0, 1.0]` and a binary ROI mask
without changing any decoder bitstream format (100% backward-compatible with all RX).

Salience combines:
  1. Temporal motion energy   |Y_t - Y_{t-1}|
  2. Local edge/detail energy (gradient magnitude — faces, objects, drones vs flat sky)
  3. Gentle center prior      (subjects tend to sit near the frame center)
  4. Optional Haar face box   (used automatically when OpenCV is installed)
"""

from __future__ import annotations

import numpy as np

_FACE_CASCADE = None
_FACE_CASCADE_TRIED = False


def _detect_faces_mask(y_u8: np.ndarray, tile_size: int) -> np.ndarray | None:
    """Optional fast face ROI boost when OpenCV + haarcascade is available."""
    global _FACE_CASCADE, _FACE_CASCADE_TRIED
    if not _FACE_CASCADE_TRIED:
        _FACE_CASCADE_TRIED = True
        try:
            import cv2

            xml_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(xml_path)
            if not cascade.empty():
                _FACE_CASCADE = cascade
        except Exception:
            _FACE_CASCADE = None

    if _FACE_CASCADE is None:
        return None

    h, w = y_u8.shape
    th, tw = h // tile_size, w // tile_size
    try:
        faces = _FACE_CASCADE.detectMultiScale(
            y_u8,
            scaleFactor=1.2,
            minNeighbors=3,
            minSize=(max(16, tile_size), max(16, tile_size)),
        )
    except Exception:
        return None
    if len(faces) == 0:
        return None

    mask = np.zeros((th, tw), dtype=np.float32)
    for x, y, fw, fh in faces:
        c0 = max(0, x // tile_size)
        c1 = min(tw, (x + fw + tile_size - 1) // tile_size)
        r0 = max(0, y // tile_size)
        r1 = min(th, (y + fh + tile_size - 1) // tile_size)
        mask[r0:r1, c0:c1] = 1.0
    return mask


def compute_roi_map(
    y_plane: np.ndarray,
    prev_y_plane: np.ndarray | None = None,
    tile_size: int = 16,
    roi_fraction: float = 0.35,
    detect_faces: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-tile salience score `[0..1]` and boolean ROI mask `(th, tw)`.

    Args:
        y_plane: Luminance plane `(H, W)` (float32 or uint8).
        prev_y_plane: Previous luminance plane `(H, W)` or None on first frame.
        tile_size: Block/tile size (`8` or `16`).
        roi_fraction: Target fraction of tiles marked as high-priority ROI (`0.15..0.60`).
        detect_faces: Try optional OpenCV Haar face boost when available.

    Returns:
        `(scores, roi_mask)`:
          - `scores`: float32 `(th, tw)` in `[0.0, 1.0]`
          - `roi_mask`: bool `(th, tw)` where True marks ROI tiles.
    """
    
    y = y_plane.astype(np.float32, copy=False)
    h, w = y.shape
    th = h // tile_size
    tw = w // tile_size
    if th == 0 or tw == 0:
        return np.ones((max(1, th), max(1, tw)), dtype=np.float32), np.ones((max(1, th), max(1, tw)), dtype=bool)

    y_crop = y[: th * tile_size, : tw * tile_size]

    # 1. Edge / detail salience (fast gradient magnitude)
    gx = np.abs(np.diff(y_crop, axis=1, prepend=y_crop[:, :1]))
    gy = np.abs(np.diff(y_crop, axis=0, prepend=y_crop[:1, :]))
    grad = (gx + gy).reshape(th, tile_size, tw, tile_size).mean(axis=(1, 3))
    grad_norm = grad / max(1e-3, float(np.percentile(grad, 95)))
    grad_norm = np.clip(grad_norm, 0.0, 1.0)

    # 2. Temporal motion salience
    if prev_y_plane is not None and prev_y_plane.shape == y.shape:
        py_crop = prev_y_plane[: th * tile_size, : tw * tile_size].astype(np.float32, copy=False)
        mot = np.abs(y_crop - py_crop).reshape(th, tile_size, tw, tile_size).mean(axis=(1, 3))
        mot_norm = mot / max(4.0, float(np.percentile(mot, 95)))
        mot_norm = np.clip(mot_norm, 0.0, 1.0)
    else:
        mot_norm = np.zeros((th, tw), dtype=np.float32)

    # 3. Gentle center prior
    yy = np.linspace(-1.0, 1.0, th, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, tw, dtype=np.float32)[None, :]
    center = np.exp(-1.1 * (xx * xx + yy * yy))

    if prev_y_plane is not None:
        scores = 0.45 * mot_norm + 0.35 * grad_norm + 0.20 * center
    else:
        scores = 0.65 * grad_norm + 0.35 * center

    # 4. Optional face boost
    if detect_faces:
        face_m = _detect_faces_mask(np.clip(y_crop, 0, 255).astype(np.uint8), tile_size)
        if face_m is not None:
            scores = np.maximum(scores, 0.95 * face_m)

    scores = np.clip(scores, 0.0, 1.0).astype(np.float32)
    frac = float(np.clip(roi_fraction, 0.10, 0.80))
    thresh = float(np.quantile(scores, 1.0 - frac))
    roi_mask = scores >= max(thresh, 0.20)
    return scores, roi_mask


def roi_priority_weights(
    y_plane: np.ndarray,
    prev_y_plane: np.ndarray | None = None,
    tile_size: int = 16,
    roi_boost: float = 1.85,
    bg_scale: float = 0.60,
    roi_fraction: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(weights, roi_mask)` where ROI tiles get `roi_boost` and background gets `bg_scale`."""
    scores, roi_mask = compute_roi_map(
        y_plane,
        prev_y_plane=prev_y_plane,
        tile_size=tile_size,
        roi_fraction=roi_fraction,
    )
    weights = np.where(roi_mask, roi_boost * (0.85 + 0.30 * scores), bg_scale * (0.75 + 0.40 * scores))
    return weights.astype(np.float32), roi_mask
