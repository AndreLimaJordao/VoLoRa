"""VoLoRa-Neural-VQ, Residual Vector-Quantized Latent Video CODEC (CodecProfile 0x10).

Neural-VQ-inspired latent video codec designed for extreme ultra-low-bitrate LoRa links (4-30 kbps):

Architecture (2-Stage Residual VQ / VQ-VAE-2 style on 8x8 latent patches):
- Learned-style 256-entry L2-normalized 8x8 visual dictionary (`BASE_CODEBOOK` + `ENH_CODEBOOK`):
  * Covers oriented edges (16 angles x phase shifts), gradients, corners, blobs, textures,
    and DCT-like structural atoms — plus offline K-means/LBG trainer `train_vq_codebook()`
    so you can specialize the codebook to your own camera/drone dataset and save/load `.npz`.
- BASE layer (`DATA_BASE`, strong RS-FEC):
  * Supports `MV_COPY` (18 bits), `INTRA_VQ`, `INTER_ZERO_VQ`, `INTER_MV_VQ`.
  * Each 16x16 luma tile = 4x 8x8 patches, each encoded as:
      - DC/mean (6-bit quantized) + gain (4-bit) + 8-bit codebook index (only ~18 bits per 8x8 block!)
      - Or 1-bit skip when patch residual energy is tiny!
  * Optional 4:2:0 chroma mean/gradient (2x 6-bit DC for Cb/Cr, skipped in P&B mode).
- ENHANCEMENT layer (`DATA_ENH`, best-effort, zero temporal drift):
  * 2nd-stage Residual VQ (RVQ): encodes the residual between original 8x8 patch and Base
    reconstruction using `ENH_CODEBOOK` (1-bit active + 4-bit gain + 8-bit atom index).
- Display-only 16x16 tile-seam deblocking + auto-resolution from `dim_byte`.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .codec import (
    BitReader,
    BitWriter,
    MODE_INTER_MV,
    MODE_INTER_ZERO,
    MODE_INTRA,
    MODE_MV_COPY,
    _extract_mv_chroma,
    rgb_to_ycbcr420,
    ycbcr420_to_rgb,
)
from .codec_wavelet import ScalableEncodedFrame
from .media import normalize_input_frame, validate_codec_dims
from .protocol import CodecProfile
from .roi import roi_priority_weights
from .wavelet_ops import deblock_tile_seams, search_mv_diamond

def _build_structured_codebook(seed: int = 2026, fine: bool = False) -> np.ndarray:
    """Build a 256 x 64 unit-norm zero-mean visual patch dictionary (8x8 patches).

    Atoms cover:
    - Oriented step/sigmoid edges (multiple angles & offsets)
    - Linear & quadratic gradients
    - 2D Gabor / cosine waves (textures & stripes)
    - Blobs, corners, and center-surround spots
    """
    yy, xx = np.mgrid[0:8, 0:8].astype(np.float32)
    xn = (xx - 3.5) / 3.5  # [-1..+1]
    yn = (yy - 3.5) / 3.5
    atoms: list[np.ndarray] = []

    def _add(patch: np.ndarray) -> None:
        p = patch.astype(np.float32) - float(np.mean(patch))
        norm = float(np.linalg.norm(p))
        if norm > 1e-5:
            atoms.append((p / norm).ravel())

    # 1. Oriented smooth/sharp edges (16 angles x 4 offsets = 64 atoms)
    sharpness = 5.5 if fine else 3.2
    for a_idx in range(16):
        theta = (math.pi * a_idx) / 16.0
        proj = math.cos(theta) * xn + math.sin(theta) * yn
        for off in (-0.55, -0.18, 0.18, 0.55):
            _add(np.tanh(sharpness * (proj - off)))

    # 2. 2D Cosine / DCT-like basis atoms (low & mid frequencies = 64 atoms)
    freq_range = range(1, 6) if fine else range(0, 5)
    for u in freq_range:
        for v in freq_range:
            if u == 0 and v == 0:
                continue
            cu = np.cos(((2 * xx + 1) * u * math.pi) / 16.0)
            cv = np.cos(((2 * yy + 1) * v * math.pi) / 16.0)
            _add(cu * cv)
            _add(-cu * cv)

    # 3. Corners & wedges (32 atoms)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for ox in (-0.35, 0.0, 0.35):
                for oy in (-0.35, 0.35):
                    corner = np.tanh(4.0 * (sx * (xn - ox))) * np.tanh(4.0 * (sy * (yn - oy)))
                    _add(corner)

    # 4. Gaussian blobs & bars (center-surround, eyes, vehicles, HUD text strokes)
    for cx in (-0.5, 0.0, 0.5):
        for cy in (-0.5, 0.0, 0.5):
            for sigma in (0.38, 0.72):
                g = np.exp(-((xn - cx) ** 2 + (yn - cy) ** 2) / (2.0 * sigma * sigma))
                _add(g)
                _add(-g)

    # 5. Thin bars & lines (16 angles x 2 widths)
    for a_idx in range(16):
        theta = (math.pi * a_idx) / 16.0
        proj = math.cos(theta) * xn + math.sin(theta) * yn
        for w_bar in (0.22, 0.45):
            bar = np.exp(-(proj * proj) / (2.0 * w_bar * w_bar))
            _add(bar)
            _add(-bar)

    # Deduplicate / trim or pad to exactly 256 atoms
    mat = np.asarray(atoms[:256], dtype=np.float32)
    if mat.shape[0] < 256:
        rng = np.random.default_rng(seed)
        extra = rng.standard_normal((256 - mat.shape[0], 64)).astype(np.float32)
        extra -= extra.mean(axis=1, keepdims=True)
        extra /= np.maximum(np.linalg.norm(extra, axis=1, keepdims=True), 1e-5)
        mat = np.vstack([mat, extra])
    return mat


DEFAULT_PRETRAINED_PATH = Path(__file__).resolve().parent / "models" / "volora_vq_pretrained.npz"


def _load_default_codebooks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if DEFAULT_PRETRAINED_PATH.exists():
        try:
            data = np.load(DEFAULT_PRETRAINED_PATH)
            base = data["base"].astype(np.float32)
            enh = data["enh"].astype(np.float32)
            enh2 = data["enh2"].astype(np.float32) if "enh2" in data else enh
            return base, enh, enh2
        except Exception:
            pass
    b = _build_structured_codebook(seed=2026, fine=False)
    e = _build_structured_codebook(seed=4096, fine=True)
    return b, e, e


_BASE_CODEBOOK, _ENH_CODEBOOK, _ENH2_CODEBOOK = _load_default_codebooks()


def train_vq_codebook(frames: list[np.ndarray], codebook_size: int = 256, iters: int = 12, seed: int = 42) -> np.ndarray:
    """Offline K-means / LBG trainer to specialize an 8x8 VQ codebook on custom video frames."""

    patches: list[np.ndarray] = []
    for f in frames:
        y = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
        h, w = y.shape
        for y0 in range(0, h - 7, 8):
            for x0 in range(0, w - 7, 8):
                p = y[y0 : y0 + 8, x0 : x0 + 8].astype(np.float32).ravel()
                p = p - float(np.mean(p))
                n = float(np.linalg.norm(p))
                if n > 8.0:
                    patches.append(p / n)
    if len(patches) < codebook_size:
        return _BASE_CODEBOOK.copy()

    data = np.asarray(patches, dtype=np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(data), size=codebook_size, replace=False)
    cb = data[idx].copy()

    for _ in range(iters):
        sims = data @ cb.T
        assign = np.argmax(sims, axis=1)
        for k in range(codebook_size):
            mask = assign == k
            if np.any(mask):
                c = data[mask].mean(axis=0)
                c -= float(c.mean())
                n = float(np.linalg.norm(c))
                if n > 1e-5:
                    cb[k] = c / n
    return cb


def load_vq_codebooks(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load custom trained (base_cb, enh_cb, enh2_cb) from a .npz file."""

    data = np.load(path)
    base = data["base"].astype(np.float32)
    enh = data["enh"].astype(np.float32)
    enh2 = data["enh2"].astype(np.float32) if "enh2" in data else enh
    return base, enh, enh2


# Quantization gain scales for 8 QP levels (higher QP -> coarser gain & higher skip threshold)
NEURAL_QP_GAIN_MAX: tuple[float, ...] = (320.0, 290.0, 260.0, 230.0, 200.0, 170.0, 145.0, 120.0)
NEURAL_QP_SKIP_NORM: tuple[float, ...] = (8.0, 12.0, 17.0, 24.0, 32.0, 42.0, 56.0, 74.0)

_FLAG_ENH = 0x08
_FLAG_ZLIB = 0x04


def _vq_match_8x8(patch: np.ndarray, codebook: np.ndarray, max_gain: float, skip_norm: float) -> tuple[bool, int, int, np.ndarray]:
    """Match a zero-mean 8x8 patch against a 256-entry unit-norm VQ codebook.
    Returns: (active, atom_idx, gain_q[0..15], reconstructed_8x8)
    """

    flat = patch.ravel()
    norm = float(np.linalg.norm(flat))
    if norm < skip_norm:
        return False, 0, 0, np.zeros((8, 8), dtype=np.float32)

    dots = codebook @ flat
    best_idx = int(np.argmax(dots))
    best_dot = float(dots[best_idx])
    if best_dot < skip_norm * 0.65:
        return False, 0, 0, np.zeros((8, 8), dtype=np.float32)

    # Non-linear sqrt gain quantization gives finer precision for small residuals!
    ratio = min(1.0, max(0.0, best_dot / max_gain))
    gain_q = int(np.clip(round(math.sqrt(ratio) * 15.0), 1, 15))
    gain_val = ((gain_q / 15.0) ** 2) * max_gain
    recon = (codebook[best_idx] * gain_val).reshape(8, 8)
    return True, best_idx, gain_q, recon


def _vq_recon_8x8(codebook: np.ndarray, atom_idx: int, gain_q: int, max_gain: float) -> np.ndarray:
    gain_val = ((gain_q / 15.0) ** 2) * max_gain
    return (codebook[atom_idx] * gain_val).reshape(8, 8)

@dataclass
class NeuralVQConfig:
    width: int = 160
    height: int = 112
    qp_index: int = 2
    intra_refresh_tiles: int = 6
    dirty_mse_threshold: float = 12.0
    enh_mse_threshold: float = 14.0
    mv_search_range: int = 6
    enable_chroma: bool = True
    enable_zlib: bool = True
    enable_deblock: bool = True
    enable_roi: bool = False
    temporal_denoise: float = 0.10
    base_budget_share: float = 0.56
    max_packet_payload: int = 244
    codebook_path: str | None = None


class VoLoRaNeuralVQEncoder:
    """2-Stage Residual Vector-Quantized Latent Encoder (CodecProfile 0x10)."""

    def __init__(self, cfg: NeuralVQConfig) -> None:
        tiles_x, tiles_y = validate_codec_dims(cfg.width, cfg.height)
        if cfg.max_packet_payload > 246:
            raise ValueError(f"max_packet_payload={cfg.max_packet_payload} exceeds 246 B")
        self.cfg = cfg
        self.tiles_x = tiles_x
        self.tiles_y = tiles_y
        self.num_tiles = tiles_x * tiles_y
        self.frame_id = 0

        if cfg.codebook_path:
            self.vq_base_cb, self.vq_enh_cb, self.vq_enh2_cb = load_vq_codebooks(cfg.codebook_path)
        else:
            self.vq_base_cb = _BASE_CODEBOOK
            self.vq_enh_cb = _ENH_CODEBOOK
            self.vq_enh2_cb = _ENH2_CODEBOOK

        self.ref_base_y = np.full((cfg.height, cfg.width), 128.0, dtype=np.float32)
        self.ref_base_cb = np.full((cfg.height // 2, cfg.width // 2), 128.0, dtype=np.float32)
        self.ref_base_cr = np.full((cfg.height // 2, cfg.width // 2), 128.0, dtype=np.float32)

        self.enh_y = np.zeros((cfg.height, cfg.width), dtype=np.float32)
        self.enh_cb = np.zeros((cfg.height // 2, cfg.width // 2), dtype=np.float32)
        self.enh_cr = np.zeros((cfg.height // 2, cfg.width // 2), dtype=np.float32)

        self.prev_src_y: np.ndarray | None = None
        self.tile_age = np.arange(self.num_tiles, dtype=np.int32) + 100
        self._intra_cursor = 0

    def _write_base_tile(
        self,
        bw: BitWriter,
        tid: int,
        mode: int,
        dx: int,
        dy: int,
        y_curr: np.ndarray,
        cb_curr: np.ndarray,
        cr_curr: np.ndarray,
        qp_idx: int,
        keep_enh: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ty, tx = divmod(tid, self.tiles_x)
        y0, x0 = ty * 16, tx * 16
        cy0, cx0 = ty * 8, tx * 8

        tile_y = y_curr[y0 : y0 + 16, x0 : x0 + 16]
        tile_cb = cb_curr[cy0 : cy0 + 8, cx0 : cx0 + 8]
        tile_cr = cr_curr[cy0 : cy0 + 8, cx0 : cx0 + 8]

        bw.write_bits(tid, 8)
        bw.write_bits(mode, 2)

        if mode == MODE_MV_COPY:
            bw.write_bits((dx + 7) & 0x0F, 4)
            bw.write_bits((dy + 7) & 0x0F, 4)
            ry = self.ref_base_y[y0 + dy : y0 + dy + 16, x0 + dx : x0 + dx + 16].copy()
            rcb = _extract_mv_chroma(self.ref_base_cb, ty, tx, dx, dy).copy()
            rcr = _extract_mv_chroma(self.ref_base_cr, ty, tx, dx, dy).copy()
            return ry, rcb, rcr

        bw.write_bits(1 if keep_enh else 0, 1)

        if mode == MODE_INTRA:
            pred_y = np.full((16, 16), 128.0, dtype=np.float32)
            pred_cb = np.full((8, 8), 128.0, dtype=np.float32)
            pred_cr = np.full((8, 8), 128.0, dtype=np.float32)
        elif mode == MODE_INTER_ZERO:
            pred_y = self.ref_base_y[y0 : y0 + 16, x0 : x0 + 16]
            pred_cb = self.ref_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8]
            pred_cr = self.ref_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8]
        else:  # MODE_INTER_MV
            bw.write_bits((dx + 7) & 0x0F, 4)
            bw.write_bits((dy + 7) & 0x0F, 4)
            pred_y = self.ref_base_y[y0 + dy : y0 + dy + 16, x0 + dx : x0 + dx + 16]
            pred_cb = _extract_mv_chroma(self.ref_base_cb, ty, tx, dx, dy)
            pred_cr = _extract_mv_chroma(self.ref_base_cr, ty, tx, dx, dy)

        res_y = tile_y - pred_y
        max_gain = NEURAL_QP_GAIN_MAX[qp_idx]
        skip_norm = NEURAL_QP_SKIP_NORM[qp_idx]
        recon_y = np.empty((16, 16), dtype=np.float32)

        for by in (0, 8):
            for bx in (0, 8):
                sub = res_y[by : by + 8, bx : bx + 8]
                dc = float(np.mean(sub))
                # Signed 6-bit DC step=4 (-124..+124)
                dc_q = int(np.clip(round(dc / 4.0), -31, 31))
                dc_rec = float(dc_q * 4.0)
                active, atom_idx, gain_q, ac_rec = _vq_match_8x8(sub - dc_rec, self.vq_base_cb, max_gain, skip_norm)
                if dc_q == 0 and not active:
                    bw.write_bits(0, 1)  # 1-bit skip!
                    recon_y[by : by + 8, bx : bx + 8] = pred_y[by : by + 8, bx : bx + 8]
                else:
                    bw.write_bits(1, 1)
                    bw.write_bits((dc_q + 31) & 0x3F, 6)
                    if active:
                        bw.write_bits(1, 1)
                        bw.write_bits(gain_q, 4)
                        bw.write_bits(atom_idx, 8)
                        recon_y[by : by + 8, bx : bx + 8] = np.clip(pred_y[by : by + 8, bx : bx + 8] + dc_rec + ac_rec, 0.0, 255.0)
                    else:
                        bw.write_bits(0, 1)
                        recon_y[by : by + 8, bx : bx + 8] = np.clip(pred_y[by : by + 8, bx : bx + 8] + dc_rec, 0.0, 255.0)

        if self.cfg.enable_chroma:
            cb_dc = int(np.clip(round(float(np.mean(tile_cb - pred_cb)) / 4.0), -31, 31))
            cr_dc = int(np.clip(round(float(np.mean(tile_cr - pred_cr)) / 4.0), -31, 31))
            if cb_dc == 0 and cr_dc == 0:
                bw.write_bits(0, 1)
                recon_cb = pred_cb.copy()
                recon_cr = pred_cr.copy()
            else:
                bw.write_bits(1, 1)
                bw.write_bits((cb_dc + 31) & 0x3F, 6)
                bw.write_bits((cr_dc + 31) & 0x3F, 6)
                recon_cb = np.clip(pred_cb + cb_dc * 4.0, 0.0, 255.0)
                recon_cr = np.clip(pred_cr + cr_dc * 4.0, 0.0, 255.0)
        else:
            recon_cb = np.full((8, 8), 128.0, dtype=np.float32)
            recon_cr = np.full((8, 8), 128.0, dtype=np.float32)

        return recon_y, recon_cb, recon_cr

    def _write_enh_tile(
        self,
        bw: BitWriter,
        tid: int,
        res_y: np.ndarray,
        qp_idx: int,
        is_roi: bool | None = None,
    ) -> np.ndarray:
        """2nd + 3rd-stage Residual VQ (RVQ-3) for crisp fine detail."""

        bw.write_bits(tid, 8)
        max_gain2 = NEURAL_QP_GAIN_MAX[qp_idx] * 0.65
        skip_norm2 = NEURAL_QP_SKIP_NORM[qp_idx] * 0.72
        max_gain3 = NEURAL_QP_GAIN_MAX[qp_idx] * 0.42
        # When ROI is enabled, concentrate Stage-3 refinement bits on ROI tiles
        if is_roi is True:
            skip_norm3 = NEURAL_QP_SKIP_NORM[qp_idx] * 0.50
        elif is_roi is False:
            skip_norm3 = NEURAL_QP_SKIP_NORM[qp_idx] * 1.15
        else:
            skip_norm3 = NEURAL_QP_SKIP_NORM[qp_idx] * 0.68
        enh_y = np.zeros((16, 16), dtype=np.float32)
        for by in (0, 8):
            for bx in (0, 8):
                sub = res_y[by : by + 8, bx : bx + 8]
                sub_zm = sub - float(np.mean(sub))
                active2, idx2, g2, rec2 = _vq_match_8x8(sub_zm, self.vq_enh_cb, max_gain2, skip_norm2)
                if active2:
                    bw.write_bits(1, 1)
                    bw.write_bits(g2, 4)
                    bw.write_bits(idx2, 8)
                    # Stage-3 RVQ on remaining fine residual!
                    rem3 = sub_zm - rec2
                    active3, idx3, g3, rec3 = _vq_match_8x8(rem3, self.vq_enh2_cb, max_gain3, skip_norm3)
                    if active3:
                        bw.write_bits(1, 1)
                        bw.write_bits(g3, 4)
                        bw.write_bits(idx3, 8)
                        enh_y[by : by + 8, bx : bx + 8] = rec2 + rec3
                    else:
                        bw.write_bits(0, 1)
                        enh_y[by : by + 8, bx : bx + 8] = rec2
                else:
                    bw.write_bits(0, 1)
        return enh_y

    def encode_frame(
        self,
        rgb: np.ndarray,
        base_budget_bytes: int,
        enh_budget_bytes: int,
        qp_override: int | None = None,
        max_base_packets: int | None = None,
        max_enh_packets: int | None = None,
    ) -> ScalableEncodedFrame:
        if rgb.ndim != 3 or rgb.shape[0] != self.cfg.height or rgb.shape[1] != self.cfg.width or rgb.shape[2] != 3:
            rgb = normalize_input_frame(rgb, self.cfg.width, self.cfg.height)
        y, cb, cr = rgb_to_ycbcr420(rgb, enable_chroma=self.cfg.enable_chroma)

        prev_y_for_roi = self.prev_src_y
        if self.prev_src_y is not None and self.cfg.temporal_denoise > 0.0:
            diff = np.abs(y - self.prev_src_y)
            alpha = np.where(diff < 10.0, self.cfg.temporal_denoise, 0.0)
            y = (1.0 - alpha) * y + alpha * self.prev_src_y
        self.prev_src_y = y.copy()

        if self.cfg.enable_roi:
            roi_w, roi_mask = roi_priority_weights(y, prev_y_for_roi, tile_size=16)
        else:
            roi_w, roi_mask = None, None

        qp_idx = self.cfg.qp_index if qp_override is None else int(np.clip(qp_override, 0, 7))
        self.tile_age += 1

        disp_prev_y = np.clip(self.ref_base_y + self.enh_y, 0.0, 255.0)
        total_b = base_budget_bytes + enh_budget_bytes
        if self.frame_id < 2:
            base_budget_bytes = int(total_b * 0.85)
            enh_budget_bytes = total_b - base_budget_bytes

        forced_intra: set[int] = set()
        for _ in range(min(self.cfg.intra_refresh_tiles, self.num_tiles)):
            forced_intra.add(self._intra_cursor)
            self._intra_cursor = (self._intra_cursor + 1) % self.num_tiles

        eff_thresh = max(6.0, self.cfg.dirty_mse_threshold * (0.5 + 0.3 * qp_idx))
        candidates: list[tuple[float, int, int, int, int]] = []

        for tid in range(self.num_tiles):
            ty, tx = divmod(tid, self.tiles_x)
            y0, x0 = ty * 16, tx * 16
            curr_y = y[y0 : y0 + 16, x0 : x0 + 16]
            mse_y = float(np.mean((curr_y - disp_prev_y[y0 : y0 + 16, x0 : x0 + 16]) ** 2))
            if roi_w is not None:
                mse_y *= float(roi_w[ty, tx])
            is_forced = tid in forced_intra

            if not is_forced and self.frame_id > 0 and mse_y < eff_thresh:
                continue

            if is_forced or self.frame_id == 0:
                candidates.append((mse_y + 2000.0 + float(self.tile_age[tid]) * 2.0, tid, MODE_INTRA, 0, 0))
            else:
                dx, dy, sad_mv, sad_zero = search_mv_diamond(curr_y, disp_prev_y, ty, tx, self.cfg.mv_search_range)
                if (dx != 0 or dy != 0) and sad_mv < sad_zero * 0.78:
                    if sad_mv < 6.0:
                        candidates.append((mse_y * 8.0 + 1600.0, tid, MODE_MV_COPY, dx, dy))
                    else:
                        candidates.append((mse_y * 1.2 + float(self.tile_age[tid]) * 0.5, tid, MODE_INTER_MV, dx, dy))
                else:
                    var_c = float(np.var(curr_y))
                    mode = MODE_INTRA if mse_y > var_c * 1.15 and mse_y > 450.0 else MODE_INTER_ZERO
                    candidates.append((mse_y + float(self.tile_age[tid]) * 0.5, tid, mode, 0, 0))

        candidates.sort(key=lambda item: item[0], reverse=True)

        hdr_size = 3
        max_pkt = self.cfg.max_packet_payload
        dim_byte = ((self.tiles_x & 0x0F) << 4) | (self.tiles_y & 0x0F)
        base_flags_tmpl = ((qp_idx & 0x07) << 5) | ((1 if self.cfg.enable_chroma else 0) << 4)

        base_packets: list[bytes] = []
        base_bytes = 0
        cur_bw = BitWriter()
        cur_cnt = 0

        next_base_y = self.ref_base_y.copy()
        next_base_cb = self.ref_base_cb.copy()
        next_base_cr = self.ref_base_cr.copy()
        next_enh_y = self.enh_y.copy()

        tiles_intra = tiles_inter = tiles_mv_copy = 0

        def _pack(flags_b: int, cnt: int, raw: bytes) -> bytes:
            pl = raw
            if self.cfg.enable_zlib and len(raw) >= 28:
                comp = zlib.compress(raw, level=6)
                if len(comp) < len(raw):
                    flags_b |= _FLAG_ZLIB
                    pl = comp
            return struct.pack("<BBB", flags_b, cnt, dim_byte) + pl

        def flush_base() -> None:
            nonlocal cur_bw, cur_cnt, base_bytes
            if cur_cnt == 0:
                return
            p = _pack(base_flags_tmpl, cur_cnt, cur_bw.to_bytes())
            base_packets.append(p)
            base_bytes += len(p)
            cur_bw = BitWriter()
            cur_cnt = 0

        for _, tid, mode, dx, dy in candidates:
            ty, tx = divmod(tid, self.tiles_x)
            y0, x0 = ty * 16, tx * 16
            cy0, cx0 = ty * 8, tx * 8

            old_enh_t = self.enh_y[y0 : y0 + 16, x0 : x0 + 16]
            keep_enh = False
            if mode != MODE_MV_COPY and float(np.max(np.abs(old_enh_t))) > 1.0:
                curr_t = y[y0 : y0 + 16, x0 : x0 + 16]
                ref_b = self.ref_base_y[y0 : y0 + 16, x0 : x0 + 16]
                if float(np.mean((curr_t - np.clip(ref_b + old_enh_t, 0.0, 255.0)) ** 2)) < float(np.mean((curr_t - ref_b) ** 2)) * 0.90:
                    keep_enh = True

            snap_len, snap_cur, snap_nb = len(cur_bw._buf), cur_bw._cur, cur_bw._nbits
            ry, rcb, rcr = self._write_base_tile(cur_bw, tid, mode, dx, dy, y, cb, cr, qp_idx, keep_enh)
            pkt_len = hdr_size + cur_bw.byte_length

            if pkt_len > max_pkt or cur_cnt >= 255:
                del cur_bw._buf[snap_len:]
                cur_bw._cur, cur_bw._nbits = snap_cur, snap_nb
                if cur_cnt == 0:
                    continue
                if max_base_packets is not None and len(base_packets) + 1 >= max_base_packets:
                    break
                flush_base()
                ry, rcb, rcr = self._write_base_tile(cur_bw, tid, mode, dx, dy, y, cb, cr, qp_idx, keep_enh)
                pkt_len = hdr_size + cur_bw.byte_length
                if pkt_len > max_pkt:
                    cur_bw = BitWriter()
                    continue

            if base_bytes + pkt_len > base_budget_bytes and (base_bytes > 0 or cur_cnt > 0):
                del cur_bw._buf[snap_len:]
                cur_bw._cur, cur_bw._nbits = snap_cur, snap_nb
                break

            cur_cnt += 1
            next_base_y[y0 : y0 + 16, x0 : x0 + 16] = ry
            next_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = rcb
            next_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = rcr

            if mode == MODE_MV_COPY:
                next_enh_y[y0 : y0 + 16, x0 : x0 + 16] = self.enh_y[y0 + dy : y0 + dy + 16, x0 + dx : x0 + dx + 16]
                tiles_mv_copy += 1
            else:
                if not keep_enh:
                    next_enh_y[y0 : y0 + 16, x0 : x0 + 16] = 0.0
                if mode == MODE_INTRA:
                    tiles_intra += 1
                    self.tile_age[tid] = 0
                else:
                    tiles_inter += 1

        flush_base()

        eff_enh_budget = enh_budget_bytes + max(0, base_budget_bytes - base_bytes)
        enh_cands: list[tuple[float, int]] = []
        eff_enh_th = max(6.0, self.cfg.enh_mse_threshold * (0.4 + 0.3 * qp_idx))
        for tid in range(self.num_tiles):
            ty, tx = divmod(tid, self.tiles_x)
            y0, x0 = ty * 16, tx * 16
            disp = np.clip(next_base_y[y0 : y0 + 16, x0 : x0 + 16] + next_enh_y[y0 : y0 + 16, x0 : x0 + 16], 0.0, 255.0)
            mse_e = float(np.mean((y[y0 : y0 + 16, x0 : x0 + 16] - disp) ** 2))
            if roi_w is not None:
                mse_e *= float(roi_w[ty, tx])
            if mse_e >= eff_enh_th:
                enh_cands.append((mse_e, tid))
        enh_cands.sort(key=lambda item: item[0], reverse=True)

        enh_flags_tmpl = base_flags_tmpl | _FLAG_ENH
        enh_packets: list[bytes] = []
        enh_bytes = 0
        cur_ebw = BitWriter()
        cur_ecnt = 0
        tiles_enh = 0

        def flush_enh() -> None:
            nonlocal cur_ebw, cur_ecnt, enh_bytes
            if cur_ecnt == 0:
                return
            p = _pack(enh_flags_tmpl, cur_ecnt, cur_ebw.to_bytes())
            enh_packets.append(p)
            enh_bytes += len(p)
            cur_ebw = BitWriter()
            cur_ecnt = 0

        for _, tid in enh_cands:
            if eff_enh_budget <= hdr_size:
                break
            ty, tx = divmod(tid, self.tiles_x)
            y0, x0 = ty * 16, tx * 16
            res_y = y[y0 : y0 + 16, x0 : x0 + 16] - next_base_y[y0 : y0 + 16, x0 : x0 + 16]
            snap_len, snap_cur, snap_nb = len(cur_ebw._buf), cur_ebw._cur, cur_ebw._nbits
            is_roi_tile = bool(roi_mask[ty, tx]) if roi_mask is not None else None
            ey = self._write_enh_tile(cur_ebw, tid, res_y, qp_idx, is_roi=is_roi_tile)
            pkt_len = hdr_size + cur_ebw.byte_length

            if pkt_len > max_pkt or cur_ecnt >= 255:
                del cur_ebw._buf[snap_len:]
                cur_ebw._cur, cur_ebw._nbits = snap_cur, snap_nb
                if cur_ecnt == 0:
                    continue
                if max_enh_packets is not None and len(enh_packets) + 1 >= max_enh_packets:
                    break
                flush_enh()
                ey = self._write_enh_tile(cur_ebw, tid, res_y, qp_idx, is_roi=is_roi_tile)
                pkt_len = hdr_size + cur_ebw.byte_length
                if pkt_len > max_pkt:
                    cur_ebw = BitWriter()
                    continue

            if enh_bytes + pkt_len > eff_enh_budget:
                del cur_ebw._buf[snap_len:]
                cur_ebw._cur, cur_ebw._nbits = snap_cur, snap_nb
                break

            cur_ecnt += 1
            next_enh_y[y0 : y0 + 16, x0 : x0 + 16] = ey
            tiles_enh += 1

        flush_enh()

        self.ref_base_y = next_base_y
        self.ref_base_cb = next_base_cb
        self.ref_base_cr = next_base_cr
        self.enh_y = next_enh_y

        fid = self.frame_id
        self.frame_id = (self.frame_id + 1) & 0xFF

        disp_y = np.clip(self.ref_base_y + self.enh_y, 0.0, 255.0)
        if self.cfg.enable_deblock:
            disp_y = deblock_tile_seams(disp_y, strength=8.0 + 2.0 * qp_idx)
        return ScalableEncodedFrame(
            frame_id=fid,
            base_packets=base_packets,
            enh_packets=enh_packets,
            base_bytes=base_bytes,
            enh_bytes=enh_bytes,
            tiles_intra=tiles_intra,
            tiles_inter=tiles_inter,
            tiles_mv_copy=tiles_mv_copy,
            tiles_enh=tiles_enh,
            spatial_nb_hits=0,
            qp_index=qp_idx,
            local_recon_rgb=ycbcr420_to_rgb(
                disp_y, self.ref_base_cb, self.ref_base_cr, is_gray=not self.cfg.enable_chroma
            ),
        )


class VoLoRaNeuralVQDecoder:
    """Loss-resilient 2-Stage Residual VQ Latent Decoder (CodecProfile 0x10)."""

    def __init__(
        self,
        width: int = 160,
        height: int = 112,
        enable_deblock: bool = True,
        codebook_path: str | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.tiles_x = width // 16
        self.tiles_y = height // 16
        self.num_tiles = self.tiles_x * self.tiles_y
        self.enable_deblock = enable_deblock

        if codebook_path:
            self.vq_base_cb, self.vq_enh_cb, self.vq_enh2_cb = load_vq_codebooks(codebook_path)
        else:
            self.vq_base_cb = _BASE_CODEBOOK
            self.vq_enh_cb = _ENH_CODEBOOK
            self.vq_enh2_cb = _ENH2_CODEBOOK

        self.ref_base_y = np.full((height, width), 128.0, dtype=np.float32)
        self.ref_base_cb = np.full((height // 2, width // 2), 128.0, dtype=np.float32)
        self.ref_base_cr = np.full((height // 2, width // 2), 128.0, dtype=np.float32)
        self.enh_y = np.zeros((height, width), dtype=np.float32)

    def _resize(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.tiles_x = width // 16
        self.tiles_y = height // 16
        self.num_tiles = self.tiles_x * self.tiles_y
        self.ref_base_y = np.full((height, width), 128.0, dtype=np.float32)
        self.ref_base_cb = np.full((height // 2, width // 2), 128.0, dtype=np.float32)
        self.ref_base_cr = np.full((height // 2, width // 2), 128.0, dtype=np.float32)
        self.enh_y = np.zeros((height, width), dtype=np.float32)

    def decode_frame_packets(self, base_packets: list[bytes], enh_packets: list[bytes]) -> np.ndarray:
        for pkt in (*base_packets, *enh_packets):
            if len(pkt) >= 3:
                dim_byte = pkt[2]
                pkt_tx = (dim_byte >> 4) & 0x0F
                pkt_ty = dim_byte & 0x0F
                if pkt_tx > 0 and pkt_ty > 0 and (pkt_tx != self.tiles_x or pkt_ty != self.tiles_y):
                    self._resize(pkt_tx * 16, pkt_ty * 16)
                break

        prev_base_y = self.ref_base_y.copy()
        prev_base_cb = self.ref_base_cb.copy()
        prev_base_cr = self.ref_base_cr.copy()
        prev_enh_y = self.enh_y.copy()
        last_qp_idx = 2
        last_chroma = True

        for pkt in base_packets:
            if len(pkt) < 3:
                continue
            flags_byte, tile_count, dim_byte = struct.unpack_from("<BBB", pkt, 0)
            pkt_tx = (dim_byte >> 4) & 0x0F
            pkt_ty = dim_byte & 0x0F
            if pkt_tx > 0 and pkt_ty > 0 and (pkt_tx != self.tiles_x or pkt_ty != self.tiles_y):
                continue
            qp_idx = (flags_byte >> 5) & 0x07
            enable_chroma = bool((flags_byte >> 4) & 0x01)
            is_zlib = bool(flags_byte & _FLAG_ZLIB)
            last_qp_idx = qp_idx
            last_chroma = enable_chroma

            raw = pkt[3:]
            if is_zlib:
                try:
                    raw = zlib.decompress(raw)
                except zlib.error:
                    continue

            br = BitReader(raw)
            for _ in range(tile_count):
                try:
                    self._decode_base_tile(br, prev_base_y, prev_base_cb, prev_base_cr, prev_enh_y, qp_idx, enable_chroma)
                except (EOFError, ValueError, IndexError):
                    break

        for pkt in enh_packets:
            if len(pkt) < 3:
                continue
            flags_byte, tile_count, dim_byte = struct.unpack_from("<BBB", pkt, 0)
            pkt_tx = (dim_byte >> 4) & 0x0F
            pkt_ty = dim_byte & 0x0F
            if pkt_tx > 0 and pkt_ty > 0 and (pkt_tx != self.tiles_x or pkt_ty != self.tiles_y):
                continue
            qp_idx = (flags_byte >> 5) & 0x07
            is_zlib = bool(flags_byte & _FLAG_ZLIB)
            last_qp_idx = qp_idx

            raw = pkt[3:]
            if is_zlib:
                try:
                    raw = zlib.decompress(raw)
                except zlib.error:
                    continue

            br = BitReader(raw)
            for _ in range(tile_count):
                try:
                    self._decode_enh_tile(br, qp_idx)
                except (EOFError, ValueError, IndexError):
                    break

        disp_y = np.clip(self.ref_base_y + self.enh_y, 0.0, 255.0)
        if self.enable_deblock:
            disp_y = deblock_tile_seams(disp_y, strength=8.0 + 2.0 * last_qp_idx)
        return ycbcr420_to_rgb(disp_y, self.ref_base_cb, self.ref_base_cr, is_gray=not last_chroma)

    def _decode_base_tile(
        self,
        br: BitReader,
        prev_base_y: np.ndarray,
        prev_base_cb: np.ndarray,
        prev_base_cr: np.ndarray,
        prev_enh_y: np.ndarray,
        qp_idx: int,
        enable_chroma: bool,
    ) -> None:
        tid = br.read_bits(8)
        mode = br.read_bits(2)
        if tid >= self.num_tiles:
            raise ValueError(f"Invalid tile_id {tid}")
        ty, tx = divmod(tid, self.tiles_x)
        y0, x0 = ty * 16, tx * 16
        cy0, cx0 = ty * 8, tx * 8

        if mode == MODE_MV_COPY:
            dx = br.read_bits(4) - 7
            dy = br.read_bits(4) - 7
            ry = int(np.clip(y0 + dy, 0, self.height - 16))
            rx = int(np.clip(x0 + dx, 0, self.width - 16))
            self.ref_base_y[y0 : y0 + 16, x0 : x0 + 16] = prev_base_y[ry : ry + 16, rx : rx + 16]
            self.ref_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = _extract_mv_chroma(prev_base_cb, ty, tx, dx, dy)
            self.ref_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = _extract_mv_chroma(prev_base_cr, ty, tx, dx, dy)
            self.enh_y[y0 : y0 + 16, x0 : x0 + 16] = prev_enh_y[ry : ry + 16, rx : rx + 16]
            return

        keep_enh = bool(br.read_bits(1))
        if mode == MODE_INTRA:
            pred_y = np.full((16, 16), 128.0, dtype=np.float32)
            pred_cb = np.full((8, 8), 128.0, dtype=np.float32)
            pred_cr = np.full((8, 8), 128.0, dtype=np.float32)
        elif mode == MODE_INTER_ZERO:
            pred_y = prev_base_y[y0 : y0 + 16, x0 : x0 + 16]
            pred_cb = prev_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8]
            pred_cr = prev_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8]
        else:
            dx = br.read_bits(4) - 7
            dy = br.read_bits(4) - 7
            ry = int(np.clip(y0 + dy, 0, self.height - 16))
            rx = int(np.clip(x0 + dx, 0, self.width - 16))
            pred_y = prev_base_y[ry : ry + 16, rx : rx + 16]
            pred_cb = _extract_mv_chroma(prev_base_cb, ty, tx, dx, dy)
            pred_cr = _extract_mv_chroma(prev_base_cr, ty, tx, dx, dy)

        max_gain = NEURAL_QP_GAIN_MAX[qp_idx]
        recon_y = np.empty((16, 16), dtype=np.float32)
        for by in (0, 8):
            for bx in (0, 8):
                if br.read_bits(1) == 0:
                    recon_y[by : by + 8, bx : bx + 8] = pred_y[by : by + 8, bx : bx + 8]
                else:
                    dc_rec = float((br.read_bits(6) - 31) * 4.0)
                    if br.read_bits(1) == 1:
                        gain_q = br.read_bits(4)
                        atom_idx = br.read_bits(8)
                        ac_rec = _vq_recon_8x8(self.vq_base_cb, atom_idx, gain_q, max_gain)
                        recon_y[by : by + 8, bx : bx + 8] = np.clip(pred_y[by : by + 8, bx : bx + 8] + dc_rec + ac_rec, 0.0, 255.0)
                    else:
                        recon_y[by : by + 8, bx : bx + 8] = np.clip(pred_y[by : by + 8, bx : bx + 8] + dc_rec, 0.0, 255.0)
        self.ref_base_y[y0 : y0 + 16, x0 : x0 + 16] = recon_y

        if enable_chroma:
            if br.read_bits(1) == 1:
                cb_dc = (br.read_bits(6) - 31) * 4.0
                cr_dc = (br.read_bits(6) - 31) * 4.0
                self.ref_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = np.clip(pred_cb + cb_dc, 0.0, 255.0)
                self.ref_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = np.clip(pred_cr + cr_dc, 0.0, 255.0)
            else:
                self.ref_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = pred_cb
                self.ref_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = pred_cr
        else:
            self.ref_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = 128.0
            self.ref_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = 128.0

        if not keep_enh:
            self.enh_y[y0 : y0 + 16, x0 : x0 + 16] = 0.0

    def _decode_enh_tile(self, br: BitReader, qp_idx: int) -> None:
        tid = br.read_bits(8)
        if tid >= self.num_tiles:
            raise ValueError(f"Invalid tile_id {tid}")
        ty, tx = divmod(tid, self.tiles_x)
        y0, x0 = ty * 16, tx * 16
        max_gain2 = NEURAL_QP_GAIN_MAX[qp_idx] * 0.65
        max_gain3 = NEURAL_QP_GAIN_MAX[qp_idx] * 0.42
        enh = np.zeros((16, 16), dtype=np.float32)
        for by in (0, 8):
            for bx in (0, 8):
                if br.read_bits(1) == 1:
                    g2 = br.read_bits(4)
                    idx2 = br.read_bits(8)
                    rec = _vq_recon_8x8(self.vq_enh_cb, idx2, g2, max_gain2)
                    if br.read_bits(1) == 1:
                        g3 = br.read_bits(4)
                        idx3 = br.read_bits(8)
                        rec = rec + _vq_recon_8x8(self.vq_enh2_cb, idx3, g3, max_gain3)
                    enh[by : by + 8, bx : bx + 8] = rec
        self.enh_y[y0 : y0 + 16, x0 : x0 + 16] = enh


def neural_vq_profile_id() -> int:
    return int(CodecProfile.NEURAL_LATENT_VQ)
