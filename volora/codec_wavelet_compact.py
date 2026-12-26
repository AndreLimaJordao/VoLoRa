"""VoLoRa-Wavelet-Compact, Scalable UEP CODEC for Ultra-Low-Bitrate LoRa.

Incremental mode alongside VoLoRa-DCT (0x01) and VoLoRa-Wavelet-UEP (0x03), registered as
CodecProfile.WAVELET_COMPACT_YCBCR (0x04).

1. Continuous Bit-Packed Packets + Optional zlib Packet Compression:
   - Eliminates per-tile 1-byte length prefixes and per-tile byte-alignment padding (~10-15% savings).
   - Optional lossless zlib compression on packet bitstreams (1-bit header flag; used only when smaller).
   - Preserves 100% packet independence (SX1262 hardware CRC protects each OTA packet).

2. Precomputed Matrix CDF 5/3 DWT (Exact Mallat 3-level Y / 2-level CbCr):
   - Collapses Base-layer forward/inverse DWT into single 4x16 / 16x4 matrix multiplications (~5-10x faster).

3. Global Motion Vector (GMC) + Diamond Search ME:
   - Estimates per-frame global pan (gx, gy); tiles matching global motion encode as 11-bit MV_COPY!
   - Diamond Search cuts motion estimation CPU cost by ~3x.

4. Per-Tile Adaptive Chroma Skip (`has_chroma` 1-bit flag):
   - Skips coding Cb/Cr when chroma error is negligible, redirecting bits to Luma detail.

5. Dynamic Base/Enhancement Budget Split + 16x16 Tile-Seam Deblocking:
   - Automatically shifts budget toward BASE during high motion (higher FPS) and toward ENH on
     static scenes (faster convergence to 30+ dB).
   - Gentle display-only deblocking on 16x16 tile boundaries eliminates tile seams with zero drift.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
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
from .codec_wavelet import (
    SPRED_SELF_PLANE,
    WAVELET_QP_TABLE,
    ScalableEncodedFrame,
    _Q_BASE_CHROMA,
    _Q_ENH_CHROMA,
    _Q_ENH_L1,
    _Q_ENH_L2,
    _base_qsteps_y,
    _build_neighbor_pred,
    _build_self_plane,
    _decode_flat_coeffs,
    _decode_vec_grouped,
    _encode_flat_coeffs,
    _encode_vec_grouped,
    _lowpass_4x4,
    _quant_subband,
    _select_best_spatial_pred,
)
from .media import normalize_input_frame, validate_codec_dims
from .protocol import CodecProfile
from .roi import roi_priority_weights
from .wavelet_ops import (
    deblock_tile_seams,
    dwt2_base_fwd_8x8,
    dwt2_base_inv_8x8,
    dwt2_enh_fwd_8x8,
    dwt2_enh_inv_8x8,
    dwt3_base_fwd_16x16,
    dwt3_base_inv_16x16,
    dwt3_enh_fwd_16x16,
    dwt3_enh_inv_16x16,
    estimate_global_mv,
    search_mv_diamond,
)


_FLAG_ENH = 0x08
_FLAG_ZLIB = 0x04
_FLAG_GMC = 0x02


def _finalize_packet_bytes(
    flags_byte: int,
    tile_count: int,
    dim_byte: int,
    raw_bits: bytes,
    gmc_byte: int | None = None,
    enable_zlib: bool = True,
) -> bytes:
    payload = raw_bits
    if enable_zlib and len(raw_bits) >= 28:
        comp = zlib.compress(raw_bits, level=6)
        if len(comp) < len(raw_bits):
            flags_byte |= _FLAG_ZLIB
            payload = comp
    if gmc_byte is not None:
        hdr = struct.pack("<BBBB", flags_byte, tile_count, dim_byte, gmc_byte)
    else:
        hdr = struct.pack("<BBB", flags_byte, tile_count, dim_byte)
    return hdr + payload


@dataclass
class WaveletCompactConfig:
    width: int = 160
    height: int = 112
    qp_index: int = 2
    intra_refresh_tiles: int = 6
    dirty_mse_threshold: float = 10.0
    enh_mse_threshold: float = 10.0
    chroma_skip_threshold: float = 14.0
    mv_search_range: int = 6
    enable_chroma: bool = True
    enable_zlib: bool = True
    enable_deblock: bool = True
    enable_roi: bool = False
    temporal_denoise: float = 0.10
    base_budget_share: float = 0.52   # Nominal share; adapts dynamically 0.32..0.78
    max_packet_payload: int = 244


class VoLoRaWaveletCompactEncoder:
    """High-efficiency Scalable Wavelet-Compact Encoder (CodecProfile 0x04)."""

    def __init__(self, cfg: WaveletCompactConfig) -> None:
        tiles_x, tiles_y = validate_codec_dims(cfg.width, cfg.height)
        if cfg.max_packet_payload > 246:
            raise ValueError(f"max_packet_payload={cfg.max_packet_payload} exceeds 246 B (FEC 1-byte length prefix limit)")
        self.cfg = cfg
        self.tiles_x = tiles_x
        self.tiles_y = tiles_y
        self.num_tiles = self.tiles_x * self.tiles_y
        self.frame_id = 0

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
        qp: float,
        pkt_recon_y: dict[int, np.ndarray],
        has_gmc: bool,
        gmc: tuple[int, int],
        keep_enh_hint: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        ty, tx = divmod(tid, self.tiles_x)
        y0, x0 = ty * 16, tx * 16
        cy0, cx0 = ty * 8, tx * 8

        tile_y = y_curr[y0 : y0 + 16, x0 : x0 + 16]
        tile_cb = cb_curr[cy0 : cy0 + 8, cx0 : cx0 + 8]
        tile_cr = cr_curr[cy0 : cy0 + 8, cx0 : cx0 + 8]

        bw.write_bits(tid, 8)
        bw.write_bits(mode, 2)
        used_nb_pred = False

        if mode == MODE_MV_COPY:
            if has_gmc:
                if dx == gmc[0] and dy == gmc[1]:
                    bw.write_bits(1, 1)  # 11 bits total for global-motion tile!
                else:
                    bw.write_bits(0, 1)
                    bw.write_bits((dx + 7) & 0x0F, 4)
                    bw.write_bits((dy + 7) & 0x0F, 4)
            else:
                bw.write_bits((dx + 7) & 0x0F, 4)
                bw.write_bits((dy + 7) & 0x0F, 4)
            ry = self.ref_base_y[y0 + dy : y0 + dy + 16, x0 + dx : x0 + dx + 16].copy()
            rcb = _extract_mv_chroma(self.ref_base_cb, ty, tx, dx, dy).copy()
            rcr = _extract_mv_chroma(self.ref_base_cr, ty, tx, dx, dy).copy()
            return ry, rcb, rcr, False

        bw.write_bits(1 if keep_enh_hint else 0, 1)

        if mode == MODE_INTRA:
            left_tile = pkt_recon_y.get(tid - 1) if tx > 0 else None
            top_tile = pkt_recon_y.get(tid - self.tiles_x) if ty > 0 else None
            left_edge = left_tile[:, -1] if left_tile is not None else None
            top_edge = top_tile[-1, :] if top_tile is not None else None

            sp_mode, (dc_q, gx_q, gy_q), pred_y = _select_best_spatial_pred(tile_y, left_edge, top_edge)
            bw.write_bits(sp_mode, 2)
            if sp_mode == SPRED_SELF_PLANE:
                bw.write_bits(dc_q, 7)
                bw.write_bits((gx_q + 15) & 0x1F, 5)
                bw.write_bits((gy_q + 15) & 0x1F, 5)
            else:
                used_nb_pred = True

            pred_cb = np.full((8, 8), 128.0, dtype=np.float32)
            pred_cr = np.full((8, 8), 128.0, dtype=np.float32)
        elif mode == MODE_INTER_ZERO:
            pred_y = self.ref_base_y[y0 : y0 + 16, x0 : x0 + 16]
            pred_cb = self.ref_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8]
            pred_cr = self.ref_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8]
        else:  # MODE_INTER_MV
            if has_gmc:
                if dx == gmc[0] and dy == gmc[1]:
                    bw.write_bits(1, 1)
                else:
                    bw.write_bits(0, 1)
                    bw.write_bits((dx + 7) & 0x0F, 4)
                    bw.write_bits((dy + 7) & 0x0F, 4)
            else:
                bw.write_bits((dx + 7) & 0x0F, 4)
                bw.write_bits((dy + 7) & 0x0F, 4)
            pred_y = self.ref_base_y[y0 + dy : y0 + dy + 16, x0 + dx : x0 + dx + 16]
            pred_cb = _extract_mv_chroma(self.ref_base_cb, ty, tx, dx, dy)
            pred_cr = _extract_mv_chroma(self.ref_base_cr, ty, tx, dx, dy)

        # Single-matmul 3-level Base DWT
        c3 = dwt3_base_fwd_16x16(tile_y - pred_y)
        qsteps = _base_qsteps_y(qp)
        vec_y = np.concatenate([c3[:2, :2].ravel(), c3[:2, 2:].ravel(), c3[2:, :2].ravel(), c3[2:, 2:].ravel()])
        q_vec = np.round(np.sign(vec_y) * np.maximum(0.0, np.abs(vec_y) / qsteps - 0.06)).astype(np.int32)
        r_vec = _encode_vec_grouped(bw, q_vec, qsteps)

        r_c3 = np.empty((4, 4), dtype=np.float32)
        r_c3[:2, :2] = r_vec[0:4].reshape(2, 2)
        r_c3[:2, 2:] = r_vec[4:8].reshape(2, 2)
        r_c3[2:, :2] = r_vec[8:12].reshape(2, 2)
        r_c3[2:, 2:] = r_vec[12:16].reshape(2, 2)
        recon_y = np.clip(pred_y + dwt3_base_inv_16x16(r_c3), 0.0, 255.0)

        if self.cfg.enable_chroma:
            res_cb = tile_cb - pred_cb
            res_cr = tile_cr - pred_cr
            mse_c = float(np.mean(res_cb * res_cb) + np.mean(res_cr * res_cr))
            send_c = (mode == MODE_INTRA) or (mse_c >= self.cfg.chroma_skip_threshold)
            bw.write_bits(1 if send_c else 0, 1)
            if send_c:
                q_c = _Q_BASE_CHROMA * qp
                r_cb_ll = _encode_flat_coeffs(bw, _quant_subband(dwt2_base_fwd_8x8(res_cb), q_c), q_c)
                r_cr_ll = _encode_flat_coeffs(bw, _quant_subband(dwt2_base_fwd_8x8(res_cr), q_c), q_c)
                recon_cb = np.clip(pred_cb + dwt2_base_inv_8x8(r_cb_ll), 0.0, 255.0)
                recon_cr = np.clip(pred_cr + dwt2_base_inv_8x8(r_cr_ll), 0.0, 255.0)
            else:
                recon_cb = pred_cb.copy()
                recon_cr = pred_cr.copy()
        else:
            recon_cb = np.full((8, 8), 128.0, dtype=np.float32)
            recon_cr = np.full((8, 8), 128.0, dtype=np.float32)

        return recon_y, recon_cb, recon_cr, used_nb_pred

    def _write_enh_tile(
        self,
        bw: BitWriter,
        tid: int,
        res_y: np.ndarray,
        res_cb: np.ndarray,
        res_cr: np.ndarray,
        qp: float,
        include_level1: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hl2, lh2, hh2, hl1, lh1 = dwt3_enh_fwd_16x16(res_y)
        q_l2 = _Q_ENH_L2 * qp
        q_l1 = _Q_ENH_L1 * qp

        bw.write_bits(tid, 8)
        bw.write_bits(1 if include_level1 else 0, 1)

        r_hl2 = _encode_flat_coeffs(bw, _quant_subband(hl2, q_l2), q_l2)
        r_lh2 = _encode_flat_coeffs(bw, _quant_subband(lh2, q_l2), q_l2)
        r_hh2 = _encode_flat_coeffs(bw, _quant_subband(hh2, q_l2 * 1.25), q_l2 * 1.25)

        if include_level1:
            r_hl1 = _encode_flat_coeffs(bw, _quant_subband(hl1, q_l1), q_l1)
            r_lh1 = _encode_flat_coeffs(bw, _quant_subband(lh1, q_l1), q_l1)
        else:
            r_hl1 = r_lh1 = None

        enh_y = dwt3_enh_inv_16x16(r_hl2, r_lh2, r_hh2, r_hl1, r_lh1)

        if self.cfg.enable_chroma:
            mse_c = float(np.mean(res_cb * res_cb) + np.mean(res_cr * res_cr))
            send_c = mse_c >= (self.cfg.chroma_skip_threshold * 1.4)
            bw.write_bits(1 if send_c else 0, 1)
            if send_c:
                q_ec = _Q_ENH_CHROMA * qp
                cb_hl2, cb_lh2 = dwt2_enh_fwd_8x8(res_cb)
                cr_hl2, cr_lh2 = dwt2_enh_fwd_8x8(res_cr)
                r_cb_hl2 = _encode_flat_coeffs(bw, _quant_subband(cb_hl2, q_ec), q_ec)
                r_cb_lh2 = _encode_flat_coeffs(bw, _quant_subband(cb_lh2, q_ec), q_ec)
                r_cr_hl2 = _encode_flat_coeffs(bw, _quant_subband(cr_hl2, q_ec), q_ec)
                r_cr_lh2 = _encode_flat_coeffs(bw, _quant_subband(cr_lh2, q_ec), q_ec)
                enh_cb = dwt2_enh_inv_8x8(r_cb_hl2, r_cb_lh2)
                enh_cr = dwt2_enh_inv_8x8(r_cr_hl2, r_cr_lh2)
            else:
                enh_cb = np.zeros((8, 8), dtype=np.float32)
                enh_cr = np.zeros((8, 8), dtype=np.float32)
        else:
            enh_cb = np.zeros((8, 8), dtype=np.float32)
            enh_cr = np.zeros((8, 8), dtype=np.float32)

        return enh_y, enh_cb, enh_cr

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

        roi_w = roi_priority_weights(y, prev_y_for_roi, tile_size=16)[0] if self.cfg.enable_roi else None

        qp_idx = self.cfg.qp_index if qp_override is None else int(np.clip(qp_override, 0, 7))
        qp = WAVELET_QP_TABLE[qp_idx]
        self.tile_age += 1

        disp_prev_y = np.clip(self.ref_base_y + self.enh_y, 0.0, 255.0)

        # Estimate Global Motion Vector (GMC) for camera pans / drone drift
        if self.frame_id > 0:
            gx, gy, has_gmc = estimate_global_mv(y, disp_prev_y, self.cfg.mv_search_range)
        else:
            gx, gy, has_gmc = 0, 0, False
        gmc = (gx, gy) if has_gmc else (0, 0)

        forced_intra: set[int] = set()
        for _ in range(min(self.cfg.intra_refresh_tiles, self.num_tiles)):
            forced_intra.add(self._intra_cursor)
            self._intra_cursor = (self._intra_cursor + 1) % self.num_tiles

        eff_base_thresh = max(5.0, self.cfg.dirty_mse_threshold * (0.50 + 0.35 * qp_idx))
        candidates: list[tuple[float, int, int, int, int, int]] = []
        moving_tiles = 0

        for tid in range(self.num_tiles):
            ty, tx = divmod(tid, self.tiles_x)
            y0, x0 = ty * 16, tx * 16
            cy0, cx0 = ty * 8, tx * 8

            curr_y = y[y0 : y0 + 16, x0 : x0 + 16]
            lp_curr = _lowpass_4x4(curr_y)
            lp_ref = _lowpass_4x4(self.ref_base_y[y0 : y0 + 16, x0 : x0 + 16])
            base_mse_y = float(np.mean((lp_curr - lp_ref) ** 2))
            full_mse_y = float(np.mean((curr_y - disp_prev_y[y0 : y0 + 16, x0 : x0 + 16]) ** 2))

            if self.cfg.enable_chroma:
                P = float(np.mean((cb[cy0 : cy0 + 8, cx0 : cx0 + 8] - self.ref_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8]) ** 2))
                Q = float(np.mean((cr[cy0 : cy0 + 8, cx0 : cx0 + 8] - self.ref_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8]) ** 2))
                mse_c = 0.35 * (P + Q)
            else:
                mse_c = 0.0

            base_score = base_mse_y + mse_c
            if roi_w is not None:
                base_score *= float(roi_w[ty, tx])
            is_forced = tid in forced_intra

            dx, dy, sad_mv, sad_zero = (0, 0, 999.0, 999.0)
            if self.frame_id > 0 and (full_mse_y >= eff_base_thresh or base_score >= eff_base_thresh):
                dx, dy, sad_mv, sad_zero = search_mv_diamond(
                    curr_y, disp_prev_y, ty, tx, self.cfg.mv_search_range, gmc=gmc
                )

            if not is_forced and self.frame_id > 0:
                has_good_mv = (dx != 0 or dy != 0) and (sad_mv < sad_zero * 0.78) and (full_mse_y >= eff_base_thresh)
                if base_score < eff_base_thresh and not has_good_mv:
                    continue

            if base_score >= eff_base_thresh:
                moving_tiles += 1

            if is_forced or self.frame_id == 0:
                priority = base_score + 2000.0 + float(self.tile_age[tid]) * 2.0
                candidates.append((priority, tid, MODE_INTRA, 0, 0, 11))
            else:
                if (dx != 0 or dy != 0) and sad_mv < sad_zero * 0.78:
                    if sad_mv < 6.0:
                        est_b = 2 if (has_gmc and dx == gx and dy == gy) else 3
                        priority = full_mse_y * 8.0 + 1600.0
                        candidates.append((priority, tid, MODE_MV_COPY, dx, dy, est_b))
                    else:
                        priority = full_mse_y * 1.2 + float(self.tile_age[tid]) * 0.5
                        candidates.append((priority, tid, MODE_INTER_MV, dx, dy, 10))
                else:
                    var_curr = float(np.var(curr_y))
                    mode = MODE_INTRA if base_mse_y > var_curr * 1.15 and base_mse_y > 450.0 else MODE_INTER_ZERO
                    priority = base_score + 0.35 * full_mse_y + float(self.tile_age[tid]) * 0.5
                    candidates.append((priority, tid, mode, 0, 0, 10))

        # Dynamic Base/Enh budget split based on motion energy
        total_b = base_budget_bytes + enh_budget_bytes
        if self.frame_id < 2:
            dyn_base_budget = int(total_b * 0.85)
        else:
            motion_frac = moving_tiles / max(1.0, float(self.num_tiles))
            dyn_share = float(np.clip(0.32 + 0.65 * motion_frac, 0.32, 0.78))
            # Respect caller's base_budget_bytes==0 or enh_budget_bytes==0 overrides
            if enh_budget_bytes <= 0:
                dyn_base_budget = total_b
            else:
                dyn_base_budget = int(total_b * dyn_share)
        dyn_enh_budget = max(0, total_b - dyn_base_budget)

        # Admit tiles by R-D priority, then sort admitted tiles in raster order for intra neighbor hits
        candidates.sort(key=lambda item: item[0], reverse=True)
        admitted: list[tuple[float, int, int, int, int, int]] = []
        est_acc = 0
        for item in candidates:
            est_cost = item[5]
            if est_acc + est_cost > dyn_base_budget + 32 and len(admitted) > 0:
                continue
            admitted.append(item)
            est_acc += est_cost
        admitted.sort(key=lambda item: item[1])

        base_hdr_size = 4  # flags, tile_count, dim, gmc
        max_pkt = self.cfg.max_packet_payload
        dim_byte = ((self.tiles_x & 0x0F) << 4) | (self.tiles_y & 0x0F)
        gmc_byte = (((gx + 7) & 0x0F) << 4) | ((gy + 7) & 0x0F)
        base_flags_tmpl = (((qp_idx & 0x07) << 5) | ((1 if self.cfg.enable_chroma else 0) << 4) | (_FLAG_GMC if has_gmc else 0))

        base_packets: list[bytes] = []
        base_bytes = 0
        cur_bw = BitWriter()
        cur_tile_cnt = 0
        pkt_recon_y: dict[int, np.ndarray] = {}

        next_base_y = self.ref_base_y.copy()
        next_base_cb = self.ref_base_cb.copy()
        next_base_cr = self.ref_base_cr.copy()
        next_enh_y = self.enh_y.copy()
        next_enh_cb = self.enh_cb.copy()
        next_enh_cr = self.enh_cr.copy()

        tiles_intra = 0
        tiles_inter = 0
        tiles_mv_copy = 0
        spatial_nb_hits = 0

        def flush_base_pkt() -> None:
            nonlocal cur_bw, cur_tile_cnt, base_bytes, pkt_recon_y
            if cur_tile_cnt == 0:
                return
            pkt_bytes = _finalize_packet_bytes(base_flags_tmpl, cur_tile_cnt, dim_byte, cur_bw.to_bytes(), gmc_byte=gmc_byte, enable_zlib=self.cfg.enable_zlib)
            base_packets.append(pkt_bytes)
            base_bytes += len(pkt_bytes)
            cur_bw = BitWriter()
            cur_tile_cnt = 0
            pkt_recon_y = {}

        for _, tid, mode, dx, dy, _ in admitted:
            ty, tx = divmod(tid, self.tiles_x)
            y0, x0 = ty * 16, tx * 16
            cy0, cx0 = ty * 8, tx * 8

            old_enh_t = self.enh_y[y0 : y0 + 16, x0 : x0 + 16]
            has_enh = float(np.max(np.abs(old_enh_t))) > 1.0
            keep_enh = False
            if has_enh and mode != MODE_MV_COPY:
                curr_t = y[y0 : y0 + 16, x0 : x0 + 16]
                ref_b = self.ref_base_y[y0 : y0 + 16, x0 : x0 + 16]
                err_keep = float(np.mean((curr_t - np.clip(ref_b + old_enh_t, 0.0, 255.0)) ** 2))
                err_wipe = float(np.mean((curr_t - ref_b) ** 2))
                keep_enh = err_keep < err_wipe * 0.90

            # Snapshot BitWriter so we can roll back in O(1) if packet overflows
            snap_len = len(cur_bw._buf)
            snap_cur = cur_bw._cur
            snap_nbits = cur_bw._nbits

            ry, rcb, rcr, used_nb = self._write_base_tile(cur_bw, tid, mode, dx, dy, y, cb, cr, qp, pkt_recon_y, has_gmc, gmc, keep_enh_hint=keep_enh)
            pkt_raw_len = base_hdr_size + cur_bw.byte_length

            if pkt_raw_len > max_pkt or cur_tile_cnt >= 255:
                # Roll back tile from current packet
                del cur_bw._buf[snap_len:]
                cur_bw._cur = snap_cur
                cur_bw._nbits = snap_nbits

                if cur_tile_cnt == 0:
                    continue  # Single pathological tile > MTU
                if max_base_packets is not None and len(base_packets) + 1 >= max_base_packets:
                    break
                flush_base_pkt()

                # Re-encode into fresh packet (with empty pkt_recon_y)
                ry, rcb, rcr, used_nb = self._write_base_tile(cur_bw, tid, mode, dx, dy, y, cb, cr, qp, pkt_recon_y, has_gmc, gmc, keep_enh_hint=keep_enh)
                pkt_raw_len = base_hdr_size + cur_bw.byte_length
                if pkt_raw_len > max_pkt:
                    cur_bw = BitWriter()
                    continue

            if base_bytes + pkt_raw_len > dyn_base_budget and (base_bytes > 0 or cur_tile_cnt > 0):
                del cur_bw._buf[snap_len:]
                cur_bw._cur = snap_cur
                cur_bw._nbits = snap_nbits
                break

            cur_tile_cnt += 1
            pkt_recon_y[tid] = ry

            next_base_y[y0 : y0 + 16, x0 : x0 + 16] = ry
            next_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = rcb
            next_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = rcr

            if mode == MODE_MV_COPY:
                next_enh_y[y0 : y0 + 16, x0 : x0 + 16] = self.enh_y[y0 + dy : y0 + dy + 16, x0 + dx : x0 + dx + 16]
                next_enh_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = _extract_mv_chroma(self.enh_cb, ty, tx, dx, dy)
                next_enh_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = _extract_mv_chroma(self.enh_cr, ty, tx, dx, dy)
                tiles_mv_copy += 1
            else:
                if not keep_enh:
                    next_enh_y[y0 : y0 + 16, x0 : x0 + 16] = 0.0
                    next_enh_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = 0.0
                    next_enh_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = 0.0
                if mode == MODE_INTRA:
                    tiles_intra += 1
                    self.tile_age[tid] = 0
                    if used_nb:
                        spatial_nb_hits += 1
                else:
                    tiles_inter += 1

        flush_base_pkt()

        unused_base = max(0, dyn_base_budget - base_bytes)
        eff_enh_budget = dyn_enh_budget + unused_base

        enh_candidates: list[tuple[float, int]] = []
        eff_enh_thresh = max(5.0, self.cfg.enh_mse_threshold * (0.40 + 0.30 * qp_idx))
        for tid in range(self.num_tiles):
            ty, tx = divmod(tid, self.tiles_x)
            y0, x0 = ty * 16, tx * 16
            disp_y = np.clip(next_base_y[y0 : y0 + 16, x0 : x0 + 16] + next_enh_y[y0 : y0 + 16, x0 : x0 + 16], 0.0, 255.0)
            mse_err = float(np.mean((y[y0 : y0 + 16, x0 : x0 + 16] - disp_y) ** 2))
            if roi_w is not None:
                mse_err *= float(roi_w[ty, tx])
            if mse_err >= eff_enh_thresh:
                enh_candidates.append((mse_err, tid))

        enh_candidates.sort(key=lambda item: item[0], reverse=True)

        enh_hdr_size = 3
        enh_flags_tmpl = ((qp_idx & 0x07) << 5) | ((1 if self.cfg.enable_chroma else 0) << 4) | _FLAG_ENH
        enh_packets: list[bytes] = []
        enh_bytes = 0
        cur_ebw = BitWriter()
        cur_enh_cnt = 0
        tiles_enh = 0
        include_l1 = qp_idx <= 4

        def flush_enh_pkt() -> None:
            nonlocal cur_ebw, cur_enh_cnt, enh_bytes
            if cur_enh_cnt == 0:
                return
            pkt_bytes = _finalize_packet_bytes(
                enh_flags_tmpl,
                cur_enh_cnt,
                dim_byte,
                cur_ebw.to_bytes(),
                gmc_byte=None,
                enable_zlib=self.cfg.enable_zlib,
            )
            enh_packets.append(pkt_bytes)
            enh_bytes += len(pkt_bytes)
            cur_ebw = BitWriter()
            cur_enh_cnt = 0

        for _, tid in enh_candidates:
            if eff_enh_budget <= enh_hdr_size:
                break
            ty, tx = divmod(tid, self.tiles_x)
            y0, x0 = ty * 16, tx * 16
            cy0, cx0 = ty * 8, tx * 8
            res_y = y[y0 : y0 + 16, x0 : x0 + 16] - next_base_y[y0 : y0 + 16, x0 : x0 + 16]
            res_cb = cb[cy0 : cy0 + 8, cx0 : cx0 + 8] - next_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8]
            res_cr = cr[cy0 : cy0 + 8, cx0 : cx0 + 8] - next_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8]

            snap_len = len(cur_ebw._buf)
            snap_cur = cur_ebw._cur
            snap_nbits = cur_ebw._nbits

            ey, ecb, ecr = self._write_enh_tile(cur_ebw, tid, res_y, res_cb, res_cr, qp, include_l1)
            pkt_raw_len = enh_hdr_size + cur_ebw.byte_length

            if pkt_raw_len > max_pkt or cur_enh_cnt >= 255:
                del cur_ebw._buf[snap_len:]
                cur_ebw._cur = snap_cur
                cur_ebw._nbits = snap_nbits

                if cur_enh_cnt == 0:
                    continue
                if max_enh_packets is not None and len(enh_packets) + 1 >= max_enh_packets:
                    break
                flush_enh_pkt()

                ey, ecb, ecr = self._write_enh_tile(cur_ebw, tid, res_y, res_cb, res_cr, qp, include_l1)
                pkt_raw_len = enh_hdr_size + cur_ebw.byte_length
                if pkt_raw_len > max_pkt:
                    cur_ebw = BitWriter()
                    continue

            if enh_bytes + pkt_raw_len > eff_enh_budget:
                del cur_ebw._buf[snap_len:]
                cur_ebw._cur = snap_cur
                cur_ebw._nbits = snap_nbits
                break

            cur_enh_cnt += 1
            next_enh_y[y0 : y0 + 16, x0 : x0 + 16] = ey
            next_enh_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = ecb
            next_enh_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = ecr
            tiles_enh += 1

        flush_enh_pkt()

        self.ref_base_y = next_base_y
        self.ref_base_cb = next_base_cb
        self.ref_base_cr = next_base_cr
        self.enh_y = next_enh_y
        self.enh_cb = next_enh_cb
        self.enh_cr = next_enh_cr

        fid = self.frame_id
        self.frame_id = (self.frame_id + 1) & 0xFF

        disp_y = np.clip(self.ref_base_y + self.enh_y, 0.0, 255.0)
        if self.cfg.enable_deblock:
            disp_y = deblock_tile_seams(disp_y, strength=6.0 + 2.5 * qp)
        disp_cb = np.clip(self.ref_base_cb + self.enh_cb, 0.0, 255.0)
        disp_cr = np.clip(self.ref_base_cr + self.enh_cr, 0.0, 255.0)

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
            spatial_nb_hits=spatial_nb_hits,
            qp_index=qp_idx,
            local_recon_rgb=ycbcr420_to_rgb(disp_y, disp_cb, disp_cr, is_gray=not self.cfg.enable_chroma),
        )


class VoLoRaWaveletCompactDecoder:
    """Loss-resilient VoLoRa-Wavelet-Compact Decoder (zero drift under ENH loss)."""

    def __init__(self, width: int = 160, height: int = 112, enable_deblock: bool = True) -> None:
        self.width = width
        self.height = height
        self.tiles_x = width // 16
        self.tiles_y = height // 16
        self.num_tiles = self.tiles_x * self.tiles_y
        self.enable_deblock = enable_deblock

        self.ref_base_y = np.full((height, width), 128.0, dtype=np.float32)
        self.ref_base_cb = np.full((height // 2, width // 2), 128.0, dtype=np.float32)
        self.ref_base_cr = np.full((height // 2, width // 2), 128.0, dtype=np.float32)

        self.enh_y = np.zeros((height, width), dtype=np.float32)
        self.enh_cb = np.zeros((height // 2, width // 2), dtype=np.float32)
        self.enh_cr = np.zeros((height // 2, width // 2), dtype=np.float32)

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
        self.enh_cb = np.zeros((height // 2, width // 2), dtype=np.float32)
        self.enh_cr = np.zeros((height // 2, width // 2), dtype=np.float32)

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
        prev_enh_cb = self.enh_cb.copy()
        prev_enh_cr = self.enh_cr.copy()
        last_qp = 1.0

        for pkt in base_packets:
            if len(pkt) < 4:
                continue
            flags_byte, tile_count, dim_byte, gmc_byte = struct.unpack_from("<BBBB", pkt, 0)
            pkt_tx = (dim_byte >> 4) & 0x0F
            pkt_ty = dim_byte & 0x0F
            if pkt_tx > 0 and pkt_ty > 0 and (pkt_tx != self.tiles_x or pkt_ty != self.tiles_y):
                continue

            qp_idx = (flags_byte >> 5) & 0x07
            enable_chroma = bool((flags_byte >> 4) & 0x01)
            is_zlib = bool(flags_byte & _FLAG_ZLIB)
            has_gmc = bool(flags_byte & _FLAG_GMC)
            gx = ((gmc_byte >> 4) & 0x0F) - 7
            gy = (gmc_byte & 0x0F) - 7
            qp = WAVELET_QP_TABLE[qp_idx]
            last_qp = qp

            raw_stream = pkt[4:]
            if is_zlib:
                try:
                    raw_stream = zlib.decompress(raw_stream)
                except zlib.error:
                    continue

            br = BitReader(raw_stream)
            pkt_recon_y: dict[int, np.ndarray] = {}
            for _ in range(tile_count):
                try:
                    self._decode_base_tile(
                        br,
                        prev_base_y,
                        prev_base_cb,
                        prev_base_cr,
                        prev_enh_y,
                        prev_enh_cb,
                        prev_enh_cr,
                        qp,
                        enable_chroma,
                        has_gmc,
                        (gx, gy),
                        pkt_recon_y,
                    )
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
            enable_chroma = bool((flags_byte >> 4) & 0x01)
            is_zlib = bool(flags_byte & _FLAG_ZLIB)
            qp = WAVELET_QP_TABLE[qp_idx]
            last_qp = qp

            raw_stream = pkt[3:]
            if is_zlib:
                try:
                    raw_stream = zlib.decompress(raw_stream)
                except zlib.error:
                    continue

            br = BitReader(raw_stream)
            for _ in range(tile_count):
                try:
                    self._decode_enh_tile(br, qp, enable_chroma)
                except (EOFError, ValueError, IndexError):
                    break

        disp_y = np.clip(self.ref_base_y + self.enh_y, 0.0, 255.0)
        if self.enable_deblock:
            disp_y = deblock_tile_seams(disp_y, strength=6.0 + 2.5 * last_qp)
        disp_cb = np.clip(self.ref_base_cb + self.enh_cb, 0.0, 255.0)
        disp_cr = np.clip(self.ref_base_cr + self.enh_cr, 0.0, 255.0)
        return ycbcr420_to_rgb(disp_y, disp_cb, disp_cr)

    def _decode_base_tile(
        self,
        br: BitReader,
        prev_base_y: np.ndarray,
        prev_base_cb: np.ndarray,
        prev_base_cr: np.ndarray,
        prev_enh_y: np.ndarray,
        prev_enh_cb: np.ndarray,
        prev_enh_cr: np.ndarray,
        qp: float,
        enable_chroma: bool,
        has_gmc: bool,
        gmc: tuple[int, int],
        pkt_recon_y: dict[int, np.ndarray],
    ) -> None:
        tid = br.read_bits(8)
        mode = br.read_bits(2)
        if tid >= self.num_tiles:
            raise ValueError(f"Invalid tile_id {tid}")
        ty, tx = divmod(tid, self.tiles_x)
        y0, x0 = ty * 16, tx * 16
        cy0, cx0 = ty * 8, tx * 8

        if mode == MODE_MV_COPY:
            if has_gmc and br.read_bits(1) == 1:
                dx, dy = gmc
            else:
                dx = br.read_bits(4) - 7
                dy = br.read_bits(4) - 7
            ry = int(np.clip(y0 + dy, 0, self.height - 16))
            rx = int(np.clip(x0 + dx, 0, self.width - 16))
            patch_y = prev_base_y[ry : ry + 16, rx : rx + 16]
            self.ref_base_y[y0 : y0 + 16, x0 : x0 + 16] = patch_y
            self.ref_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = _extract_mv_chroma(prev_base_cb, ty, tx, dx, dy)
            self.ref_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = _extract_mv_chroma(prev_base_cr, ty, tx, dx, dy)
            self.enh_y[y0 : y0 + 16, x0 : x0 + 16] = prev_enh_y[ry : ry + 16, rx : rx + 16]
            self.enh_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = _extract_mv_chroma(prev_enh_cb, ty, tx, dx, dy)
            self.enh_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = _extract_mv_chroma(prev_enh_cr, ty, tx, dx, dy)
            pkt_recon_y[tid] = patch_y.copy()
            return

        keep_enh = bool(br.read_bits(1))

        if mode == MODE_INTRA:
            sp_mode = br.read_bits(2)
            if sp_mode == SPRED_SELF_PLANE:
                dc_q = br.read_bits(7)
                gx_q = br.read_bits(5) - 15
                gy_q = br.read_bits(5) - 15
                pred_y = _build_self_plane(dc_q, gx_q, gy_q)
            else:
                left_tile = pkt_recon_y.get(tid - 1) if tx > 0 else None
                top_tile = pkt_recon_y.get(tid - self.tiles_x) if ty > 0 else None
                left_edge = left_tile[:, -1] if left_tile is not None else None
                top_edge = top_tile[-1, :] if top_tile is not None else None
                pred_y = _build_neighbor_pred(sp_mode, left_edge, top_edge)
            pred_cb = np.full((8, 8), 128.0, dtype=np.float32)
            pred_cr = np.full((8, 8), 128.0, dtype=np.float32)
        elif mode == MODE_INTER_ZERO:
            pred_y = prev_base_y[y0 : y0 + 16, x0 : x0 + 16]
            pred_cb = prev_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8]
            pred_cr = prev_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8]
        else:  # MODE_INTER_MV
            if has_gmc and br.read_bits(1) == 1:
                dx, dy = gmc
            else:
                dx = br.read_bits(4) - 7
                dy = br.read_bits(4) - 7
            ry = int(np.clip(y0 + dy, 0, self.height - 16))
            rx = int(np.clip(x0 + dx, 0, self.width - 16))
            pred_y = prev_base_y[ry : ry + 16, rx : rx + 16]
            pred_cb = _extract_mv_chroma(prev_base_cb, ty, tx, dx, dy)
            pred_cr = _extract_mv_chroma(prev_base_cr, ty, tx, dx, dy)

        qsteps = _base_qsteps_y(qp)
        r_vec = _decode_vec_grouped(br, qsteps)
        r_c3 = np.empty((4, 4), dtype=np.float32)
        r_c3[:2, :2] = r_vec[0:4].reshape(2, 2)
        r_c3[:2, 2:] = r_vec[4:8].reshape(2, 2)
        r_c3[2:, :2] = r_vec[8:12].reshape(2, 2)
        r_c3[2:, 2:] = r_vec[12:16].reshape(2, 2)
        recon_y = np.clip(pred_y + dwt3_base_inv_16x16(r_c3), 0.0, 255.0)
        self.ref_base_y[y0 : y0 + 16, x0 : x0 + 16] = recon_y
        pkt_recon_y[tid] = recon_y

        if enable_chroma:
            has_chroma = bool(br.read_bits(1))
            if has_chroma:
                q_c = _Q_BASE_CHROMA * qp
                r_cb_ll = _decode_flat_coeffs(br, (2, 2), q_c)
                r_cr_ll = _decode_flat_coeffs(br, (2, 2), q_c)
                self.ref_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = np.clip(pred_cb + dwt2_base_inv_8x8(r_cb_ll), 0.0, 255.0)
                self.ref_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = np.clip(pred_cr + dwt2_base_inv_8x8(r_cr_ll), 0.0, 255.0)
            else:
                self.ref_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = pred_cb
                self.ref_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = pred_cr
        else:
            self.ref_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = 128.0
            self.ref_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = 128.0

        if not keep_enh:
            self.enh_y[y0 : y0 + 16, x0 : x0 + 16] = 0.0
            self.enh_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = 0.0
            self.enh_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = 0.0

    def _decode_enh_tile(self, br: BitReader, qp: float, enable_chroma: bool) -> None:
        tid = br.read_bits(8)
        if tid >= self.num_tiles:
            raise ValueError(f"Invalid tile_id {tid}")
        has_l1 = bool(br.read_bits(1))
        ty, tx = divmod(tid, self.tiles_x)
        y0, x0 = ty * 16, tx * 16
        cy0, cx0 = ty * 8, tx * 8

        q_l2 = _Q_ENH_L2 * qp
        q_l1 = _Q_ENH_L1 * qp
        r_hl2 = _decode_flat_coeffs(br, (4, 4), q_l2)
        r_lh2 = _decode_flat_coeffs(br, (4, 4), q_l2)
        r_hh2 = _decode_flat_coeffs(br, (4, 4), q_l2 * 1.25)

        if has_l1:
            r_hl1 = _decode_flat_coeffs(br, (8, 8), q_l1)
            r_lh1 = _decode_flat_coeffs(br, (8, 8), q_l1)
        else:
            r_hl1 = r_lh1 = None

        self.enh_y[y0 : y0 + 16, x0 : x0 + 16] = dwt3_enh_inv_16x16(r_hl2, r_lh2, r_hh2, r_hl1, r_lh1)
        if enable_chroma:
            if br.read_bits(1) == 1:
                q_ec = _Q_ENH_CHROMA * qp
                r_cb_hl2 = _decode_flat_coeffs(br, (2, 2), q_ec)
                r_cb_lh2 = _decode_flat_coeffs(br, (2, 2), q_ec)
                r_cr_hl2 = _decode_flat_coeffs(br, (2, 2), q_ec)
                r_cr_lh2 = _decode_flat_coeffs(br, (2, 2), q_ec)
                self.enh_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = dwt2_enh_inv_8x8(r_cb_hl2, r_cb_lh2)
                self.enh_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = dwt2_enh_inv_8x8(r_cr_hl2, r_cr_lh2)
            else:
                self.enh_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = 0.0
                self.enh_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = 0.0


def wavelet_compact_profile_id() -> int:
    return int(CodecProfile.WAVELET_COMPACT_YCBCR)
