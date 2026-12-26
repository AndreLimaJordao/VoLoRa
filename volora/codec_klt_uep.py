"""VoLoRa-KLT-UEP, Switched 8-Class Karhunen-Loève Transform CODEC with UEP (CodecProfile 0x07).

Uses 8 orthonormal 64x64 KLT (PCA) bases trained on the 24 real Kodak photographs
covering smooth regions, horizontal/vertical/±45° edges, fine textures, and corners, 
signaling only 3 bits per 16x16 tile (`klt_id`):

- BASE layer (`DATA_BASE`, strong RS-FEC):
    * 3-bit `klt_id` (0..7) selecting the optimal KLT basis for the tile's 4x 8x8 blocks
    * Top 6 KLT principal components per 8x8 Y block + low-freq Cb/Cr
    * `MV_COPY`, `INTRA`, `INTER_ZERO`, `INTER_MV` + `keep_enh` flag
- ENHANCEMENT layer (`DATA_ENH`, best-effort / zero temporal drift):
    * Next 18 KLT principal components (indices 6..24) using the optimal KLT basis
    * Zero temporal drift on Base reference when ENH packets drop!
- Continuous bit-packing + optional zlib + Diamond Search ME + deblocking + P&B support.
"""

from __future__ import annotations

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
    QP_TABLE,
    _DCT8,
    _QMAT_C_BASE,
    _ZIGZAG_ORDER,
    _deblock_luma,
    _extract_mv_chroma,
    rgb_to_ycbcr420,
    ycbcr420_to_rgb,
)
from .codec_dct_uep import _BASE_C_COEFFS, _decode_dct_band, _encode_dct_band
from .codec_wavelet import ScalableEncodedFrame
from .media import normalize_input_frame, validate_codec_dims
from .protocol import CodecProfile
from .roi import roi_priority_weights
from .wavelet_ops import search_mv_diamond

_FLAG_ENH = 0x08
_FLAG_ZLIB = 0x04

_KLT_BASE_K = 6     # Top 6 KLT components in Base (DC + 5 principal AC modes)
_KLT_ENH_END = 24   # Components 6..24 in Enhancement

# Perceptual quantization ramp for 64 ordered KLT principal components
_KLT_Q_RAMP = np.linspace(11.0, 56.0, 64, dtype=np.float32)
_KLT_Q_RAMP[0] = 10.0

DEFAULT_KLT_BASES_PATH = Path(__file__).resolve().parent / "models" / "volora_klt_bases.npz"


def _fallback_dct_klt_bases() -> np.ndarray:
    """Fallback 2D DCT basis replicated 8x if .npz file is absent."""

    dct_2d = np.kron(_DCT8, _DCT8)[_ZIGZAG_ORDER].astype(np.float32)
    return np.repeat(dct_2d[None, :, :], 8, axis=0)


def _load_default_klt_bases() -> np.ndarray:
    if DEFAULT_KLT_BASES_PATH.exists():
        try:
            data = np.load(DEFAULT_KLT_BASES_PATH)
            bases = data["bases"].astype(np.float32)
            if bases.shape == (8, 64, 64):
                return bases
        except Exception:
            pass
    return _fallback_dct_klt_bases()


_KLT_BASES = _load_default_klt_bases()              # (8, 64, 64)
_KLT_BASES_TOP6 = _KLT_BASES[:, :_KLT_BASE_K, :]    # (8, 6, 64) for ultra-fast basis selection


def _select_best_klt_id(blocks_4x64: np.ndarray, bases_top6: np.ndarray) -> int:
    """Choose the KLT basis (0..7) that captures maximum energy in the top 6 components."""

    proj = np.einsum("bkc,nc->bkn", bases_top6, blocks_4x64)
    energy = np.sum(proj * proj, axis=(1, 2))
    return int(np.argmax(energy))


def _encode_klt_band(
    bw: BitWriter,
    block_8x8: np.ndarray,
    basis_64x64: np.ndarray,
    qvec: np.ndarray,
    start_idx: int,
    end_idx: int,
    deadzone: float = 0.56,
) -> np.ndarray:
    """Project 8x8 block onto KLT basis slice [start_idx..end_idx), quantize at encode."""

    flat = block_8x8.ravel()
    sub_b = basis_64x64[start_idx:end_idx]  # (L, 64)
    coeffs = sub_b @ flat
    qv = qvec[start_idx:end_idx]
    scaled = coeffs / qv
    mag = np.floor(np.maximum(0.0, np.abs(scaled) - (deadzone - 0.5)) + 0.5)
    q = (np.sign(scaled) * mag).astype(np.int32)

    nz = np.flatnonzero(q)
    if len(nz) == 0:
        bw.write_bits(0, 1)
        return np.zeros((8, 8), dtype=np.float32)

    bw.write_bits(1, 1)
    last_i = int(nz[-1])
    i = 0
    if start_idx == 0:
        bw.write_se(int(q[0]))
        i = 1
    while i <= last_i:
        run = 0
        while i <= last_i and q[i] == 0:
            run += 1
            i += 1
        lvl = int(q[i])
        bw.write_bits(1, 1)
        bw.write_ue(run)
        bw.write_bits(1 if lvl < 0 else 0, 1)
        bw.write_ue(abs(lvl) - 1)
        i += 1
    bw.write_bits(0, 1)

    recon_flat = (q.astype(np.float32) * qv) @ sub_b
    return recon_flat.reshape(8, 8)


def _decode_klt_band(
    br: BitReader,
    basis_64x64: np.ndarray,
    qvec: np.ndarray,
    start_idx: int,
    end_idx: int,
) -> np.ndarray:
    if br.read_bits(1) == 0:
        return np.zeros((8, 8), dtype=np.float32)
    band_len = end_idx - start_idx
    band = np.zeros(band_len, dtype=np.float32)
    i = 0
    if start_idx == 0:
        band[0] = float(br.read_se())
        i = 1
    while br.read_bits(1) == 1:
        run = br.read_ue()
        sign = br.read_bits(1)
        mag = br.read_ue() + 1
        i += run
        if i >= band_len:
            break
        band[i] = -float(mag) if sign else float(mag)
        i += 1
    sub_b = basis_64x64[start_idx:end_idx]
    qv = qvec[start_idx:end_idx]
    return ((band * qv) @ sub_b).reshape(8, 8)


@dataclass
class KLTUEPConfig:
    width: int = 160
    height: int = 112
    qp_index: int = 2
    enh_end_idx: int = _KLT_ENH_END
    intra_refresh_tiles: int = 6
    dirty_mse_threshold: float = 12.0
    enh_mse_threshold: float = 10.0
    mv_search_range: int = 6
    enable_chroma: bool = True
    enable_zlib: bool = True
    enable_deblock: bool = True
    enable_roi: bool = False
    temporal_denoise: float = 0.10
    base_budget_share: float = 0.56
    max_packet_payload: int = 244


class VoLoRaKLTUEPEncoder:
    """Switched 8-Class KLT-UEP Encoder (CodecProfile 0x07)."""

    def __init__(self, cfg: KLTUEPConfig) -> None:
        tiles_x, tiles_y = validate_codec_dims(cfg.width, cfg.height)
        if cfg.max_packet_payload > 246:
            raise ValueError(f"max_packet_payload={cfg.max_packet_payload} exceeds 246 B")
        self.cfg = cfg
        self.tiles_x = tiles_x
        self.tiles_y = tiles_y
        self.num_tiles = tiles_x * tiles_y
        self.frame_id = 0
        self.bases = _KLT_BASES
        self.bases_top6 = _KLT_BASES_TOP6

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
        qvec: np.ndarray,
        qmat_c: np.ndarray,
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
        else:
            bw.write_bits((dx + 7) & 0x0F, 4)
            bw.write_bits((dy + 7) & 0x0F, 4)
            pred_y = self.ref_base_y[y0 + dy : y0 + dy + 16, x0 + dx : x0 + dx + 16]
            pred_cb = _extract_mv_chroma(self.ref_base_cb, ty, tx, dx, dy)
            pred_cr = _extract_mv_chroma(self.ref_base_cr, ty, tx, dx, dy)

        res_y = tile_y - pred_y
        blocks_4x64 = np.stack([res_y[0:8, 0:8].ravel(), res_y[0:8, 8:16].ravel(), res_y[8:16, 0:8].ravel(), res_y[8:16, 8:16].ravel()], axis=0)
        klt_id = _select_best_klt_id(blocks_4x64, self.bases_top6)
        bw.write_bits(klt_id, 3)
        basis = self.bases[klt_id]

        recon_y = np.empty((16, 16), dtype=np.float32)
        for by in (0, 8):
            for bx in (0, 8):
                r_blk = _encode_klt_band(bw, res_y[by : by + 8, bx : bx + 8], basis, qvec, 0, _KLT_BASE_K)
                recon_y[by : by + 8, bx : bx + 8] = np.clip(pred_y[by : by + 8, bx : bx + 8] + r_blk, 0.0, 255.0)

        if self.cfg.enable_chroma:
            r_cb = _encode_dct_band(bw, tile_cb - pred_cb, qmat_c, 0, _BASE_C_COEFFS)
            r_cr = _encode_dct_band(bw, tile_cr - pred_cr, qmat_c, 0, _BASE_C_COEFFS)
            recon_cb = np.clip(pred_cb + r_cb, 0.0, 255.0)
            recon_cr = np.clip(pred_cr + r_cr, 0.0, 255.0)
        else:
            recon_cb = np.full((8, 8), 128.0, dtype=np.float32)
            recon_cr = np.full((8, 8), 128.0, dtype=np.float32)

        return recon_y, recon_cb, recon_cr

    def _write_enh_tile(
        self,
        bw: BitWriter,
        tid: int,
        res_y: np.ndarray,
        res_cb: np.ndarray,
        res_cr: np.ndarray,
        qvec: np.ndarray,
        qmat_c: np.ndarray,
        enh_end: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bw.write_bits(tid, 8)
        blocks_4x64 = np.stack([res_y[0:8, 0:8].ravel(), res_y[0:8, 8:16].ravel(), res_y[8:16, 0:8].ravel(), res_y[8:16, 8:16].ravel()], axis=0)
        klt_id = _select_best_klt_id(blocks_4x64, self.bases[:, _KLT_BASE_K : _KLT_BASE_K + 8, :])
        bw.write_bits(klt_id, 3)
        basis = self.bases[klt_id]

        enh_y = np.empty((16, 16), dtype=np.float32)
        for by in (0, 8):
            for bx in (0, 8):
                enh_y[by : by + 8, bx : bx + 8] = _encode_klt_band(bw, res_y[by : by + 8, bx : bx + 8], basis, qvec, _KLT_BASE_K, enh_end)
        if self.cfg.enable_chroma:
            enh_cb = _encode_dct_band(bw, res_cb, qmat_c, _BASE_C_COEFFS, 8)
            enh_cr = _encode_dct_band(bw, res_cr, qmat_c, _BASE_C_COEFFS, 8)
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
        qp = QP_TABLE[qp_idx]
        qvec = _KLT_Q_RAMP * qp
        qmat_c = _QMAT_C_BASE * qp
        enh_end = min(64, max(_KLT_BASE_K + 4, self.cfg.enh_end_idx))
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

        eff_thresh = max(5.0, self.cfg.dirty_mse_threshold * (0.45 + 0.35 * qp_idx))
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
                    if sad_mv < 5.5:
                        candidates.append((mse_y * 8.0 + 1600.0, tid, MODE_MV_COPY, dx, dy))
                    else:
                        candidates.append((mse_y * 1.2 + float(self.tile_age[tid]) * 0.5, tid, MODE_INTER_MV, dx, dy))
                else:
                    var_c = float(np.var(curr_y))
                    mode = MODE_INTRA if mse_y > var_c * 1.15 and mse_y > 500.0 else MODE_INTER_ZERO
                    candidates.append((mse_y + float(self.tile_age[tid]) * 0.5, tid, mode, 0, 0))

        candidates.sort(key=lambda item: item[0], reverse=True)

        hdr_size = 3
        max_pkt = self.cfg.max_packet_payload
        dim_byte = ((self.tiles_x & 0x0F) << 4) | (self.tiles_y & 0x0F)
        base_flags = ((qp_idx & 0x07) << 5) | ((1 if self.cfg.enable_chroma else 0) << 4)

        def _pack(flags_b: int, cnt: int, raw: bytes) -> bytes:
            pl = raw
            if self.cfg.enable_zlib and len(raw) >= 28:
                comp = zlib.compress(raw, level=6)
                if len(comp) < len(raw):
                    flags_b |= _FLAG_ZLIB
                    pl = comp
            return struct.pack("<BBB", flags_b, cnt, dim_byte) + pl

        base_packets: list[bytes] = []
        base_bytes = 0
        cur_bw = BitWriter()
        cur_cnt = 0

        next_base_y = self.ref_base_y.copy()
        next_base_cb = self.ref_base_cb.copy()
        next_base_cr = self.ref_base_cr.copy()
        next_enh_y = self.enh_y.copy()
        next_enh_cb = self.enh_cb.copy()
        next_enh_cr = self.enh_cr.copy()
        tiles_intra = tiles_inter = tiles_mv_copy = 0

        def flush_base() -> None:
            nonlocal cur_bw, cur_cnt, base_bytes
            if cur_cnt == 0:
                return
            p = _pack(base_flags, cur_cnt, cur_bw.to_bytes())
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

            snap = (len(cur_bw._buf), cur_bw._cur, cur_bw._nbits)
            ry, rcb, rcr = self._write_base_tile(cur_bw, tid, mode, dx, dy, y, cb, cr, qvec, qmat_c, keep_enh)
            pkt_len = hdr_size + cur_bw.byte_length

            if pkt_len > max_pkt or cur_cnt >= 255:
                del cur_bw._buf[snap[0]:]
                cur_bw._cur, cur_bw._nbits = snap[1], snap[2]
                if cur_cnt == 0:
                    continue
                if max_base_packets is not None and len(base_packets) + 1 >= max_base_packets:
                    break
                flush_base()
                ry, rcb, rcr = self._write_base_tile(cur_bw, tid, mode, dx, dy, y, cb, cr, qvec, qmat_c, keep_enh)
                pkt_len = hdr_size + cur_bw.byte_length
                if pkt_len > max_pkt:
                    cur_bw = BitWriter()
                    continue

            if base_bytes + pkt_len > base_budget_bytes and (base_bytes > 0 or cur_cnt > 0):
                del cur_bw._buf[snap[0]:]
                cur_bw._cur, cur_bw._nbits = snap[1], snap[2]
                break

            cur_cnt += 1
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
                else:
                    tiles_inter += 1

        flush_base()

        eff_enh_budget = enh_budget_bytes + max(0, base_budget_bytes - base_bytes)
        enh_cands: list[tuple[float, int]] = []
        eff_enh_th = max(5.0, self.cfg.enh_mse_threshold * (0.4 + 0.3 * qp_idx))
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

        enh_flags = base_flags | _FLAG_ENH
        enh_packets: list[bytes] = []
        enh_bytes = 0
        cur_ebw = BitWriter()
        cur_ecnt = 0
        tiles_enh = 0

        def flush_enh() -> None:
            nonlocal cur_ebw, cur_ecnt, enh_bytes
            if cur_ecnt == 0:
                return
            p = _pack(enh_flags, cur_ecnt, cur_ebw.to_bytes())
            enh_packets.append(p)
            enh_bytes += len(p)
            cur_ebw = BitWriter()
            cur_ecnt = 0

        for _, tid in enh_cands:
            if eff_enh_budget <= hdr_size:
                break
            ty, tx = divmod(tid, self.tiles_x)
            y0, x0 = ty * 16, tx * 16
            cy0, cx0 = ty * 8, tx * 8
            res_y = y[y0 : y0 + 16, x0 : x0 + 16] - next_base_y[y0 : y0 + 16, x0 : x0 + 16]
            res_cb = cb[cy0 : cy0 + 8, cx0 : cx0 + 8] - next_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8]
            res_cr = cr[cy0 : cy0 + 8, cx0 : cx0 + 8] - next_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8]

            snap = (len(cur_ebw._buf), cur_ebw._cur, cur_ebw._nbits)
            ey, ecb, ecr = self._write_enh_tile(cur_ebw, tid, res_y, res_cb, res_cr, qvec, qmat_c, enh_end)
            pkt_len = hdr_size + cur_ebw.byte_length

            if pkt_len > max_pkt or cur_ecnt >= 255:
                del cur_ebw._buf[snap[0]:]
                cur_ebw._cur, cur_ebw._nbits = snap[1], snap[2]
                if cur_ecnt == 0:
                    continue
                if max_enh_packets is not None and len(enh_packets) + 1 >= max_enh_packets:
                    break
                flush_enh()
                ey, ecb, ecr = self._write_enh_tile(cur_ebw, tid, res_y, res_cb, res_cr, qvec, qmat_c, enh_end)
                pkt_len = hdr_size + cur_ebw.byte_length
                if pkt_len > max_pkt:
                    cur_ebw = BitWriter()
                    continue

            if enh_bytes + pkt_len > eff_enh_budget:
                del cur_ebw._buf[snap[0]:]
                cur_ebw._cur, cur_ebw._nbits = snap[1], snap[2]
                break

            cur_ecnt += 1
            next_enh_y[y0 : y0 + 16, x0 : x0 + 16] = ey
            next_enh_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = ecb
            next_enh_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = ecr
            tiles_enh += 1

        flush_enh()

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
            disp_y = _deblock_luma(disp_y, strength=7.0 + 2.5 * qp)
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
            spatial_nb_hits=0,
            qp_index=qp_idx,
            local_recon_rgb=ycbcr420_to_rgb(disp_y, disp_cb, disp_cr, is_gray=not self.cfg.enable_chroma),
        )


class VoLoRaKLTUEPDecoder:
    """Loss-resilient Switched 8-Class KLT-UEP Decoder (zero drift under ENH loss)."""

    def __init__(self, width: int = 160, height: int = 112, enable_deblock: bool = True) -> None:
        self.width = width
        self.height = height
        self.tiles_x = width // 16
        self.tiles_y = height // 16
        self.num_tiles = self.tiles_x * self.tiles_y
        self.enable_deblock = enable_deblock
        self.bases = _KLT_BASES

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
                pkt_tx, pkt_ty = (dim_byte >> 4) & 0x0F, dim_byte & 0x0F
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
        last_chroma = True

        for pkt in base_packets:
            if len(pkt) < 3:
                continue
            flags_b, tile_count, dim_byte = struct.unpack_from("<BBB", pkt, 0)
            pkt_tx, pkt_ty = (dim_byte >> 4) & 0x0F, dim_byte & 0x0F
            if pkt_tx > 0 and pkt_ty > 0 and (pkt_tx != self.tiles_x or pkt_ty != self.tiles_y):
                continue
            qp = QP_TABLE[(flags_b >> 5) & 0x07]
            enable_chroma = bool((flags_b >> 4) & 0x01)
            last_qp = qp
            last_chroma = enable_chroma
            qvec, qmat_c = _KLT_Q_RAMP * qp, _QMAT_C_BASE * qp

            raw = pkt[3:]
            if flags_b & _FLAG_ZLIB:
                try:
                    raw = zlib.decompress(raw)
                except zlib.error:
                    continue
            br = BitReader(raw)
            for _ in range(tile_count):
                try:
                    self._decode_base_tile(br, prev_base_y, prev_base_cb, prev_base_cr, prev_enh_y, prev_enh_cb, prev_enh_cr, qvec, qmat_c, enable_chroma)
                except (EOFError, ValueError, IndexError):
                    break

        for pkt in enh_packets:
            if len(pkt) < 3:
                continue
            flags_b, tile_count, dim_byte = struct.unpack_from("<BBB", pkt, 0)
            pkt_tx, pkt_ty = (dim_byte >> 4) & 0x0F, dim_byte & 0x0F
            if pkt_tx > 0 and pkt_ty > 0 and (pkt_tx != self.tiles_x or pkt_ty != self.tiles_y):
                continue
            qp = QP_TABLE[(flags_b >> 5) & 0x07]
            enable_chroma = bool((flags_b >> 4) & 0x01)
            last_qp = qp
            qvec, qmat_c = _KLT_Q_RAMP * qp, _QMAT_C_BASE * qp

            raw = pkt[3:]
            if flags_b & _FLAG_ZLIB:
                try:
                    raw = zlib.decompress(raw)
                except zlib.error:
                    continue
            br = BitReader(raw)
            for _ in range(tile_count):
                try:
                    self._decode_enh_tile(br, qvec, qmat_c, enable_chroma)
                except (EOFError, ValueError, IndexError):
                    break

        disp_y = np.clip(self.ref_base_y + self.enh_y, 0.0, 255.0)
        if self.enable_deblock:
            disp_y = _deblock_luma(disp_y, strength=7.0 + 2.5 * last_qp)
        disp_cb = np.clip(self.ref_base_cb + self.enh_cb, 0.0, 255.0)
        disp_cr = np.clip(self.ref_base_cr + self.enh_cr, 0.0, 255.0)
        return ycbcr420_to_rgb(disp_y, disp_cb, disp_cr, is_gray=not last_chroma)

    def _decode_base_tile(
        self,
        br: BitReader,
        prev_base_y: np.ndarray,
        prev_base_cb: np.ndarray,
        prev_base_cr: np.ndarray,
        prev_enh_y: np.ndarray,
        prev_enh_cb: np.ndarray,
        prev_enh_cr: np.ndarray,
        qvec: np.ndarray,
        qmat_c: np.ndarray,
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
            self.enh_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = _extract_mv_chroma(prev_enh_cb, ty, tx, dx, dy)
            self.enh_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = _extract_mv_chroma(prev_enh_cr, ty, tx, dx, dy)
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

        klt_id = br.read_bits(3)
        basis = self.bases[klt_id]
        recon_y = np.empty((16, 16), dtype=np.float32)
        for by in (0, 8):
            for bx in (0, 8):
                r_blk = _decode_klt_band(br, basis, qvec, 0, _KLT_BASE_K)
                recon_y[by : by + 8, bx : bx + 8] = np.clip(pred_y[by : by + 8, bx : bx + 8] + r_blk, 0.0, 255.0)
        self.ref_base_y[y0 : y0 + 16, x0 : x0 + 16] = recon_y

        if enable_chroma:
            r_cb = _decode_dct_band(br, qmat_c, 0, _BASE_C_COEFFS)
            r_cr = _decode_dct_band(br, qmat_c, 0, _BASE_C_COEFFS)
            self.ref_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = np.clip(pred_cb + r_cb, 0.0, 255.0)
            self.ref_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = np.clip(pred_cr + r_cr, 0.0, 255.0)
        else:
            self.ref_base_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = 128.0
            self.ref_base_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = 128.0

        if not keep_enh:
            self.enh_y[y0 : y0 + 16, x0 : x0 + 16] = 0.0
            self.enh_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = 0.0
            self.enh_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = 0.0

    def _decode_enh_tile(
        self,
        br: BitReader,
        qvec: np.ndarray,
        qmat_c: np.ndarray,
        enable_chroma: bool,
    ) -> None:
        tid = br.read_bits(8)
        if tid >= self.num_tiles:
            raise ValueError(f"Invalid tile_id {tid}")
        klt_id = br.read_bits(3)
        basis = self.bases[klt_id]
        ty, tx = divmod(tid, self.tiles_x)
        y0, x0 = ty * 16, tx * 16
        cy0, cx0 = ty * 8, tx * 8

        enh_y = np.empty((16, 16), dtype=np.float32)
        for by in (0, 8):
            for bx in (0, 8):
                enh_y[by : by + 8, bx : bx + 8] = _decode_klt_band(br, basis, qvec, _KLT_BASE_K, 64)
        self.enh_y[y0 : y0 + 16, x0 : x0 + 16] = enh_y
        if enable_chroma:
            self.enh_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = _decode_dct_band(br, qmat_c, _BASE_C_COEFFS, 64)
            self.enh_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = _decode_dct_band(br, qmat_c, _BASE_C_COEFFS, 64)


def klt_uep_profile_id() -> int:
    return int(CodecProfile.KLT_UEP_YCBCR)
