"""VoLoRa-DCT, Error-Resilient Ultra-Low-Bitrate Tile Video CODEC.

- Color space: YCbCr 4:2:0 (each 16x16 macroblock = 4x 8x8 Y + 1x 8x8 Cb + 1x 8x8 Cr)
- Packet independence: Every LoRa packet is a self-contained bitstream of complete
  tiles decoded with zero inter-packet dependency. Losing a packet never corrupts
  unrelated tiles.
- Tile modes (2-bit mode code):
    0 = INTRA      : 8x8 DCT of full tile (used for startup & Rolling Intra-Refresh)
    1 = INTER_ZERO : 8x8 DCT residual vs previous reconstructed tile at (0, 0)
    2 = INTER_MV   : 1-byte integer MV (dx, dy in [-7..+7]) + 8x8 DCT residual
    3 = MV_COPY    : Pure motion-compensated copy (2 bytes total for a 16x16 block!)
- Rolling Intra-Refresh: Cyclically forces oldest tiles to INTRA so packet-loss
  artifacts heal automatically without huge I-frame bitrate spikes.
- Conditional Replenishment (Dirty Tiles): Prioritizes tiles by perceptual error
  (weighted MSE + age) and packs greedily into the exact frame byte budget.
- Compact zero-header bit-level entropy coding:
    ZigZag scan + Signed Exp-Golomb + Zero-Run-Length + EOB (no per-packet Huffman
    table overhead!).
- Lightweight post-decode deblocking filter to suppress blockiness at low bitrates.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
import numpy as np

from .media import normalize_input_frame, validate_codec_dims
from .protocol import CodecProfile
from .roi import roi_priority_weights
from .wavelet_ops import search_mv_diamond


def _make_dct8_matrix() -> np.ndarray:
    c = np.zeros((8, 8), dtype=np.float32)
    for u in range(8):
        alpha = math.sqrt(1.0 / 8.0) if u == 0 else math.sqrt(2.0 / 8.0)
        for x in range(8):
            c[u, x] = alpha * math.cos(((2 * x + 1) * u * math.pi) / 16.0)
    return c


_DCT8 = _make_dct8_matrix()
_DCT8_T = _DCT8.T.copy()

# Standard 8x8 ZigZag scan order (row, col)
_ZIGZAG_ORDER = np.array(
    [
        0,  1,  8, 16,  9,  2,  3, 10,
       17, 24, 32, 25, 18, 11,  4,  5,
       12, 19, 26, 33, 40, 48, 41, 34,
       27, 20, 13,  6,  7, 14, 21, 28,
       35, 42, 49, 56, 57, 50, 43, 36,
       29, 22, 15, 23, 30, 37, 44, 51,
       58, 59, 52, 45, 38, 31, 39, 46,
       53, 60, 61, 54, 47, 55, 62, 63,
    ],
    dtype=np.int32,
)

# Perceptual quantization base matrices (tuned for ultra-low bitrate readability)
_QMAT_Y_BASE = np.array(
    [
        [10, 11, 14, 18, 26, 36, 48, 60],
        [11, 12, 16, 22, 30, 44, 56, 68],
        [14, 16, 20, 26, 38, 52, 66, 78],
        [18, 22, 26, 34, 48, 64, 78, 90],
        [26, 30, 38, 48, 64, 80, 96, 110],
        [36, 44, 52, 64, 80, 98, 115, 128],
        [48, 56, 66, 78, 96, 115, 128, 140],
        [60, 68, 78, 90, 110, 128, 140, 160],
    ],
    dtype=np.float32,
)

_QMAT_C_BASE = np.array(
    [
        [16, 20, 28, 44, 68, 96, 120, 140],
        [20, 24, 34, 56, 84, 110, 130, 150],
        [28, 34, 48, 72, 100, 125, 145, 165],
        [44, 56, 72, 96, 125, 145, 165, 185],
        [68, 84, 100, 125, 145, 165, 185, 200],
        [96, 110, 125, 145, 165, 185, 200, 220],
        [120, 130, 145, 165, 185, 200, 220, 240],
        [140, 150, 165, 185, 200, 220, 240, 255],
    ],
    dtype=np.float32,
)

# 8 discrete QP levels (3 bits in packet header) spanning razor-sharp -> extreme compression
QP_TABLE: tuple[float, ...] = (0.45, 0.70, 1.0, 1.4, 1.95, 2.7, 3.8, 5.2)

# Tile modes
MODE_INTRA = 0
MODE_INTER_ZERO = 1
MODE_INTER_MV = 2
MODE_MV_COPY = 3


def dct2_8x8(block: np.ndarray) -> np.ndarray:
    return (_DCT8 @ block) @ _DCT8_T


def idct2_8x8(coeffs: np.ndarray) -> np.ndarray:
    return (_DCT8_T @ coeffs) @ _DCT8



def rgb_to_ycbcr420(
    rgb: np.ndarray,
    enable_chroma: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert HxWx3 uint8 RGB (H,W multiples of 16) -> Y (H,W), Cb (H/2,W/2), Cr (H/2,W/2) float32."""
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    if not enable_chroma:
        ch, cw = y.shape[0] // 2, y.shape[1] // 2
        neutral = np.full((ch, cw), 128.0, dtype=np.float32)
        return y, neutral, neutral.copy()
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    # 2x2 box downsample for 4:2:0 chroma
    cb_sub = 0.25 * (cb[0::2, 0::2] + cb[0::2, 1::2] + cb[1::2, 0::2] + cb[1::2, 1::2])
    cr_sub = 0.25 * (cr[0::2, 0::2] + cr[0::2, 1::2] + cr[1::2, 0::2] + cr[1::2, 1::2])
    return y, cb_sub, cr_sub


def ycbcr420_to_rgb(y: np.ndarray, cb_sub: np.ndarray, cr_sub: np.ndarray, is_gray: bool = False) -> np.ndarray:
    """Convert Y (H,W), Cb (H/2,W/2), Cr (H/2,W/2) float32 -> HxWx3 uint8 RGB."""
    if is_gray:
        yu8 = np.clip(np.rint(y), 0, 255).astype(np.uint8)
        return np.repeat(yu8[:, :, None], 3, axis=2)
    cb = np.repeat(np.repeat(cb_sub, 2, axis=0), 2, axis=1) - 128.0
    cr = np.repeat(np.repeat(cr_sub, 2, axis=0), 2, axis=1) - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


class BitWriter:
    __slots__ = ("_buf", "_cur", "_nbits")

    def __init__(self) -> None:
        self._buf = bytearray()
        self._cur = 0
        self._nbits = 0

    def write_bits(self, val: int, count: int) -> None:
        if count <= 0:
            return
        cur = (self._cur << count) | (val & ((1 << count) - 1))
        nbits = self._nbits + count
        buf = self._buf
        while nbits >= 8:
            nbits -= 8
            buf.append((cur >> nbits) & 0xFF)
        self._cur = cur & ((1 << nbits) - 1) if nbits else 0
        self._nbits = nbits

    def write_ue(self, val: int) -> None:
        """Unsigned 0-order Exp-Golomb code (val >= 0)."""
        v = val + 1
        bit_len = v.bit_length()
        self.write_bits(v, (bit_len << 1) - 1)

    def write_se(self, val: int) -> None:
        """Signed 0-order Exp-Golomb code (0->0, +1->1, -1->2, +2->3, -2->4...)."""

        if val == 0:
            self.write_bits(1, 1)
        elif val > 0:
            self.write_ue((val << 1) - 1)
        else:
            self.write_ue((-val) << 1)

    @property
    def bit_length(self) -> int:
        return (len(self._buf) << 3) + self._nbits

    @property
    def byte_length(self) -> int:
        return (self.bit_length + 7) >> 3

    def to_bytes(self) -> bytes:
        if self._nbits > 0:
            return bytes(self._buf) + bytes([self._cur << (8 - self._nbits)])
        return bytes(self._buf)


class BitReader:
    __slots__ = ("_data", "_pos", "_total_bits")

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0
        self._total_bits = len(data) << 3

    def read_bits(self, count: int) -> int:
        if count <= 0:
            return 0
        pos = self._pos
        end = pos + count
        if end > self._total_bits:
            raise EOFError("BitReader exhausted")
        data = self._data
        byte_idx = pos >> 3
        bit_off = pos & 7
        bits_left_in_byte = 8 - bit_off
        if count <= bits_left_in_byte:
            val = (data[byte_idx] >> (bits_left_in_byte - count)) & ((1 << count) - 1)
        else:
            val = data[byte_idx] & ((1 << bits_left_in_byte) - 1)
            rem = count - bits_left_in_byte
            byte_idx += 1
            while rem >= 8:
                val = (val << 8) | data[byte_idx]
                byte_idx += 1
                rem -= 8
            if rem > 0:
                val = (val << rem) | (data[byte_idx] >> (8 - rem))
        self._pos = end
        return val

    def read_ue(self) -> int:
        zeros = 0
        pos = self._pos
        total = self._total_bits
        data = self._data
        while True:
            if pos >= total:
                raise EOFError("BitReader exhausted")
            if (data[pos >> 3] >> (7 - (pos & 7))) & 1:
                pos += 1
                break
            zeros += 1
            pos += 1
            if zeros > 24:
                raise ValueError("Corrupt Exp-Golomb prefix")
        self._pos = pos
        if zeros == 0:
            return 0
        suffix = self.read_bits(zeros)
        return ((1 << zeros) | suffix) - 1

    def read_se(self) -> int:
        u = self.read_ue()
        if u == 0:
            return 0
        if u & 1:
            return (u + 1) >> 1
        return -(u >> 1)


def _encode_block(
    bw: BitWriter,
    block: np.ndarray,
    qmat: np.ndarray,
    max_coeffs: int,
    deadzone: float = 0.58,
) -> np.ndarray:
    """DCT + deadzone quantize + encode 8x8 block; returns reconstructed 8x8 block."""

    coeffs = dct2_8x8(block)
    scaled = coeffs / qmat
    # Deadzone quantization suppresses sensor noise and tiny AC ripples
    mag = np.floor(np.maximum(0.0, np.abs(scaled) - (deadzone - 0.5)) + 0.5)
    q = (np.sign(scaled) * mag).astype(np.int32)

    zz = q.ravel()[_ZIGZAG_ORDER]
    if max_coeffs < 64:
        zz[max_coeffs:] = 0

    # Find last non-zero index
    nz = np.flatnonzero(zz)
    if len(nz) == 0:
        bw.write_bits(0, 1)  # coded_block_flag = 0 (all zero -> 1 bit!)
        return np.zeros((8, 8), dtype=np.float32)

    bw.write_bits(1, 1)  # coded_block_flag = 1
    last_idx = int(nz[-1])
    # Encode DC directly (signed Exp-Golomb)
    bw.write_se(int(zz[0]))
    # Encode AC runs until last_idx
    idx = 1
    while idx <= last_idx:
        run = 0
        while idx <= last_idx and zz[idx] == 0:
            run += 1
            idx += 1
        level = int(zz[idx])
        # Marker bit 1 = (run, level) pair follows; 0 = EOB
        bw.write_bits(1, 1)
        bw.write_ue(run)
        # Level is guaranteed non-zero -> encode sign + (|level| - 1)
        bw.write_bits(1 if level < 0 else 0, 1)
        bw.write_ue(abs(level) - 1)
        idx += 1
    bw.write_bits(0, 1)  # EOB

    # Local inverse reconstruction (exact match to decoder!)
    q_recon = np.zeros(64, dtype=np.float32)
    q_recon[_ZIGZAG_ORDER] = zz.astype(np.float32)
    return idct2_8x8(q_recon.reshape(8, 8) * qmat)


def _decode_block(br: BitReader, qmat: np.ndarray) -> np.ndarray:
    if br.read_bits(1) == 0:
        return np.zeros((8, 8), dtype=np.float32)
    zz = np.zeros(64, dtype=np.float32)
    zz[0] = float(br.read_se())
    idx = 1
    while br.read_bits(1) == 1:
        run = br.read_ue()
        sign = br.read_bits(1)
        mag = br.read_ue() + 1
        idx += run
        if idx >= 64:
            break
        zz[idx] = -float(mag) if sign else float(mag)
        idx += 1
    q_recon = np.zeros(64, dtype=np.float32)
    q_recon[_ZIGZAG_ORDER] = zz
    return idct2_8x8(q_recon.reshape(8, 8) * qmat)


def _search_mv(
    curr_tile: np.ndarray,
    ref_y: np.ndarray,
    ty: int,
    tx: int,
    search_range: int = 6,
) -> tuple[int, int, float, float]:
    """Fast Diamond Search integer motion estimation (compatible with all codecs)."""

    return search_mv_diamond(curr_tile, ref_y, ty, tx, search_range=search_range)


def _extract_mv_chroma(ref_c: np.ndarray, ty: int, tx: int, dx: int, dy: int) -> np.ndarray:
    """Extract 8x8 motion-compensated chroma patch (half-resolution shift)."""
    ch, cw = ref_c.shape
    cy = int(np.clip(ty * 8 + (dy // 2), 0, ch - 8))
    cx = int(np.clip(tx * 8 + (dx // 2), 0, cw - 8))
    return ref_c[cy : cy + 8, cx : cx + 8]


def _deblock_luma(y: np.ndarray, strength: float = 12.0) -> np.ndarray:
    """Fast edge-preserving deblocking filter across 8x8 and 16x16 block boundaries."""
    out = y.copy()
    h, w = out.shape
    # Vertical boundaries
    for x in range(8, w, 8):
        p = out[:, x - 1]
        q = out[:, x]
        diff = q - p
        mask = np.abs(diff) < strength
        delta = np.where(mask, 0.28 * diff, 0.0)
        out[:, x - 1] += delta
        out[:, x] -= delta
    # Horizontal boundaries
    for y_idx in range(8, h, 8):
        p = out[y_idx - 1, :]
        q = out[y_idx, :]
        diff = q - p
        mask = np.abs(diff) < strength
        delta = np.where(mask, 0.28 * diff, 0.0)
        out[y_idx - 1, :] += delta
        out[y_idx, :] -= delta
    return np.clip(out, 0.0, 255.0)


# -------------------------------------------------------------------------------
# VoLoRa-DCT Encoder & Decoder
# -------------------------------------------------------------------------------

@dataclass
class CodecConfig:
    width: int = 160
    height: int = 112               # Multiples of 16 -> 10x7 = 70 tiles
    qp_index: int = 2               # 0..7 index into QP_TABLE
    max_y_coeffs: int = 16          # ZigZag truncation per 8x8 Y block (1..64)
    max_c_coeffs: int = 6           # ZigZag truncation per 8x8 Cb/Cr block
    intra_refresh_tiles: int = 6    # Rolling intra tiles per frame (heals loss in ~12 frames)
    dirty_mse_threshold: float = 16.0
    mv_search_range: int = 6
    enable_chroma: bool = True
    temporal_denoise: float = 0.12  # Mild temporal pre-filter (0=off, 0.1-0.25 removes sensor noise)
    enable_deblock: bool = True
    enable_roi: bool = False
    max_packet_payload: int = 244   # Leaves room for 8B OTA header + 1B FEC shard len


@dataclass(slots=True)
class EncodedFrame:
    frame_id: int
    packets: list[bytes]            # Independent LoRa-ready codec packets (<= max_packet_payload)
    total_bytes: int
    tiles_intra: int
    tiles_inter: int
    tiles_mv_copy: int
    tiles_skipped: int
    qp_index: int
    local_recon_rgb: np.ndarray


class VoLoRaEncoder:
    """Stateful VoLoRa-Classic tile encoder with closed-loop reconstruction."""

    def __init__(self, cfg: CodecConfig) -> None:
        tiles_x, tiles_y = validate_codec_dims(cfg.width, cfg.height)
        if cfg.max_packet_payload > 246:
            raise ValueError(
                f"max_packet_payload={cfg.max_packet_payload} exceeds 246 B (FEC 1-byte length prefix limit)"
            )
        self.cfg = cfg
        self.tiles_x = tiles_x
        self.tiles_y = tiles_y
        self.num_tiles = self.tiles_x * self.tiles_y
        self.frame_id = 0

        # Closed-loop reference frame (mirrors decoder state)
        self.ref_y = np.full((cfg.height, cfg.width), 128.0, dtype=np.float32)
        self.ref_cb = np.full((cfg.height // 2, cfg.width // 2), 128.0, dtype=np.float32)
        self.ref_cr = np.full((cfg.height // 2, cfg.width // 2), 128.0, dtype=np.float32)
        self.prev_src_y: np.ndarray | None = None

        # Per-tile intra-refresh age (initialized high so first frames refresh rapidly)
        self.tile_age = np.arange(self.num_tiles, dtype=np.int32) + 100
        self._intra_cursor = 0

    def _encode_single_tile(
        self,
        tile_id: int,
        mode: int,
        dx: int,
        dy: int,
        y_curr: np.ndarray,
        cb_curr: np.ndarray,
        cr_curr: np.ndarray,
        qp_idx: int,
    ) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray]:
        """Encode one 16x16 tile into a compact bit-aligned byte string + local recon."""

        ty, tx = divmod(tile_id, self.tiles_x)
        y0, x0 = ty * 16, tx * 16
        cy0, cx0 = ty * 8, tx * 8

        tile_y = y_curr[y0 : y0 + 16, x0 : x0 + 16]
        tile_cb = cb_curr[cy0 : cy0 + 8, cx0 : cx0 + 8]
        tile_cr = cr_curr[cy0 : cy0 + 8, cx0 : cx0 + 8]

        qp = QP_TABLE[qp_idx]
        qmat_y = _QMAT_Y_BASE * qp
        qmat_c = _QMAT_C_BASE * qp

        bw = BitWriter()
        # Tile header: tile_id (8 bits), mode (2 bits)
        bw.write_bits(tile_id, 8)
        bw.write_bits(mode, 2)

        if mode == MODE_MV_COPY:
            bw.write_bits((dx + 7) & 0x0F, 4)
            bw.write_bits((dy + 7) & 0x0F, 4)
            pred_y = self.ref_y[y0 + dy : y0 + dy + 16, x0 + dx : x0 + dx + 16].copy()
            pred_cb = _extract_mv_chroma(self.ref_cb, ty, tx, dx, dy).copy()
            pred_cr = _extract_mv_chroma(self.ref_cr, ty, tx, dx, dy).copy()
            return bw.to_bytes(), pred_y, pred_cb, pred_cr

        if mode == MODE_INTRA:
            pred_y = np.full((16, 16), 128.0, dtype=np.float32)
            pred_cb = np.full((8, 8), 128.0, dtype=np.float32)
            pred_cr = np.full((8, 8), 128.0, dtype=np.float32)
        elif mode == MODE_INTER_ZERO:
            pred_y = self.ref_y[y0 : y0 + 16, x0 : x0 + 16]
            pred_cb = self.ref_cb[cy0 : cy0 + 8, cx0 : cx0 + 8]
            pred_cr = self.ref_cr[cy0 : cy0 + 8, cx0 : cx0 + 8]
        else:  # MODE_INTER_MV
            bw.write_bits((dx + 7) & 0x0F, 4)
            bw.write_bits((dy + 7) & 0x0F, 4)
            pred_y = self.ref_y[y0 + dy : y0 + dy + 16, x0 + dx : x0 + dx + 16]
            pred_cb = _extract_mv_chroma(self.ref_cb, ty, tx, dx, dy)
            pred_cr = _extract_mv_chroma(self.ref_cr, ty, tx, dx, dy)

        res_y = tile_y - pred_y
        # Higher quality QP levels allow more AC frequencies; coarse QP truncates aggressively
        eff_y_coeffs = min(64, max(self.cfg.max_y_coeffs, 36 - qp_idx * 4))
        eff_c_coeffs = min(32, max(self.cfg.max_c_coeffs, 12 - qp_idx))
        recon_y = np.empty((16, 16), dtype=np.float32)
        for by in (0, 8):
            for bx in (0, 8):
                r_blk = _encode_block(bw, res_y[by : by + 8, bx : bx + 8], qmat_y, eff_y_coeffs)
                recon_y[by : by + 8, bx : bx + 8] = np.clip(pred_y[by : by + 8, bx : bx + 8] + r_blk, 0.0, 255.0)

        if self.cfg.enable_chroma:
            r_cb = _encode_block(bw, tile_cb - pred_cb, qmat_c, eff_c_coeffs)
            r_cr = _encode_block(bw, tile_cr - pred_cr, qmat_c, eff_c_coeffs)
            recon_cb = np.clip(pred_cb + r_cb, 0.0, 255.0)
            recon_cr = np.clip(pred_cr + r_cr, 0.0, 255.0)
        else:
            recon_cb = np.full((8, 8), 128.0, dtype=np.float32)
            recon_cr = np.full((8, 8), 128.0, dtype=np.float32)

        return bw.to_bytes(), recon_y, recon_cb, recon_cr

    def encode_frame(
        self,
        rgb: np.ndarray,
        max_bytes_budget: int,
        qp_override: int | None = None,
        max_packets: int | None = None,
    ) -> EncodedFrame:
        """Encode one RGB/Gray frame (auto-normalized to cfg size) within `max_bytes_budget`."""

        if rgb.ndim != 3 or rgb.shape[0] != self.cfg.height or rgb.shape[1] != self.cfg.width or rgb.shape[2] != 3:
            rgb = normalize_input_frame(rgb, self.cfg.width, self.cfg.height)
        y, cb, cr = rgb_to_ycbcr420(rgb, enable_chroma=self.cfg.enable_chroma)

        # Mild edge-preserving temporal denoiser on luma before encoding
        prev_y_for_roi = self.prev_src_y
        if self.prev_src_y is not None and self.cfg.temporal_denoise > 0.0:
            diff = np.abs(y - self.prev_src_y)
            alpha = np.where(diff < 10.0, self.cfg.temporal_denoise, 0.0)
            y = (1.0 - alpha) * y + alpha * self.prev_src_y
        self.prev_src_y = y.copy()

        roi_w = roi_priority_weights(y, prev_y_for_roi, tile_size=16)[0] if self.cfg.enable_roi else None

        qp_idx = self.cfg.qp_index if qp_override is None else int(np.clip(qp_override, 0, 7))
        self.tile_age += 1

        # Pick rolling intra-refresh tiles for this frame
        forced_intra: set[int] = set()
        for _ in range(min(self.cfg.intra_refresh_tiles, self.num_tiles)):
            forced_intra.add(self._intra_cursor)
            self._intra_cursor = (self._intra_cursor + 1) % self.num_tiles

        # Score every tile by Rate-Distortion efficiency & select candidate mode
        eff_dirty_thresh = max(4.0, self.cfg.dirty_mse_threshold * (0.45 + 0.35 * qp_idx))
        candidates: list[tuple[float, int, int, int, int]] = []
        for tid in range(self.num_tiles):
            ty, tx = divmod(tid, self.tiles_x)
            y0, x0 = ty * 16, tx * 16
            cy0, cx0 = ty * 8, tx * 8

            curr_y = y[y0 : y0 + 16, x0 : x0 + 16]
            ref_y_t = self.ref_y[y0 : y0 + 16, x0 : x0 + 16]
            mse_y = float(np.mean((curr_y - ref_y_t) ** 2))
            if self.cfg.enable_chroma:
                mse_cb = float(np.mean((cb[cy0 : cy0 + 8, cx0 : cx0 + 8] - self.ref_cb[cy0 : cy0 + 8, cx0 : cx0 + 8]) ** 2))
                mse_cr = float(np.mean((cr[cy0 : cy0 + 8, cx0 : cx0 + 8] - self.ref_cr[cy0 : cy0 + 8, cx0 : cx0 + 8]) ** 2))
                score = mse_y + 0.35 * (mse_cb + mse_cr)
            else:
                score = mse_y
            if roi_w is not None:
                score *= float(roi_w[ty, tx])

            is_forced = tid in forced_intra
            if not is_forced and score < eff_dirty_thresh:
                continue

            if is_forced or self.frame_id == 0:
                # High priority for rolling intra so loss always heals smoothly
                priority = score + 2000.0 + float(self.tile_age[tid]) * 2.0
                candidates.append((priority, tid, MODE_INTRA, 0, 0))
            else:
                # Try integer motion estimation to beat static residual
                dx, dy, sad_mv, sad_zero = _search_mv(
                    curr_y, self.ref_y, ty, tx, self.cfg.mv_search_range
                )
                if (dx != 0 or dy != 0) and sad_mv < sad_zero * 0.78:
                    if sad_mv < 4.5:
                        mode = MODE_MV_COPY
                        # 2-byte MV_COPY gives huge distortion/byte -> prioritize before heavy tiles!
                        priority = score * 6.0 + 1500.0
                    else:
                        mode = MODE_INTER_MV
                        priority = score * 1.15 + float(self.tile_age[tid]) * 0.5
                else:
                    dx, dy = 0, 0
                    var_curr = float(np.var(curr_y))
                    mode = MODE_INTRA if mse_y > var_curr * 1.15 and mse_y > 600.0 else MODE_INTER_ZERO
                    priority = score + float(self.tile_age[tid]) * 0.5
                candidates.append((priority, tid, mode, dx, dy))

        # Sort highest perceptual gain first
        candidates.sort(key=lambda item: item[0], reverse=True)

        # Pack encoded tiles into independent LoRa packets within max_bytes_budget
        # Packet codec header = 3 bytes: [qp_idx:3 | chroma:1 | rsv:4] [tile_count:8] [w_tiles:4 | h_tiles:4]
        pkt_hdr_size = 3
        max_pkt = self.cfg.max_packet_payload
        packets: list[bytes] = []
        cur_tiles: list[bytes] = []
        cur_pkt_len = pkt_hdr_size
        total_bytes = 0

        tiles_intra = 0
        tiles_inter = 0
        tiles_mv_copy = 0

        # Staged reference update (so motion estimation within the frame uses previous frame cleanly)
        next_ref_y = self.ref_y.copy()
        next_ref_cb = self.ref_cb.copy()
        next_ref_cr = self.ref_cr.copy()

        def flush_packet() -> None:
            nonlocal cur_tiles, cur_pkt_len, total_bytes
            if not cur_tiles:
                return
            flags_byte = ((qp_idx & 0x07) << 5) | ((1 if self.cfg.enable_chroma else 0) << 4)
            dim_byte = ((self.tiles_x & 0x0F) << 4) | (self.tiles_y & 0x0F)
            # Each tile prefixed by 1-byte tile_len (supports fast independent scanning/skipping)
            body = bytearray(struct.pack("<BBB", flags_byte, len(cur_tiles), dim_byte))
            for tbytes in cur_tiles:
                body.append(len(tbytes))
                body.extend(tbytes)
            packets.append(bytes(body))
            total_bytes += len(body)
            cur_tiles = []
            cur_pkt_len = pkt_hdr_size

        for _, tid, mode, dx, dy in candidates:
            tbytes, ry, rcb, rcr = self._encode_single_tile(tid, mode, dx, dy, y, cb, cr, qp_idx)
            entry_len = 1 + len(tbytes)
            if entry_len + pkt_hdr_size > max_pkt:
                continue  # Safety guard for pathological single tile

            # Check if starting a new packet would exceed frame byte budget or packet limit
            if cur_pkt_len + entry_len > max_pkt:
                if max_packets is not None and len(packets) + 1 >= max_packets:
                    break
                flush_packet()
            if total_bytes + cur_pkt_len + entry_len > max_bytes_budget:
                # Stop once budget is reached (always allow at least 1 tile if frame empty)
                if total_bytes > 0 or cur_tiles:
                    break

            cur_tiles.append(tbytes)
            cur_pkt_len += entry_len

            # Commit reconstructed tile into next_ref
            ty, tx = divmod(tid, self.tiles_x)
            y0, x0 = ty * 16, tx * 16
            cy0, cx0 = ty * 8, tx * 8
            next_ref_y[y0 : y0 + 16, x0 : x0 + 16] = ry
            next_ref_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = rcb
            next_ref_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = rcr

            if mode == MODE_INTRA:
                tiles_intra += 1
                self.tile_age[tid] = 0
            elif mode == MODE_MV_COPY:
                tiles_mv_copy += 1
            else:
                tiles_inter += 1

        flush_packet()

        self.ref_y = next_ref_y
        self.ref_cb = next_ref_cb
        self.ref_cr = next_ref_cr

        fid = self.frame_id
        self.frame_id = (self.frame_id + 1) & 0xFF
        coded_tiles = tiles_intra + tiles_inter + tiles_mv_copy
        recon_rgb = ycbcr420_to_rgb(
            self.ref_y, self.ref_cb, self.ref_cr, is_gray=not self.cfg.enable_chroma
        )
        return EncodedFrame(
            frame_id=fid,
            packets=packets,
            total_bytes=total_bytes,
            tiles_intra=tiles_intra,
            tiles_inter=tiles_inter,
            tiles_mv_copy=tiles_mv_copy,
            tiles_skipped=self.num_tiles - coded_tiles,
            qp_index=qp_idx,
            local_recon_rgb=recon_rgb,
        )


class VoLoRaDecoder:
    """Loss-resilient VoLoRa-Classic tile decoder with error concealment & deblocking."""

    def __init__(self, width: int = 160, height: int = 112, enable_deblock: bool = True) -> None:
        self.width = width
        self.height = height
        self.tiles_x = width // 16
        self.tiles_y = height // 16
        self.num_tiles = self.tiles_x * self.tiles_y
        self.enable_deblock = enable_deblock

        self.ref_y = np.full((height, width), 128.0, dtype=np.float32)
        self.ref_cb = np.full((height // 2, width // 2), 128.0, dtype=np.float32)
        self.ref_cr = np.full((height // 2, width // 2), 128.0, dtype=np.float32)
        self.packets_decoded = 0
        self.tiles_decoded = 0

    def _resize(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.tiles_x = width // 16
        self.tiles_y = height // 16
        self.num_tiles = self.tiles_x * self.tiles_y
        self.ref_y = np.full((height, width), 128.0, dtype=np.float32)
        self.ref_cb = np.full((height // 2, width // 2), 128.0, dtype=np.float32)
        self.ref_cr = np.full((height // 2, width // 2), 128.0, dtype=np.float32)

    def decode_frame_packets(self, packets: list[bytes]) -> np.ndarray:
        """Apply any subset of received codec packets for a frame; returns RGB uint8."""

        # Auto-detect resolution changes from dim_byte in packet header
        for pkt in packets:
            if len(pkt) >= 3:
                dim_byte = pkt[2]
                pkt_tx = (dim_byte >> 4) & 0x0F
                pkt_ty = dim_byte & 0x0F
                if pkt_tx > 0 and pkt_ty > 0 and (pkt_tx != self.tiles_x or pkt_ty != self.tiles_y):
                    self._resize(pkt_tx * 16, pkt_ty * 16)
                break

        # Use snapshot of previous frame for motion compensation consistency
        prev_y = self.ref_y.copy()
        prev_cb = self.ref_cb.copy()
        prev_cr = self.ref_cr.copy()
        last_qp = 2.0

        for pkt in packets:
            if len(pkt) < 3:
                continue
            flags_byte, tile_count, dim_byte = struct.unpack_from("<BBB", pkt, 0)
            pkt_tx = (dim_byte >> 4) & 0x0F
            pkt_ty = dim_byte & 0x0F
            if pkt_tx > 0 and pkt_ty > 0 and (pkt_tx != self.tiles_x or pkt_ty != self.tiles_y):
                continue
            qp_idx = (flags_byte >> 5) & 0x07
            enable_chroma = bool((flags_byte >> 4) & 0x01)
            qp = QP_TABLE[qp_idx]
            last_qp = qp
            qmat_y = _QMAT_Y_BASE * qp
            qmat_c = _QMAT_C_BASE * qp

            offset = 3
            self.packets_decoded += 1
            for _ in range(tile_count):
                if offset >= len(pkt):
                    break
                tlen = pkt[offset]
                offset += 1
                if offset + tlen > len(pkt):
                    break
                tdata = pkt[offset : offset + tlen]
                offset += tlen
                try:
                    self._decode_tile(tdata, prev_y, prev_cb, prev_cr, qmat_y, qmat_c, enable_chroma)
                    self.tiles_decoded += 1
                except (EOFError, ValueError, IndexError):
                    # Keep previous tile content untouched
                    continue

        disp_y = _deblock_luma(self.ref_y, strength=8.0 + 3.0 * last_qp) if self.enable_deblock else self.ref_y
        return ycbcr420_to_rgb(disp_y, self.ref_cb, self.ref_cr)

    def _decode_tile(
        self,
        tdata: bytes,
        prev_y: np.ndarray,
        prev_cb: np.ndarray,
        prev_cr: np.ndarray,
        qmat_y: np.ndarray,
        qmat_c: np.ndarray,
        enable_chroma: bool,
    ) -> None:
        br = BitReader(tdata)
        tile_id = br.read_bits(8)
        mode = br.read_bits(2)
        if tile_id >= self.num_tiles:
            return
        ty, tx = divmod(tile_id, self.tiles_x)
        y0, x0 = ty * 16, tx * 16
        cy0, cx0 = ty * 8, tx * 8

        if mode == MODE_MV_COPY:
            dx = br.read_bits(4) - 7
            dy = br.read_bits(4) - 7
            ry = int(np.clip(y0 + dy, 0, self.height - 16))
            rx = int(np.clip(x0 + dx, 0, self.width - 16))
            self.ref_y[y0 : y0 + 16, x0 : x0 + 16] = prev_y[ry : ry + 16, rx : rx + 16]
            self.ref_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = _extract_mv_chroma(prev_cb, ty, tx, dx, dy)
            self.ref_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = _extract_mv_chroma(prev_cr, ty, tx, dx, dy)
            return

        if mode == MODE_INTRA:
            pred_y = np.full((16, 16), 128.0, dtype=np.float32)
            pred_cb = np.full((8, 8), 128.0, dtype=np.float32)
            pred_cr = np.full((8, 8), 128.0, dtype=np.float32)
        elif mode == MODE_INTER_ZERO:
            pred_y = prev_y[y0 : y0 + 16, x0 : x0 + 16]
            pred_cb = prev_cb[cy0 : cy0 + 8, cx0 : cx0 + 8]
            pred_cr = prev_cr[cy0 : cy0 + 8, cx0 : cx0 + 8]
        else:  # MODE_INTER_MV
            dx = br.read_bits(4) - 7
            dy = br.read_bits(4) - 7
            ry = int(np.clip(y0 + dy, 0, self.height - 16))
            rx = int(np.clip(x0 + dx, 0, self.width - 16))
            pred_y = prev_y[ry : ry + 16, rx : rx + 16]
            pred_cb = _extract_mv_chroma(prev_cb, ty, tx, dx, dy)
            pred_cr = _extract_mv_chroma(prev_cr, ty, tx, dx, dy)

        recon_y = np.empty((16, 16), dtype=np.float32)
        for by in (0, 8):
            for bx in (0, 8):
                r_blk = _decode_block(br, qmat_y)
                recon_y[by : by + 8, bx : bx + 8] = np.clip(pred_y[by : by + 8, bx : bx + 8] + r_blk, 0.0, 255.0)
        self.ref_y[y0 : y0 + 16, x0 : x0 + 16] = recon_y

        if enable_chroma:
            r_cb = _decode_block(br, qmat_c)
            r_cr = _decode_block(br, qmat_c)
            self.ref_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = np.clip(pred_cb + r_cb, 0.0, 255.0)
            self.ref_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = np.clip(pred_cr + r_cr, 0.0, 255.0)
        else:
            self.ref_cb[cy0 : cy0 + 8, cx0 : cx0 + 8] = 128.0
            self.ref_cr[cy0 : cy0 + 8, cx0 : cx0 + 8] = 128.0


def codec_profile_id(cfg: CodecConfig) -> int:
    return int(CodecProfile.CLASSIC_DCT_YCBCR if cfg.enable_chroma else CodecProfile.CLASSIC_DCT_GRAY)
