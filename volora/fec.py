"""Systematic Cauchy Reed-Solomon FEC over GF(2^8)

Designed for VoLoRa packet-level erasure coding:
- Encodes K data payloads into M parity payloads (K + M <= 255).
- Systematic: first K packets are unmodified data payloads.
- Recovers any subset of up to M lost packets (data or parity) via Gauss-Jordan inversion.
- Handles variable-length packets transparently using a 1-byte length prefix inside
  each padded shard (fits OTA_MAX_PAYLOAD = 247 bytes -> max user payload 246 bytes).
"""

from __future__ import annotations

import numpy as np

# Primitive polynomial for GF(2^8): x^8 + x^4 + x^3 + x^2 + 1 = 0x11D
_PRIM_POLY = 0x11D


def _build_gf_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    exp_tbl = np.zeros(512, dtype=np.uint8)
    log_tbl = np.zeros(256, dtype=np.int16)
    x = 1
    for i in range(255):
        exp_tbl[i] = x
        log_tbl[x] = i
        x <<= 1
        if x & 0x100:
            x ^= _PRIM_POLY
    exp_tbl[255:510] = exp_tbl[0:255]

    # Full 256x256 multiplication lookup table for ultra-fast vectorized matmul
    mul_tbl = np.zeros((256, 256), dtype=np.uint8)
    for a in range(1, 256):
        la = int(log_tbl[a])
        for b in range(1, 256):
            mul_tbl[a, b] = exp_tbl[la + int(log_tbl[b])]
    return exp_tbl, log_tbl, mul_tbl


_EXP, _LOG, _MUL = _build_gf_tables()


def _gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("Cannot invert 0 in GF(2^8)")
    return int(_EXP[255 - int(_LOG[a])])


def _gf_cauchy_matrix(m: int, k: int) -> np.ndarray:
    """Build M x K Cauchy matrix over GF(2^8): C[i, j] = 1 / (x_i XOR y_j)."""
    if m + k > 255:
        raise ValueError("K + M must be <= 255 in GF(2^8)")
    mat = np.zeros((m, k), dtype=np.uint8)
    for i in range(m):
        xi = k + i  # distinct from 0..k-1
        for j in range(k):
            yj = j
            mat[i, j] = _gf_inv(xi ^ yj)
    return mat


def _gf_mat_mul_bytes(mat: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Multiply (R, C) GF(2^8) matrix by (C, L) uint8 data block -> (R, L) uint8."""

    rows, cols = mat.shape
    length = data.shape[1]
    out = np.zeros((rows, length), dtype=np.uint8)
    for r in range(rows):
        acc = np.zeros(length, dtype=np.uint8)
        for c in range(cols):
            coeff = int(mat[r, c])
            if coeff != 0:
                acc ^= _MUL[coeff, data[c]]
        out[r] = acc
    return out


def _gf_invert_matrix(a: np.ndarray) -> np.ndarray:
    """Gauss-Jordan inversion of a square (K, K) matrix over GF(2^8)."""

    k = a.shape[0]
    m = a.astype(np.uint8, copy=True)
    inv = np.eye(k, dtype=np.uint8)
    for col in range(k):
        # Find non-zero pivot
        pivot = -1
        for row in range(col, k):
            if m[row, col] != 0:
                pivot = row
                break
        if pivot == -1:
            raise ValueError("Singular matrix in GF(2^8) FEC decode")
        if pivot != col:
            m[[col, pivot]] = m[[pivot, col]]
            inv[[col, pivot]] = inv[[pivot, col]]
        inv_piv = _gf_inv(int(m[col, col]))
        m[col] = _MUL[inv_piv, m[col]]
        inv[col] = _MUL[inv_piv, inv[col]]
        for row in range(k):
            if row != col and m[row, col] != 0:
                factor = int(m[row, col])
                m[row] ^= _MUL[factor, m[col]]
                inv[row] ^= _MUL[factor, inv[col]]
    return inv


class SystematicRSFEC:
    """Systematic Cauchy Reed-Solomon erasure coder for variable-length LoRa packets."""

    def __init__(self) -> None:
        self._cauchy_cache: dict[tuple[int, int], np.ndarray] = {}

    def _get_cauchy(self, m: int, k: int) -> np.ndarray:
        key = (m, k)
        mat = self._cauchy_cache.get(key)
        if mat is None:
            mat = _gf_cauchy_matrix(m, k)
            self._cauchy_cache[key] = mat
        return mat

    def encode(self, data_packets: list[bytes], m_parity: int) -> list[bytes]:
        """Generate `m_parity` parity payloads for `data_packets`.

        Returns list of `m_parity` bytes objects (each length = max_data_len + 1).
        Data packets themselves are transmitted unmodified, the 1-byte length
        prefix is virtual for data packets and embedded in the parity calculation
        so recovered packets restore their exact original length.
        """

        k = len(data_packets)
        if k == 0 or m_parity <= 0:
            return []
        max_len = max(len(p) for p in data_packets)
        if max_len > 246:
            raise ValueError(f"Data payload {max_len} exceeds max 246 bytes for FEC shard")
        shard_len = max_len + 1
        block = np.zeros((k, shard_len), dtype=np.uint8)
        for i, p in enumerate(data_packets):
            block[i, 0] = len(p)
            if len(p) > 0:
                block[i, 1 : 1 + len(p)] = np.frombuffer(p, dtype=np.uint8)
        cauchy = self._get_cauchy(m_parity, k)
        parity = _gf_mat_mul_bytes(cauchy, block)
        return [parity[i].tobytes() for i in range(m_parity)]

    def decode(self, k_data: int, m_parity: int, received: dict[int, bytes]) -> tuple[list[bytes | None], int]:
        """Recover missing data packets from received data (0..K-1) and parity (K..K+M-1).

        Returns:
            (data_packets, num_recovered) where each entry in data_packets is bytes or None.
        """

        out: list[bytes | None] = [received.get(i) for i in range(k_data)]
        missing_data = [i for i in range(k_data) if i not in received]
        if not missing_data:
            return out, 0

        # Need at least K total received packets (data + parity) to invert
        avail_indices = sorted(i for i in received.keys() if 0 <= i < k_data + m_parity)
        if len(avail_indices) < k_data or m_parity <= 0:
            return out, 0

        # Determine shard length from any received parity packet (exact)
        parity_lens = [len(received[i]) for i in avail_indices if i >= k_data]
        if not parity_lens:
            return out, 0
        shard_len = parity_lens[0]

        # Select K rows: all available data packets first, then parity packets
        selected = avail_indices[:k_data]
        cauchy = self._get_cauchy(m_parity, k_data)

        sub_mat = np.zeros((k_data, k_data), dtype=np.uint8)
        rx_block = np.zeros((k_data, shard_len), dtype=np.uint8)

        for row, idx in enumerate(selected):
            pkt = received[idx]
            if idx < k_data:
                sub_mat[row, idx] = 1
                rx_block[row, 0] = len(pkt)
                if len(pkt) > 0:
                    copy_n = min(len(pkt), shard_len - 1)
                    rx_block[row, 1 : 1 + copy_n] = np.frombuffer(pkt[:copy_n], dtype=np.uint8)
            else:
                p_idx = idx - k_data
                sub_mat[row] = cauchy[p_idx]
                copy_n = min(len(pkt), shard_len)
                rx_block[row, :copy_n] = np.frombuffer(pkt[:copy_n], dtype=np.uint8)

        inv_mat = _gf_invert_matrix(sub_mat)
        recovered_block = _gf_mat_mul_bytes(inv_mat, rx_block)

        recovered_count = 0
        for idx in missing_data:
            orig_len = int(recovered_block[idx, 0])
            if orig_len <= shard_len - 1:
                out[idx] = recovered_block[idx, 1 : 1 + orig_len].tobytes()
                recovered_count += 1
        return out, recovered_count
