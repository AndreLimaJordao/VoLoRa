"""VoLoRa binary protocol: OTA (Over-the-Air) 8-byte header + COBS Serial framing.

OTA packet layout (max 255 bytes for SX1262 hardware buffer):
    Byte 0:   [version:2 | pkt_type:3 | flags:3]
    Byte 1:   session_id (uint8)
    Byte 2:   frame_id   (uint8, wraps 0..255)
    Byte 3:   pkt_idx    (uint8, 0..K-1 data, K..K+M-1 FEC parity)
    Byte 4:   [k_data:4  | m_parity:4]  (supports up to 15 data + 15 parity pkts/group)
    Byte 5:   codec_profile (uint8: e.g. 0x01=Classic-DCT, 0x02=Neural-VQ)
    Byte 6-7: sub_header (uint16 LE: e.g. tile count / fec_group_id / quality)
    Bytes 8..N: payload (up to 247 bytes; SX1262 HW CRC protects the whole OTA packet)

USB-CDC Serial frame layout:
    COBS_ENCODE( [cmd:1 | seq:1 | length:2 LE | payload:N | crc16_ccitt:2 LE] ) + b'\\x00'
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum, IntFlag

OTA_MAX_BYTES = 255
OTA_HEADER_FMT = "<BBBBBBH"
OTA_HEADER_SIZE = struct.calcsize(OTA_HEADER_FMT)  # 8 bytes
OTA_MAX_PAYLOAD = OTA_MAX_BYTES - OTA_HEADER_SIZE  # 247 bytes
PROTO_VERSION = 1


class PacketType(IntEnum):
    DATA_BASE = 0      # Essential video layer (Intra-refresh / base quality)
    DATA_ENH = 1       # Enhancement video layer (best-effort detail)
    FEC_PARITY = 2     # Systematic Reed-Solomon parity packet
    CTRL_FB = 3        # Receiver -> Transmitter TDD telemetry & NACK bitmap
    CTRL_RECONFIG = 4  # Synchronized PHY / Codec reconfiguration
    BEACON = 5         # Peer discovery / clock sync
    DATA_AUDIO = 6     # Ultra-low-bitrate voice packet (VoLoRa-AV mode)


class PacketFlags(IntFlag):
    NONE = 0
    FB_REQ = 1 << 0    # End-of-burst: TX will open an RX window for CTRL_FB
    KEY_SYNC = 1 << 1  # Marks start of frame or sync point
    CRYPTO = 1 << 2    # Payload encrypted (RFC 8439 ChaCha20 stream cipher, 0-byte overhead)


class CodecProfile(IntEnum):
    """Ordered OTA codec profile identifiers, grouped by transform family.

    0x01..0x03 : DCT family   (EEP YCbCr, EEP Gray, UEP)
    0x04       : KLT family   (Switched 8-class KLT-UEP)
    0x05..0x06 : Wavelet      (CDF 5/3 UEP, CDF 5/3 Compact)
    0x07       : Neural / VQ  (3-stage Residual Vector Quantization)

    Note: Audio (`PacketType.DATA_AUDIO = 6`) is orthogonal and works with
    ANY video CodecProfile above.
    """

    # --- DCT family ---
    DCT_EEP_YCBCR = 0x01
    DCT_EEP_GRAY = 0x02
    DCT_UEP = 0x03

    # --- KLT family ---
    KLT_UEP = 0x04

    # --- Wavelet family ---
    WAVELET_UEP = 0x05
    WAVELET_COMPACT = 0x06

    # --- Neural / Learned VQ family ---
    NEURAL_RVQ = 0x07

    # Backward-compatible aliases
    CLASSIC_DCT_YCBCR = 0x01
    CLASSIC_DCT_GRAY = 0x02
    DCT_UEP_YCBCR = 0x03
    KLT_UEP_YCBCR = 0x04
    WAVELET_UEP_YCBCR = 0x05
    WAVELET_COMPACT_YCBCR = 0x06
    AV_WAVELET_COMPACT = 0x06
    NEURAL_LATENT_VQ = 0x07


@dataclass(slots=True)
class OTAPacket:
    pkt_type: PacketType
    session_id: int
    frame_id: int
    pkt_idx: int
    k_data: int
    m_parity: int
    codec_profile: int
    sub_header: int
    payload: bytes
    flags: PacketFlags = PacketFlags.NONE
    version: int = PROTO_VERSION

    def pack(self) -> bytes:
        if len(self.payload) > OTA_MAX_PAYLOAD:
            raise ValueError(
                f"OTA payload too large: {len(self.payload)} > {OTA_MAX_PAYLOAD}"
            )
        if not (0 <= self.k_data <= 15 and 0 <= self.m_parity <= 15):
            raise ValueError("k_data and m_parity must fit in 4 bits (0..15)")
        b0 = (
            ((self.version & 0x03) << 6)
            | ((int(self.pkt_type) & 0x07) << 3)
            | (int(self.flags) & 0x07)
        )
        km = ((self.k_data & 0x0F) << 4) | (self.m_parity & 0x0F)
        header = struct.pack(
            OTA_HEADER_FMT,
            b0,
            self.session_id & 0xFF,
            self.frame_id & 0xFF,
            self.pkt_idx & 0xFF,
            km,
            self.codec_profile & 0xFF,
            self.sub_header & 0xFFFF,
        )
        return header + self.payload

    @classmethod
    def unpack(cls, raw: bytes) -> "OTAPacket":
        if len(raw) < OTA_HEADER_SIZE:
            raise ValueError(f"OTA packet too short: {len(raw)} bytes")
        b0, sid, fid, pidx, km, cprof, sub = struct.unpack_from(OTA_HEADER_FMT, raw, 0)
        version = (b0 >> 6) & 0x03
        pkt_type = PacketType((b0 >> 3) & 0x07)
        flags = PacketFlags(b0 & 0x07)
        k_data = (km >> 4) & 0x0F
        m_parity = km & 0x0F
        return cls(
            pkt_type=pkt_type,
            session_id=sid,
            frame_id=fid,
            pkt_idx=pidx,
            k_data=k_data,
            m_parity=m_parity,
            codec_profile=cprof,
            sub_header=sub,
            payload=raw[OTA_HEADER_SIZE:],
            flags=flags,
            version=version,
        )


@dataclass(slots=True)
class FeedbackPayload:
    """Compact Receiver -> Transmitter feedback sent inside CTRL_FB TDD window."""

    last_frame_id: int
    rssi_dbm: int          # int8 (-128..+127)
    snr_x4: int            # int8 (SNR in 0.25 dB steps, matches SX1262 register!)
    loss_pct: int          # uint8 (0..100)
    fec_recovered: int     # uint8 (packets recovered by FEC in last window)
    suggested_phy: int     # uint8 (suggested PHY profile index)
    rx_goodput_bps: int    # uint32 LE

    _FMT = "<BbbBBBI"

    def pack(self) -> bytes:
        return struct.pack(
            self._FMT,
            self.last_frame_id & 0xFF,
            max(-128, min(127, int(self.rssi_dbm))),
            max(-128, min(127, int(self.snr_x4))),
            max(0, min(100, int(self.loss_pct))),
            max(0, min(255, int(self.fec_recovered))),
            self.suggested_phy & 0xFF,
            max(0, int(self.rx_goodput_bps)),
        )

    @classmethod
    def unpack(cls, raw: bytes) -> "FeedbackPayload":
        lf, rssi, snr4, loss, rec, sphy, gp = struct.unpack(cls._FMT, raw)
        return cls(lf, rssi, snr4, loss, rec, sphy, gp)


@dataclass(slots=True)
class ReconfigPayload:
    """Synchronized PHY profile switch command sent inside CTRL_RECONFIG."""

    reconfig_seq: int      # uint8 monotonic sequence number
    target_phy_id: int     # uint8 PHYProfile.profile_id
    apply_delay_ms: int    # uint16 LE grace delay before switching radio

    _FMT = "<BBH"

    def pack(self) -> bytes:
        return struct.pack(
            self._FMT,
            self.reconfig_seq & 0xFF,
            self.target_phy_id & 0xFF,
            max(0, min(65535, int(self.apply_delay_ms))),
        )

    @classmethod
    def unpack(cls, raw: bytes) -> "ReconfigPayload":
        rseq, pid, delay = struct.unpack(cls._FMT, raw[:4])
        return cls(rseq, pid, delay)


# ---------------------------------------------------------------------------
# Host <-> Heltec ESP32-S3 Serial Framing (COBS + CRC-16/CCITT)
# Ready for Phase 2 USB-CDC firmware integration.
# ---------------------------------------------------------------------------

class SerialCmd(IntEnum):
    CMD_SET_PHY = 0x01
    CMD_TX_PKT = 0x02
    CMD_SET_MODE = 0x03
    CMD_PING = 0x04
    EVT_RX_PKT = 0x81
    EVT_TX_DONE = 0x82
    EVT_TELEMETRY = 0x83
    EVT_PONG = 0x84


def _build_crc16_ccitt_table() -> tuple[int, ...]:
    tbl: list[int] = []
    for i in range(256):
        crc = i << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
        tbl.append(crc)
    return tuple(tbl)


_CRC16_TABLE = _build_crc16_ccitt_table()


def crc16_ccitt(data: bytes, init: int = 0xFFFF) -> int:
    crc = init
    tbl = _CRC16_TABLE
    for byte in data:
        crc = ((crc << 8) ^ tbl[((crc >> 8) ^ byte) & 0xFF]) & 0xFFFF
    return crc


def cobs_encode(data: bytes) -> bytes:
    """Consistent Overhead Byte Stuffing (output contains no 0x00 bytes)."""
    out = bytearray()
    code_idx = 0
    out.append(0)
    code = 1
    for b in data:
        if b == 0:
            out[code_idx] = code
            code_idx = len(out)
            out.append(0)
            code = 1
        else:
            out.append(b)
            code += 1
            if code == 0xFF:
                out[code_idx] = code
                code_idx = len(out)
                out.append(0)
                code = 1
    out[code_idx] = code
    return bytes(out)


def cobs_decode(encoded: bytes) -> bytes:
    """Decode COBS frame (without trailing 0x00 delimiter)."""
    out = bytearray()
    idx = 0
    n = len(encoded)
    while idx < n:
        code = encoded[idx]
        if code == 0:
            raise ValueError("Unexpected 0x00 inside COBS frame")
        idx += 1
        end = idx + code - 1
        if end > n:
            raise ValueError("Truncated COBS frame")
        out.extend(encoded[idx:end])
        idx = end
        if code < 0xFF and idx < n:
            out.append(0)
    return bytes(out)


def pack_serial_frame(cmd: SerialCmd, seq: int, payload: bytes) -> bytes:
    body = struct.pack("<BBH", int(cmd), seq & 0xFF, len(payload)) + payload
    crc = crc16_ccitt(body)
    frame = body + struct.pack("<H", crc)
    return cobs_encode(frame) + b"\x00"


def unpack_serial_frame(raw_without_delim: bytes) -> tuple[SerialCmd, int, bytes]:
    decoded = cobs_decode(raw_without_delim)
    if len(decoded) < 6:
        raise ValueError("Serial frame too short")
    body, rx_crc = decoded[:-2], struct.unpack_from("<H", decoded, len(decoded) - 2)[0]
    calc_crc = crc16_ccitt(body)
    if rx_crc != calc_crc:
        raise ValueError(f"Serial CRC mismatch: rx=0x{rx_crc:04X} calc=0x{calc_crc:04X}")
    cmd, seq, length = struct.unpack_from("<BBH", body, 0)
    payload = body[4:]
    if len(payload) != length:
        raise ValueError(f"Serial length mismatch: hdr={length} actual={len(payload)}")
    return SerialCmd(cmd), seq, payload
