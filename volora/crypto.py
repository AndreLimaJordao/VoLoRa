"""OTA packet encryption (RFC 8439 ChaCha20).

Design goals for VoLoRa over 915 MHz LoRa:
- **Zero payload overhead** (0 extra bytes): LoRa airtime is precious and SX1262
  hardware CRC-16 already checks bit integrity over the air.
- **Per-packet unique nonce**: derived deterministically from the cleartext 8-byte
  OTA header `(session_id, frame_id, pkt_idx, pkt_type, codec_profile, sub_header)`
  so packet loss or reordering never desynchronizes the cipher!
- **Zero external dependencies**: pure-Python RFC 8439 ChaCha20 + SHA-256 key derivation.
- **Opt-in**: signaled via `PacketFlags.CRYPTO` in the OTA header.
"""

from __future__ import annotations

import hashlib
import struct

from .protocol import OTAPacket, PacketFlags

_CHACHA_CONSTANTS = (0x61707865, 0x3320646E, 0x79622D32, 0x6B206574)


def _rotl32(v: int, c: int) -> int:
    return ((v << c) & 0xFFFFFFFF) | (v >> (32 - c))


def _chacha20_block(key32: bytes, counter: int, nonce12: bytes) -> bytes:
    """Compute one 64-byte RFC 8439 ChaCha20 keystream block."""
    k = struct.unpack("<8I", key32)
    n = struct.unpack("<3I", nonce12)
    state = [
        _CHACHA_CONSTANTS[0],
        _CHACHA_CONSTANTS[1],
        _CHACHA_CONSTANTS[2],
        _CHACHA_CONSTANTS[3],
        k[0], k[1], k[2], k[3],
        k[4], k[5], k[6], k[7],
        counter & 0xFFFFFFFF,
        n[0], n[1], n[2],
    ]
    w = list(state)

    for _ in range(10):
        # Column rounds
        for a, b, c, d in ((0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15)):
            w[a] = (w[a] + w[b]) & 0xFFFFFFFF; w[d] = _rotl32(w[d] ^ w[a], 16)
            w[c] = (w[c] + w[d]) & 0xFFFFFFFF; w[b] = _rotl32(w[b] ^ w[c], 12)
            w[a] = (w[a] + w[b]) & 0xFFFFFFFF; w[d] = _rotl32(w[d] ^ w[a], 8)
            w[c] = (w[c] + w[d]) & 0xFFFFFFFF; w[b] = _rotl32(w[b] ^ w[c], 7)
        # Diagonal rounds
        for a, b, c, d in ((0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14)):
            w[a] = (w[a] + w[b]) & 0xFFFFFFFF; w[d] = _rotl32(w[d] ^ w[a], 16)
            w[c] = (w[c] + w[d]) & 0xFFFFFFFF; w[b] = _rotl32(w[b] ^ w[c], 12)
            w[a] = (w[a] + w[b]) & 0xFFFFFFFF; w[d] = _rotl32(w[d] ^ w[a], 8)
            w[c] = (w[c] + w[d]) & 0xFFFFFFFF; w[b] = _rotl32(w[b] ^ w[c], 7)

    out = [(w[i] + state[i]) & 0xFFFFFFFF for i in range(16)]
    return struct.pack("<16I", *out)


def chacha20_xor(key32: bytes, nonce12: bytes, data: bytes, counter: int = 1) -> bytes:
    """XOR `data` with the RFC 8439 ChaCha20 keystream."""
    if not data:
        return b""
    out = bytearray(len(data))
    mv = memoryview(data)
    offset = 0
    blk_ctr = counter
    n = len(data)
    while offset < n:
        ks = _chacha20_block(key32, blk_ctr, nonce12)
        chunk_len = min(64, n - offset)
        for i in range(chunk_len):
            out[offset + i] = mv[offset + i] ^ ks[i]
        offset += chunk_len
        blk_ctr = (blk_ctr + 1) & 0xFFFFFFFF
    return bytes(out)


class PacketCipher:
    """Stateless per-packet ChaCha20 cipher for VoLoRa OTA packets."""

    def __init__(self, passphrase: str | bytes) -> None:
        raw = passphrase.encode("utf-8") if isinstance(passphrase, str) else bytes(passphrase)
        if not raw:
            raise ValueError("Crypto passphrase must not be empty")
        self.key32: bytes = hashlib.sha256(b"VoLoRa-ChaCha20-v1:" + raw).digest()

    @staticmethod
    def packet_nonce(pkt: OTAPacket) -> bytes:
        """Build a 12-byte per-packet nonce from cleartext OTA header fields."""
        return struct.pack(
            "<BBBBBBH4s",
            int(pkt.pkt_type) & 0xFF,
            pkt.session_id & 0xFF,
            pkt.frame_id & 0xFF,
            pkt.pkt_idx & 0xFF,
            ((pkt.k_data & 0x0F) << 4) | (pkt.m_parity & 0x0F),
            pkt.codec_profile & 0xFF,
            pkt.sub_header & 0xFFFF,
            b"VLRA",
        )

    def encrypt_packet(self, pkt: OTAPacket) -> OTAPacket:
        """Return a new OTAPacket with encrypted payload and `PacketFlags.CRYPTO` set."""
        if not pkt.payload:
            return pkt
        nonce = self.packet_nonce(pkt)
        enc_payload = chacha20_xor(self.key32, nonce, pkt.payload)
        return OTAPacket(
            pkt_type=pkt.pkt_type,
            session_id=pkt.session_id,
            frame_id=pkt.frame_id,
            pkt_idx=pkt.pkt_idx,
            k_data=pkt.k_data,
            m_parity=pkt.m_parity,
            codec_profile=pkt.codec_profile,
            sub_header=pkt.sub_header,
            payload=enc_payload,
            flags=pkt.flags | PacketFlags.CRYPTO,
            version=pkt.version,
        )

    def decrypt_packet(self, pkt: OTAPacket) -> OTAPacket:
        """Decrypt an OTAPacket if `PacketFlags.CRYPTO` is set; pass through otherwise."""
        if not (pkt.flags & PacketFlags.CRYPTO) or not pkt.payload:
            return pkt
        nonce = self.packet_nonce(pkt)
        dec_payload = chacha20_xor(self.key32, nonce, pkt.payload)
        return OTAPacket(
            pkt_type=pkt.pkt_type,
            session_id=pkt.session_id,
            frame_id=pkt.frame_id,
            pkt_idx=pkt.pkt_idx,
            k_data=pkt.k_data,
            m_parity=pkt.m_parity,
            codec_profile=pkt.codec_profile,
            sub_header=pkt.sub_header,
            payload=dec_payload,
            flags=pkt.flags & ~PacketFlags.CRYPTO,
            version=pkt.version,
        )


def make_cipher(crypto_key: str | None) -> PacketCipher | None:
    """Convenience factory: returns a PacketCipher if a non-empty key is given, else None."""
    if crypto_key is None or not str(crypto_key).strip():
        return None
    return PacketCipher(str(crypto_key))


def pack_ota(pkt: OTAPacket, cipher: PacketCipher | None = None) -> bytes:
    """Pack an OTAPacket, encrypting payload first when `cipher` is provided."""
    if cipher is not None:
        pkt = cipher.encrypt_packet(pkt)
    return pkt.pack()


def unpack_ota(raw: bytes, cipher: PacketCipher | None = None) -> tuple[OTAPacket, bool]:
    """Unpack an OTAPacket and decrypt if encrypted.

    Returns `(packet, crypto_missing)` where `crypto_missing=True` means the packet
    arrived with `PacketFlags.CRYPTO` set but no cipher key was configured on RX.
    """
    pkt = OTAPacket.unpack(raw)
    if pkt.flags & PacketFlags.CRYPTO:
        if cipher is None:
            return pkt, True
        return cipher.decrypt_packet(pkt), False
    return pkt, False
