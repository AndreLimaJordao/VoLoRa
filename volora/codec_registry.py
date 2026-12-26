"""Centralized CODEC registry and factory for VoLoRa.

Provides a single source of truth for:
- Canonical ordered list of all 6 video CODEC modes (`dct`, `dct_uep`, `klt`,
  `wavelet`, `compact`, `neural`) plus the `av` alias (`compact` + audio).
- Encoder creation with shared options (`width`, `height`, `enable_chroma`,
  `enable_roi`, `intra_refresh_tiles`).
- Lazy DecoderPool that auto-instantiates the matching decoder on demand
  from any incoming OTA `CodecProfile` byte.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .codec import CodecConfig, VoLoRaDecoder, VoLoRaEncoder, codec_profile_id
from .codec_dct_uep import (
    DCTUEPConfig,
    VoLoRaDCTUEPDecoder,
    VoLoRaDCTUEPEncoder,
    dct_uep_profile_id,
)
from .codec_klt_uep import (
    KLTUEPConfig,
    VoLoRaKLTUEPDecoder,
    VoLoRaKLTUEPEncoder,
    klt_uep_profile_id,
)
from .codec_neural_vq import (
    NeuralVQConfig,
    VoLoRaNeuralVQDecoder,
    VoLoRaNeuralVQEncoder,
    neural_vq_profile_id,
)
from .codec_wavelet import (
    VoLoRaWaveletDecoder,
    VoLoRaWaveletEncoder,
    WaveletCodecConfig,
    wavelet_profile_id,
)
from .codec_wavelet_compact import (
    VoLoRaWaveletCompactDecoder,
    VoLoRaWaveletCompactEncoder,
    WaveletCompactConfig,
    wavelet_compact_profile_id,
)
from .protocol import CodecProfile


@dataclass(frozen=True)
class CodecSpec:
    key: str
    label: str
    short_name: str
    profile_id: int
    is_uep: bool
    family: str


# Ordered list matching CodecProfile (0x01..0x07)
CODEC_SPECS: tuple[CodecSpec, ...] = (
    CodecSpec("dct", "VoLoRa-DCT (EEP)", "DCT-EEP", int(CodecProfile.DCT_EEP_YCBCR), False, "DCT"),
    CodecSpec("dct_uep", "VoLoRa-DCT-UEP", "DCT-UEP", int(CodecProfile.DCT_UEP), True, "DCT"),
    CodecSpec("klt", "VoLoRa-KLT-UEP (Switched)", "KLT-UEP", int(CodecProfile.KLT_UEP), True, "KLT"),
    CodecSpec("wavelet", "VoLoRa-Wavelet-UEP", "Wavelet-UEP", int(CodecProfile.WAVELET_UEP), True, "Wavelet"),
    CodecSpec("compact", "VoLoRa-Wavelet-Compact", "Wavelet-Compact", int(CodecProfile.WAVELET_COMPACT), True, "Wavelet"),
    CodecSpec("neural", "VoLoRa-Neural-VQ (RVQ-3)", "Neural-RVQ3", int(CodecProfile.NEURAL_RVQ), True, "Neural"),
)

CODEC_KEYS: tuple[str, ...] = tuple(s.key for s in CODEC_SPECS)
CODEC_CLI_CHOICES: tuple[str, ...] = CODEC_KEYS + ("av",)
SPEC_BY_KEY: dict[str, CodecSpec] = {s.key: s for s in CODEC_SPECS}
SPEC_BY_PROFILE: dict[int, CodecSpec] = {
    int(CodecProfile.DCT_EEP_YCBCR): SPEC_BY_KEY["dct"],
    int(CodecProfile.DCT_EEP_GRAY): SPEC_BY_KEY["dct"],
    int(CodecProfile.DCT_UEP): SPEC_BY_KEY["dct_uep"],
    int(CodecProfile.KLT_UEP): SPEC_BY_KEY["klt"],
    int(CodecProfile.WAVELET_UEP): SPEC_BY_KEY["wavelet"],
    int(CodecProfile.WAVELET_COMPACT): SPEC_BY_KEY["compact"],
    int(CodecProfile.NEURAL_RVQ): SPEC_BY_KEY["neural"],
}


def resolve_codec_and_audio(codec: str, enable_audio: bool = False) -> tuple[str, bool]:
    """Normalize `--codec av` alias into `('compact', True)` while preserving explicit `--audio`."""
    if codec == "av":
        return "compact", True
    if codec not in SPEC_BY_KEY:
        raise ValueError(f"Unknown codec '{codec}'. Valid choices: {CODEC_CLI_CHOICES}")
    return codec, bool(enable_audio)


def create_encoder(
    codec: str,
    width: int,
    height: int,
    enable_chroma: bool = True,
    enable_roi: bool = False,
    intra_refresh_tiles: int = 6,
) -> tuple[Any, int, bool]:
    """Instantiate the requested encoder and return `(encoder, codec_profile_id, is_uep)`."""

    base_codec, _ = resolve_codec_and_audio(codec)
    if base_codec == "dct":
        cfg = CodecConfig(
            width=width,
            height=height,
            intra_refresh_tiles=intra_refresh_tiles,
            enable_chroma=enable_chroma,
            enable_roi=enable_roi,
        )
        return VoLoRaEncoder(cfg), codec_profile_id(cfg), False
    if base_codec == "dct_uep":
        cfg = DCTUEPConfig(
            width=width,
            height=height,
            intra_refresh_tiles=intra_refresh_tiles,
            enable_chroma=enable_chroma,
            enable_roi=enable_roi,
        )
        return VoLoRaDCTUEPEncoder(cfg), dct_uep_profile_id(), True
    if base_codec == "klt":
        cfg = KLTUEPConfig(
            width=width,
            height=height,
            intra_refresh_tiles=intra_refresh_tiles,
            enable_chroma=enable_chroma,
            enable_roi=enable_roi,
        )
        return VoLoRaKLTUEPEncoder(cfg), klt_uep_profile_id(), True
    if base_codec == "wavelet":
        cfg = WaveletCodecConfig(
            width=width,
            height=height,
            intra_refresh_tiles=intra_refresh_tiles,
            enable_chroma=enable_chroma,
            enable_roi=enable_roi,
        )
        return VoLoRaWaveletEncoder(cfg), wavelet_profile_id(), True
    if base_codec == "compact":
        cfg = WaveletCompactConfig(
            width=width,
            height=height,
            intra_refresh_tiles=intra_refresh_tiles,
            enable_chroma=enable_chroma,
            enable_roi=enable_roi,
        )
        return VoLoRaWaveletCompactEncoder(cfg), wavelet_compact_profile_id(), True
    if base_codec == "neural":
        cfg = NeuralVQConfig(
            width=width,
            height=height,
            intra_refresh_tiles=intra_refresh_tiles,
            enable_chroma=enable_chroma,
            enable_roi=enable_roi,
        )
        return VoLoRaNeuralVQEncoder(cfg), neural_vq_profile_id(), True
    raise ValueError(f"Unsupported codec: {codec}")


class DecoderPool:
    """Lazy pool of VoLoRa decoders indexed by OTA `CodecProfile`."""

    def __init__(self, width: int, height: int, enable_deblock: bool = True) -> None:
        self.width = width
        self.height = height
        self.enable_deblock = enable_deblock
        self._decoders: dict[str, Any] = {}

    def _get(self, key: str) -> Any:
        dec = self._decoders.get(key)
        if dec is not None:
            return dec
        if key == "dct":
            dec = VoLoRaDecoder(width=self.width, height=self.height, enable_deblock=self.enable_deblock)
        elif key == "dct_uep":
            dec = VoLoRaDCTUEPDecoder(width=self.width, height=self.height, enable_deblock=self.enable_deblock)
        elif key == "klt":
            dec = VoLoRaKLTUEPDecoder(width=self.width, height=self.height, enable_deblock=self.enable_deblock)
        elif key == "wavelet":
            dec = VoLoRaWaveletDecoder(width=self.width, height=self.height)
        elif key == "compact":
            dec = VoLoRaWaveletCompactDecoder(width=self.width, height=self.height, enable_deblock=self.enable_deblock)
        elif key == "neural":
            dec = VoLoRaNeuralVQDecoder(width=self.width, height=self.height, enable_deblock=self.enable_deblock)
        else:
            dec = VoLoRaWaveletCompactDecoder(width=self.width, height=self.height, enable_deblock=self.enable_deblock)
        self._decoders[key] = dec
        return dec

    def decode(
        self,
        codec_profile: int,
        base_packets: list[bytes],
        enh_packets: list[bytes],
    ) -> tuple[np.ndarray, str, bool]:
        """Decode packets using the decoder matching `codec_profile`.

        Returns `(rgb_frame, display_name, is_uep)`.
        """
        
        spec = SPEC_BY_PROFILE.get(int(codec_profile), SPEC_BY_KEY["compact"])
        dec = self._get(spec.key)
        if spec.is_uep:
            rgb = dec.decode_frame_packets(base_packets, enh_packets)
        else:
            rgb = dec.decode_frame_packets(base_packets)
        return rgb, spec.short_name, spec.is_uep
