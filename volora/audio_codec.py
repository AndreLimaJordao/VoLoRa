"""Low-Bitrate Sparse-DCT Voice CODEC (~2.0-4.8 kbps) for VoLoRa-AV (Video + Audio).

Designed to multiplex intelligible 8 kHz voice inside a single LoRa `DATA_AUDIO` packet
(<= 244 bytes) per video frame:

- Sample rate: 8000 Hz mono float32 in [-1.0, +1.0]
- Block size: 200 samples (25 ms) with Hann-windowed 50% overlap-add or non-overlapping
  voiced DCT sparse peaks (voice band 120-3400 Hz -> bins 3..85).
- Each 25 ms voice block encodes:
    * 1-byte peak gain (log-quantized RMS/max)
    * K sparse (bin_idx: uint8, sign_mag: int8) spectral atoms (K=4..8 -> ~2.6-4.8 kbps!)
- Silence suppression: quiet blocks encode as 1 byte (`0x00`), saving LoRa airtime.
- Optional live microphone capture and speaker playback via `sounddevice`.
"""

from __future__ import annotations

import math
import queue
import struct
import threading
import numpy as np
from scipy.fft import dct, idct

AUDIO_SAMPLE_RATE = 8000
AUDIO_BLOCK_SAMPLES = 200   # 25 ms per block at 8 kHz
_VOICE_BIN_LO = 3           # ~60 Hz
_VOICE_BIN_HI = 85          # ~3400 Hz (telephone voice band)
_SILENCE_RMS = 0.006


def encode_audio_chunk(
    pcm: np.ndarray,
    max_bytes: int = 120,
    atoms_per_block: int = 5,
) -> bytes:
    """Encode a 1D float32 PCM chunk (8 kHz mono, [-1..1]) into a compact LoRa audio packet.

    Packet layout:
      [num_blocks: uint8 | atoms_k: uint8]
      For each 25 ms block:
        if silent: [gain_q=0 (1 byte)]
        else:      [gain_q (1..255)] + atoms_k * [bin_idx: uint8, qval: int8]
    """
    samples = np.asarray(pcm, dtype=np.float32).ravel()
    n_blocks = min(15, len(samples) // AUDIO_BLOCK_SAMPLES)
    if n_blocks <= 0:
        return b"\x00\x00"

    # Adapt atoms_k so the chunk strictly fits inside max_bytes
    max_atoms_budget = max(2, (max_bytes - 2 - n_blocks) // max(1, 2 * n_blocks))
    k = max(2, min(int(atoms_per_block), max_atoms_budget, 12))

    out = bytearray(struct.pack("<BB", n_blocks, k))
    for i in range(n_blocks):
        blk = samples[i * AUDIO_BLOCK_SAMPLES : (i + 1) * AUDIO_BLOCK_SAMPLES]
        rms = float(np.sqrt(np.mean(blk * blk)))
        if rms < _SILENCE_RMS:
            out.append(0)
            continue

        spec = dct(blk, type=2, norm="ortho")
        band = spec[_VOICE_BIN_LO:_VOICE_BIN_HI]
        peak = float(np.max(np.abs(band)))
        if peak < 1e-5:
            out.append(0)
            continue

        # Log-companded 8-bit gain (1..255) covering 50 dB dynamic range
        gain_norm = min(1.0, max(0.0, (math.log10(peak + 1e-4) + 3.0) / 4.2))
        gain_q = max(1, min(255, int(round(gain_norm * 255.0))))
        gain_rec = (10.0 ** ((gain_q / 255.0) * 4.2 - 3.0)) - 1e-4
        gain_rec = max(1e-4, gain_rec)

        out.append(gain_q)
        top_idx = np.argpartition(np.abs(band), -k)[-k:]
        for idx in top_idx:
            val = float(band[idx]) / gain_rec
            qval = int(np.clip(round(val * 127.0), -127, 127))
            out.append((_VOICE_BIN_LO + int(idx)) & 0xFF)
            out.append(qval & 0xFF)

    return bytes(out[:max_bytes])


def decode_audio_chunk(payload: bytes) -> np.ndarray:
    """Decode a LoRa `DATA_AUDIO` packet back into 8 kHz mono float32 PCM."""
    if len(payload) < 2:
        return np.zeros(AUDIO_BLOCK_SAMPLES, dtype=np.float32)

    n_blocks, k = struct.unpack_from("<BB", payload, 0)
    if n_blocks == 0 or k == 0:
        return np.zeros(AUDIO_BLOCK_SAMPLES, dtype=np.float32)

    out = np.zeros(n_blocks * AUDIO_BLOCK_SAMPLES, dtype=np.float32)
    off = 2
    for i in range(n_blocks):
        if off >= len(payload):
            break
        gain_q = payload[off]
        off += 1
        if gain_q == 0:
            continue  # Silence block

        gain_rec = max(1e-4, (10.0 ** ((gain_q / 255.0) * 4.2 - 3.0)) - 1e-4)
        spec = np.zeros(AUDIO_BLOCK_SAMPLES, dtype=np.float32)
        for _ in range(k):
            if off + 2 > len(payload):
                break
            b_idx = payload[off]
            qval_u = payload[off + 1]
            qval = qval_u - 256 if qval_u >= 128 else qval_u
            off += 2
            if b_idx < AUDIO_BLOCK_SAMPLES:
                spec[b_idx] = (qval / 127.0) * gain_rec

        blk = idct(spec, type=2, norm="ortho").astype(np.float32)
        out[i * AUDIO_BLOCK_SAMPLES : (i + 1) * AUDIO_BLOCK_SAMPLES] = np.clip(blk, -1.0, 1.0)

    return out


def generate_synthetic_voice_chunk(frame_idx: int, duration_s: float = 0.20) -> np.ndarray:
    """Generate a harmonic speech-like formant test signal for dry-run & bench testing."""
    n = max(AUDIO_BLOCK_SAMPLES, int(round(duration_s * AUDIO_SAMPLE_RATE)))
    t = (np.arange(n, dtype=np.float32) + frame_idx * n) / float(AUDIO_SAMPLE_RATE)
    f0 = 155.0 + 35.0 * np.sin(2.0 * math.pi * 1.4 * t)
    env = 0.35 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 3.2 * t))
    sig = env * (
        0.6 * np.sin(2.0 * math.pi * f0 * t)
        + 0.3 * np.sin(2.0 * math.pi * 2.0 * f0 * t)
        + 0.15 * np.sin(2.0 * math.pi * 3.0 * f0 * t)
    )
    return sig.astype(np.float32)


class LiveAudioIO:
    """Optional live microphone capture / speaker playback via `sounddevice` (graceful no-op fallback)."""

    def __init__(self, mode: str = "rx", sample_rate: int = AUDIO_SAMPLE_RATE) -> None:
        self.mode = mode
        self.sample_rate = sample_rate
        self.available = False
        self._stream = None
        self._q: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)
        self._buf = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()
        self._start()

    def _start(self) -> None:
        try:
            import sounddevice as sd  # type: ignore
        except ImportError:
            return
        try:
            if self.mode == "tx":
                def _in_cb(indata, _frames, _time, _status):
                    chunk = indata[:, 0].astype(np.float32, copy=True)
                    try:
                        self._q.put_nowait(chunk)
                    except queue.Full:
                        try:
                            self._q.get_nowait()
                            self._q.put_nowait(chunk)
                        except queue.Empty:
                            pass
                self._stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="float32",
                    blocksize=AUDIO_BLOCK_SAMPLES,
                    callback=_in_cb,
                )
            else:
                def _out_cb(outdata, frames, _time, _status):
                    with self._lock:
                        if len(self._buf) >= frames:
                            outdata[:, 0] = self._buf[:frames]
                            self._buf = self._buf[frames:]
                        elif len(self._buf) > 0:
                            n = len(self._buf)
                            outdata[:n, 0] = self._buf
                            outdata[n:, 0] = 0.0
                            self._buf = np.zeros(0, dtype=np.float32)
                        else:
                            outdata[:, 0] = 0.0
                self._stream = sd.OutputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="float32",
                    blocksize=AUDIO_BLOCK_SAMPLES,
                    callback=_out_cb,
                )
            self._stream.start()
            self.available = True
        except Exception:
            self._stream = None
            self.available = False

    def read_chunk(self, target_samples: int) -> np.ndarray | None:
        if not self.available:
            return None
        chunks: list[np.ndarray] = []
        total = 0
        while total < target_samples:
            try:
                c = self._q.get_nowait()
                chunks.append(c)
                total += len(c)
            except queue.Empty:
                break
        if not chunks:
            return None
        pcm = np.concatenate(chunks)
        return pcm[-target_samples:] if len(pcm) > target_samples else pcm

    def play_chunk(self, pcm: np.ndarray) -> None:
        if not self.available or len(pcm) == 0:
            return
        with self._lock:
            self._buf = np.concatenate([self._buf, pcm.astype(np.float32)])
            # Cap playback latency buffer to 0.8 s
            max_s = int(self.sample_rate * 0.8)
            if len(self._buf) > max_s:
                self._buf = self._buf[-max_s:]

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
