"""Unit tests for VoLoRa protocol, SX1262 PHY, Cauchy RS-FEC, and Tile CODEC."""

from __future__ import annotations

import struct
import sys
import threading
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from volora.codec import CodecConfig, VoLoRaDecoder, VoLoRaEncoder
from volora.codec_wavelet import (
    VoLoRaWaveletDecoder,
    VoLoRaWaveletEncoder,
    WaveletCodecConfig,
    dwt3_fwd_16x16,
    dwt3_inv_16x16,
)
from volora.codec_wavelet_compact import (
    VoLoRaWaveletCompactDecoder,
    VoLoRaWaveletCompactEncoder,
    WaveletCompactConfig,
)
from volora.fec import SystematicRSFEC
from volora.media import format_output_frame, normalize_input_frame, snap_dim_16
from volora.modem_serial import (
    FMT_EVT_PONG,
    FMT_EVT_TX_DONE,
    HeltecSerialLink,
)
from volora.phy import PROFILES
from volora.protocol import (
    FeedbackPayload,
    OTAPacket,
    PacketFlags,
    PacketType,
    SerialCmd,
    pack_serial_frame,
    unpack_serial_frame,
)
from volora.sources import generate_drone_scene
from volora.wavelet_ops import dwt3_base_fwd_16x16, dwt3_base_inv_16x16


def test_cobs_serial_framing() -> None:
    payloads = [b"", b"\x00", b"\x00\x00\x00", bytes(range(256)), b"VoLoRa\x00Test\xff\x00"]
    for seq, p in enumerate(payloads):
        raw = pack_serial_frame(SerialCmd.CMD_TX_PKT, seq, p)
        assert raw.endswith(b"\x00")
        assert b"\x00" not in raw[:-1]
        cmd, rx_seq, rx_p = unpack_serial_frame(raw[:-1])
        assert cmd == SerialCmd.CMD_TX_PKT
        assert rx_seq == seq
        assert rx_p == p
    print("[PASS] COBS + CRC-16 serial framing")


def test_ota_and_feedback_packets() -> None:
    fb = FeedbackPayload(17, -92, 22, 8, 3, 1, 34500)
    raw_fb = fb.pack()
    assert FeedbackPayload.unpack(raw_fb) == fb

    pkt = OTAPacket(
        pkt_type=PacketType.DATA_BASE,
        session_id=0x5A,
        frame_id=42,
        pkt_idx=3,
        k_data=8,
        m_parity=3,
        codec_profile=1,
        sub_header=0x1234,
        payload=b"hello_lora_video",
        flags=PacketFlags.FB_REQ | PacketFlags.KEY_SYNC,
    )
    packed = pkt.pack()
    assert len(packed) == 8 + len(pkt.payload)
    unpacked = OTAPacket.unpack(packed)
    assert unpacked == pkt
    print("[PASS] OTA 8-byte header & FeedbackPayload")


def test_cauchy_rs_fec() -> None:
    fec = SystematicRSFEC()
    rng = np.random.default_rng(7)
    data = [rng.integers(0, 256, size=int(l), dtype=np.uint8).tobytes() for l in [120, 240, 17, 246, 88, 201, 5, 199]]
    k = len(data)
    m = 3
    parity = fec.encode(data, m)
    assert len(parity) == m
    all_pkts = {i: data[i] for i in range(k)}
    for j in range(m):
        all_pkts[k + j] = parity[j]

    # Drop 3 arbitrary data packets (indices 0, 3, 6)
    rx = {idx: p for idx, p in all_pkts.items() if idx not in (0, 3, 6)}
    recovered, n_rec = fec.decode(k, m, rx)
    assert n_rec == 3
    assert recovered == data

    # Drop mix of 2 data + 1 parity (indices 1, 5, 9)
    rx2 = {idx: p for idx, p in all_pkts.items() if idx not in (1, 5, 9)}
    recovered2, n_rec2 = fec.decode(k, m, rx2)
    assert n_rec2 == 2
    assert recovered2 == data
    print("[PASS] Systematic Cauchy RS-FEC GF(2^8) variable-length recovery")


def test_sx1262_phy_toa() -> None:
    sf5 = PROFILES["P0_SF5_BW500"]
    sf7 = PROFILES["P2_SF7_BW500"]
    sf9 = PROFILES["P4_SF9_BW500"]
    toa5 = sf5.time_on_air_s(255) * 1000.0
    toa7 = sf7.time_on_air_s(255) * 1000.0
    toa9 = sf9.time_on_air_s(255) * 1000.0
    assert 30.0 < toa5 < 40.0, f"Unexpected SF5 ToA: {toa5:.2f} ms"
    assert 90.0 < toa7 < 120.0, f"Unexpected SF7 ToA: {toa7:.2f} ms"
    assert 300.0 < toa9 < 420.0, f"Unexpected SF9 ToA: {toa9:.2f} ms"
    print(f"[PASS] SX1262 ToA (255B @ BW500): SF5={toa5:.2f}ms, SF7={toa7:.2f}ms, SF9={toa9:.2f}ms")


def test_codec_exact_sync() -> None:
    """With 0% loss, Decoder's internal reference MUST match Encoder's bit-for-bit."""
    frames = generate_drone_scene(num_frames=6, width=160, height=112, fps=5.0)
    cfg = CodecConfig(width=160, height=112, qp_index=2, enable_deblock=False)
    enc = VoLoRaEncoder(cfg)
    dec = VoLoRaDecoder(width=160, height=112, enable_deblock=False)

    for f in frames:
        ef = enc.encode_frame(f, max_bytes_budget=900)
        dec_rgb = dec.decode_frame_packets(ef.packets)
        max_diff = int(np.max(np.abs(ef.local_recon_rgb.astype(int) - dec_rgb.astype(int))))
        assert max_diff == 0, f"Encoder/Decoder drift detected: max_diff={max_diff}"
    print("[PASS] VoLoRa-Classic Encoder/Decoder zero-drift bit-exact sync")


def test_cdf53_wavelet_invertibility() -> None:
    rng = np.random.default_rng(123)
    blk = rng.uniform(0.0, 255.0, size=(16, 16)).astype(np.float32)
    sub = dwt3_fwd_16x16(blk)
    recon = dwt3_inv_16x16(
        sub["ll3"], sub["hl3"], sub["lh3"], sub["hh3"],
        sub["hl2"], sub["lh2"], sub["hh2"],
        sub["hl1"], sub["lh1"], sub["hh1"],
    )
    max_err = float(np.max(np.abs(blk - recon)))
    assert max_err < 1e-4, f"CDF 5/3 inverse error too large: {max_err}"
    print(f"[PASS] 3-level 2D CDF 5/3 Wavelet exact invertibility (max_err={max_err:.2e})")


def test_wavelet_uep_sync_and_enh_drop_resilience() -> None:
    """Verify bit-exact Base+Enh sync (0% loss) AND zero Base drift under 100% ENH packet loss!"""
    frames = generate_drone_scene(num_frames=8, width=160, height=112, fps=5.0)
    cfg = WaveletCodecConfig(width=160, height=112, qp_index=2)
    enc = VoLoRaWaveletEncoder(cfg)
    dec_full = VoLoRaWaveletDecoder(width=160, height=112)
    dec_base_only = VoLoRaWaveletDecoder(width=160, height=112)

    nb_hits = 0
    for f in frames:
        ef = enc.encode_frame(f, base_budget_bytes=600, enh_budget_bytes=450)
        nb_hits += ef.spatial_nb_hits
        rgb_full = dec_full.decode_frame_packets(ef.base_packets, ef.enh_packets)
        max_diff = int(np.max(np.abs(ef.local_recon_rgb.astype(int) - rgb_full.astype(int))))
        assert max_diff == 0, f"Wavelet full sync drift: {max_diff}"

        # Simulate 100% ENHANCEMENT packet drop: BASE reference must STILL stay 100% synced!
        dec_base_only.decode_frame_packets(ef.base_packets, [])
        base_drift = float(np.max(np.abs(enc.ref_base_y - dec_base_only.ref_base_y)))
        assert base_drift < 1e-4, f"UEP Base-layer drift when ENH dropped: {base_drift}"

    assert nb_hits > 0, "Expected same-packet spatial neighbor prediction hits on Intra tiles"
    print(f"[PASS] VoLoRa-Wavelet UEP exact sync + 0-drift under 100% ENH drop (spatial nb hits={nb_hits})")


def test_max_packets_zero_drift_and_auto_resolution() -> None:
    """Verify max_packets cap causes zero drift AND decoders auto-resize from dim_byte."""
    frames = generate_drone_scene(num_frames=4, width=128, height=96, fps=5.0)

    # Classic DCT: huge budget capped to 2 packets, decoder initialized at wrong 160x112
    enc_dct = VoLoRaEncoder(CodecConfig(width=128, height=96, qp_index=0, enable_deblock=False))
    dec_dct = VoLoRaDecoder(width=160, height=112, enable_deblock=False)
    for f in frames:
        ef = enc_dct.encode_frame(f, max_bytes_budget=10_000, max_packets=2)
        assert len(ef.packets) <= 2
        rgb = dec_dct.decode_frame_packets(ef.packets)
        assert rgb.shape == (96, 128, 3)
        assert int(np.max(np.abs(ef.local_recon_rgb.astype(int) - rgb.astype(int)))) == 0

    # Wavelet UEP: huge budget capped to 2 base + 1 enh, decoder initialized at wrong 160x112
    enc_wav = VoLoRaWaveletEncoder(WaveletCodecConfig(width=128, height=96, qp_index=0))
    dec_wav = VoLoRaWaveletDecoder(width=160, height=112)
    for f in frames:
        ef = enc_wav.encode_frame(
            f,
            base_budget_bytes=10_000,
            enh_budget_bytes=10_000,
            max_base_packets=2,
            max_enh_packets=1,
        )
        assert len(ef.base_packets) <= 2 and len(ef.enh_packets) <= 1
        rgb = dec_wav.decode_frame_packets(ef.base_packets, ef.enh_packets)
        assert rgb.shape == (96, 128, 3)
        assert int(np.max(np.abs(ef.local_recon_rgb.astype(int) - rgb.astype(int)))) == 0

    # Oversized resolution must be rejected
    try:
        VoLoRaEncoder(CodecConfig(width=256, height=112))
        raise AssertionError("Expected ValueError for width=256 (tiles_x=16 > 15)")
    except ValueError:
        pass

    print("[PASS] max_packets zero-drift + decoder auto-resolution + dimension validation")


def test_serial_driver_robustness() -> None:
    """Verify HeltecSerialLink survives corrupt payloads, tracks TX errors, and reports disconnects."""
    class _MockStream:
        def __init__(self) -> None:
            self._rx = bytearray()
            self._tx_acc = bytearray()
            self._cond = threading.Condition()
            self.fail_reads = False
            self.closed = False

        def feed(self, data: bytes) -> None:
            with self._cond:
                self._rx.extend(data)
                self._cond.notify_all()

        def read(self, size: int = 256) -> bytes:
            with self._cond:
                if self.fail_reads:
                    raise OSError("Simulated USB-C disconnect")
                if not self._rx and not self.closed:
                    self._cond.wait(timeout=0.05)
                if self.fail_reads:
                    raise OSError("Simulated USB-C disconnect")
                out = bytes(self._rx[:size])
                del self._rx[:size]
                return out

        def write(self, data: bytes) -> int:
            for b in data:
                if b == 0:
                    if self._tx_acc:
                        cmd, seq, _pl = unpack_serial_frame(bytes(self._tx_acc))
                        self._tx_acc.clear()
                        if cmd == SerialCmd.CMD_PING:
                            pong = struct.pack(FMT_EVT_PONG, 1, 43, 1, 4, 1000)
                            self.feed(pack_serial_frame(SerialCmd.EVT_PONG, seq, pong))
                        elif cmd == SerialCmd.CMD_SET_MODE:
                            ack = struct.pack(FMT_EVT_TX_DONE, seq, 0, 4, 0, 0)
                            self.feed(pack_serial_frame(SerialCmd.EVT_TX_DONE, seq, ack))
                        elif cmd == SerialCmd.CMD_TX_PKT:
                            # Inject a truncated/corrupt EVT_TX_DONE first, then a real queue-drop ack (-120)
                            self.feed(pack_serial_frame(SerialCmd.EVT_TX_DONE, seq, b"\x01\x02"))
                            ack = struct.pack(FMT_EVT_TX_DONE, seq, -120, 0, 0, 0)
                            self.feed(pack_serial_frame(SerialCmd.EVT_TX_DONE, seq, ack))
                else:
                    self._tx_acc.append(b)
            return len(data)

        def flush(self) -> None:
            pass

        def close(self) -> None:
            with self._cond:
                self.closed = True
                self._cond.notify_all()

    stream = _MockStream()
    with HeltecSerialLink(stream=stream) as link:
        pong = link.ping(timeout_s=1.0)
        assert pong.hw_rev == 43 and pong.radio_ok
        link.set_mode(1, timeout_s=1.0)
        link.transmit_burst([b"\x01\x02\x03\x04"])
        assert link.serial_frame_errors >= 1
        assert link.tx_errors == 1 and link.tx_queue_drops == 1

        # Simulate USB disconnect -> reader loop exits and subsequent recv raises RuntimeError
        with stream._cond:
            stream.fail_reads = True
            stream._cond.notify_all()
        time.sleep(0.08)
        try:
            link.recv_ota_packet(timeout_s=0.1)
            raise AssertionError("Expected RuntimeError after USB disconnect")
        except RuntimeError:
            pass

    print("[PASS] HeltecSerialLink robustness (corrupt frames, tx_errors, set_mode, disconnect)")


def test_wavelet_compact_mode() -> None:
    """Verify VoLoRa-Wavelet-Compact matrix DWT equivalence, 0-drift sync, ENH drop resilience & auto-resize."""
    # 1. Exact equivalence between matrix Base DWT and lifting Base DWT
    rng = np.random.default_rng(99)
    blk = rng.uniform(0.0, 255.0, size=(16, 16)).astype(np.float32)
    sub = dwt3_fwd_16x16(blk)
    c3 = dwt3_base_fwd_16x16(blk)
    assert float(np.max(np.abs(c3[:2, :2] - sub["ll3"]))) < 1e-3
    assert float(np.max(np.abs(c3[:2, 2:] - sub["hl3"]))) < 1e-3
    assert float(np.max(np.abs(c3[2:, :2] - sub["lh3"]))) < 1e-3
    assert float(np.max(np.abs(c3[2:, 2:] - sub["hh3"]))) < 1e-3
    rec_lift = dwt3_inv_16x16(sub["ll3"], sub["hl3"], sub["lh3"], sub["hh3"])
    rec_mat = dwt3_base_inv_16x16(c3)
    assert float(np.max(np.abs(rec_lift - rec_mat))) < 1e-4

    # 2. Bit-exact sync (with zlib + GMC + chroma skip + deblock) AND 0-drift under 100% ENH drop
    from volora.sources import generate_fast_motion_scene

    frames = generate_fast_motion_scene(num_frames=8, width=128, height=96, fps=5.0)
    cfg = WaveletCompactConfig(width=128, height=96, qp_index=2, enable_zlib=True, enable_deblock=True)
    enc = VoLoRaWaveletCompactEncoder(cfg)
    dec_full = VoLoRaWaveletCompactDecoder(width=160, height=112, enable_deblock=True)  # tests auto-resize!
    dec_base_only = VoLoRaWaveletCompactDecoder(width=128, height=96, enable_deblock=True)

    for f in frames:
        ef = enc.encode_frame(
            f,
            base_budget_bytes=600,
            enh_budget_bytes=450,
            max_base_packets=4,
            max_enh_packets=3,
        )
        assert len(ef.base_packets) <= 4 and len(ef.enh_packets) <= 3
        rgb_full = dec_full.decode_frame_packets(ef.base_packets, ef.enh_packets)
        assert rgb_full.shape == (96, 128, 3)
        max_diff = int(np.max(np.abs(ef.local_recon_rgb.astype(int) - rgb_full.astype(int))))
        assert max_diff == 0, f"Wavelet-Compact sync drift: {max_diff}"

        dec_base_only.decode_frame_packets(ef.base_packets, [])
        base_drift = float(np.max(np.abs(enc.ref_base_y - dec_base_only.ref_base_y)))
        assert base_drift < 1e-4, f"Wavelet-Compact Base drift under 100% ENH drop: {base_drift}"

    print("[PASS] VoLoRa-Wavelet-Compact (matrix DWT, 0-drift sync, 100% ENH drop, auto-resize)")


def test_flexible_input_and_grayscale_modes() -> None:
    """Verify arbitrary input shapes/fit modes + P&B (grayscale) encoding across all 3 codec modes."""
    rng = np.random.default_rng(321)
    assert snap_dim_16(100) == 96
    assert snap_dim_16(300) == 240
    assert snap_dim_16(5) == 16

    # Arbitrary non-multiple-of-16 inputs: 16:9 RGB, 2D grayscale, RGBA
    wide_rgb = rng.integers(0, 256, size=(180, 320, 3), dtype=np.uint8)
    odd_gray = rng.integers(0, 256, size=(77, 53), dtype=np.uint8)
    rgba_img = rng.integers(0, 256, size=(90, 120, 4), dtype=np.uint8)

    for fit in ("crop", "letterbox", "stretch"):
        out = normalize_input_frame(wide_rgb, 128, 96, fit_mode=fit, color_mode="ycbcr420")
        assert out.shape == (96, 128, 3)

    g_out = normalize_input_frame(odd_gray, 96, 64, fit_mode="letterbox", color_mode="gray")
    assert g_out.shape == (64, 96, 3)
    assert np.array_equal(g_out[:, :, 0], g_out[:, :, 1]) and np.array_equal(g_out[:, :, 1], g_out[:, :, 2])

    rgba_out = normalize_input_frame(rgba_img, 128, 96, fit_mode="crop", color_mode="gray")
    assert rgba_out.shape == (96, 128, 3)

    # All 3 codec modes in P&B (enable_chroma=False) accepting arbitrary input shape directly!
    enc_dct = VoLoRaEncoder(CodecConfig(width=128, height=96, enable_chroma=False, enable_deblock=False))
    dec_dct = VoLoRaDecoder(width=128, height=96, enable_deblock=False)
    ef_dct = enc_dct.encode_frame(wide_rgb, max_bytes_budget=600)
    rgb_dct = dec_dct.decode_frame_packets(ef_dct.packets)
    assert int(np.max(np.abs(ef_dct.local_recon_rgb.astype(int) - rgb_dct.astype(int)))) == 0
    assert np.array_equal(rgb_dct[:, :, 0], rgb_dct[:, :, 1])

    enc_uep = VoLoRaWaveletEncoder(WaveletCodecConfig(width=128, height=96, enable_chroma=False))
    dec_uep = VoLoRaWaveletDecoder(width=128, height=96)
    ef_uep = enc_uep.encode_frame(wide_rgb, base_budget_bytes=400, enh_budget_bytes=300)
    rgb_uep = dec_uep.decode_frame_packets(ef_uep.base_packets, ef_uep.enh_packets)
    assert int(np.max(np.abs(ef_uep.local_recon_rgb.astype(int) - rgb_uep.astype(int)))) == 0
    assert np.array_equal(rgb_uep[:, :, 0], rgb_uep[:, :, 1])

    enc_cmp = VoLoRaWaveletCompactEncoder(WaveletCompactConfig(width=128, height=96, enable_chroma=False))
    dec_cmp = VoLoRaWaveletCompactDecoder(width=128, height=96)
    ef_cmp = enc_cmp.encode_frame(wide_rgb, base_budget_bytes=400, enh_budget_bytes=300)
    rgb_cmp = dec_cmp.decode_frame_packets(ef_cmp.base_packets, ef_cmp.enh_packets)
    assert int(np.max(np.abs(ef_cmp.local_recon_rgb.astype(int) - rgb_cmp.astype(int)))) == 0
    assert np.array_equal(rgb_cmp[:, :, 0], rgb_cmp[:, :, 1])

    # RX output formatting (arbitrary output size + forced P&B)
    disp = format_output_frame(wide_rgb, out_width=300, out_height=200, color_mode="gray")
    assert disp.shape == (200, 300, 3) and np.array_equal(disp[:, :, 0], disp[:, :, 2])
    print("[PASS] Arbitrary input dimensions, fit modes & P&B (grayscale) across all 3 codec modes")


def test_neural_vq_audio_phy_adapt_and_telemetry() -> None:
    """Verify VoLoRa-Neural-VQ, Audio codec, Dynamic PHY adaptation, and CSV telemetry + charts."""
    import tempfile
    from volora.audio_codec import decode_audio_chunk, encode_audio_chunk, generate_synthetic_voice_chunk
    from volora.codec_neural_vq import (
        NeuralVQConfig,
        VoLoRaNeuralVQDecoder,
        VoLoRaNeuralVQEncoder,
        train_vq_codebook,
    )
    from volora.phy_adapt import AdaptationConfig, PhyAdaptationController
    from volora.protocol import ReconfigPayload
    from volora.telemetry import TelemetryLogger
    from scripts.plot_telemetry import generate_html_report

    # 1. VoLoRa-Neural-VQ: 0-drift sync + 100% ENH drop + auto-resize + offline trainer
    frames = generate_drone_scene(num_frames=6, width=128, height=96, fps=5.0)
    enc = VoLoRaNeuralVQEncoder(NeuralVQConfig(width=128, height=96, qp_index=2))
    dec_full = VoLoRaNeuralVQDecoder(width=160, height=112)  # auto-resize
    dec_base = VoLoRaNeuralVQDecoder(width=128, height=96)
    for f in frames:
        ef = enc.encode_frame(f, base_budget_bytes=550, enh_budget_bytes=350, max_base_packets=4, max_enh_packets=3)
        rgb = dec_full.decode_frame_packets(ef.base_packets, ef.enh_packets)
        assert rgb.shape == (96, 128, 3)
        assert int(np.max(np.abs(ef.local_recon_rgb.astype(int) - rgb.astype(int)))) == 0
        dec_base.decode_frame_packets(ef.base_packets, [])
        assert float(np.max(np.abs(enc.ref_base_y - dec_base.ref_base_y))) < 1e-4

    cb = train_vq_codebook(frames[:3], codebook_size=32, iters=2)
    assert cb.shape == (32, 64)

    # 2. Sparse-DCT Voice Codec (VoLoRa-AV): voiced + silence suppression
    voice = generate_synthetic_voice_chunk(0, duration_s=0.20)
    pkt_a = encode_audio_chunk(voice, max_bytes=96)
    assert len(pkt_a) <= 96
    rec_voice = decode_audio_chunk(pkt_a)
    assert len(rec_voice) == len(voice) and float(np.sqrt(np.mean(rec_voice ** 2))) > 0.05

    silence = np.zeros(1600, dtype=np.float32)
    pkt_s = encode_audio_chunk(silence, max_bytes=96)
    assert len(pkt_s) <= 12  # 2B header + 8x 1B silence flags = 10 bytes!

    # 3. Dynamic PHY Adaptation: subset, step-down, pause, step-up, revert + ReconfigPayload
    rc = ReconfigPayload(reconfig_seq=5, target_phy_id=2, apply_delay_ms=150)
    assert ReconfigPayload.unpack(rc.pack()) == rc

    ctrl = PhyAdaptationController(
        PROFILES["P0_SF5_BW500"],
        allowed_profiles=["P0_SF5_BW500", "P1_SF6_BW500", "P2_SF7_BW500"],
        enabled=True,
        cfg=AdaptationConfig(cooldown_s=1.0, down_streak_req=2, up_streak_req=2, revert_after_missed_fb=2),
    )
    assert ctrl.allowed_profile_names == ["P0_SF5_BW500", "P1_SF6_BW500", "P2_SF7_BW500"]
    # Pause blocks switching
    ctrl.set_paused(True)
    assert ctrl.on_feedback(snr_db=-2.0, loss_pct=40, now_s=10.0) is None
    assert ctrl.on_feedback(snr_db=-2.0, loss_pct=40, now_s=11.0) is None
    ctrl.set_paused(False)
    # 2 bad feedbacks -> step down to SF6
    assert ctrl.on_feedback(snr_db=-1.0, loss_pct=30, now_s=12.0) is None
    nxt = ctrl.on_feedback(snr_db=-1.0, loss_pct=30, now_s=12.5)
    assert nxt is not None and nxt.name == "P1_SF6_BW500"
    ctrl.commit_switch(nxt, now_s=12.5)
    # 2 missed feedbacks right after switch -> safety revert to SF5!
    assert ctrl.on_feedback_missed(now_s=13.0) is None
    rev = ctrl.on_feedback_missed(now_s=13.5)
    assert rev is not None and rev.name == "P0_SF5_BW500"
    ctrl.commit_switch(rev, now_s=13.5, is_revert=True)

    # 4. CSV Telemetry Logger + HTML/SVG Chart Generator
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "telem.csv"
        html_p = Path(td) / "telem.html"
        with TelemetryLogger(csv_p, role="rx") as tl:
            for i in range(6):
                tl.log(
                    frame_id=i,
                    profile="P0_SF5_BW500" if i < 3 else "P1_SF6_BW500",
                    codec="WAVELET-COMPACT",
                    color="ycbcr420",
                    width=160,
                    height=112,
                    rssi_dbm=-75 - i,
                    snr_db=8.0 - i,
                    loss_pct=i * 3,
                    fec_recovered=i % 2,
                    fps=4.8,
                    kbps=32.5,
                    temp_c=42.0 + i,
                    duty_cycle_pct=65,
                    event="PHY_SWITCH:SF5->SF6" if i == 3 else "",
                )
        out_html = generate_html_report(csv_p, html_p)
        content = out_html.read_text(encoding="utf-8")
        assert "<svg" in content and "PHY_SWITCH" in content

    print("[PASS] VoLoRa-Neural-VQ, Sparse-DCT Audio, Dynamic PHY Adaptation & Telemetry CSV/SVG")


def test_dct_uep_mode() -> None:
    """Verify VoLoRa-DCT-UEP 0-drift sync, 100% ENH drop resilience, auto-resize & P&B."""
    from volora.codec_dct_uep import DCTUEPConfig, VoLoRaDCTUEPDecoder, VoLoRaDCTUEPEncoder

    frames = generate_drone_scene(num_frames=6, width=128, height=96, fps=5.0)
    enc = VoLoRaDCTUEPEncoder(DCTUEPConfig(width=128, height=96, qp_index=2))
    dec_full = VoLoRaDCTUEPDecoder(width=160, height=112)  # auto-resize
    dec_base = VoLoRaDCTUEPDecoder(width=128, height=96)

    for f in frames:
        ef = enc.encode_frame(f, base_budget_bytes=550, enh_budget_bytes=350, max_base_packets=4, max_enh_packets=3)
        rgb = dec_full.decode_frame_packets(ef.base_packets, ef.enh_packets)
        assert rgb.shape == (96, 128, 3)
        assert int(np.max(np.abs(ef.local_recon_rgb.astype(int) - rgb.astype(int)))) == 0
        dec_base.decode_frame_packets(ef.base_packets, [])
        assert float(np.max(np.abs(enc.ref_base_y - dec_base.ref_base_y))) < 1e-4

    # P&B mode check
    enc_g = VoLoRaDCTUEPEncoder(DCTUEPConfig(width=128, height=96, enable_chroma=False))
    dec_g = VoLoRaDCTUEPDecoder(width=128, height=96)
    ef_g = enc_g.encode_frame(frames[0], base_budget_bytes=400, enh_budget_bytes=250)
    rgb_g = dec_g.decode_frame_packets(ef_g.base_packets, ef_g.enh_packets)
    assert np.array_equal(rgb_g[:, :, 0], rgb_g[:, :, 1])
    print("[PASS] VoLoRa-DCT-UEP (0-drift sync, 100% ENH drop, auto-resize, P&B)")


def test_klt_uep_mode() -> None:
    """Verify VoLoRa-KLT-UEP orthonormal bases, 0-drift sync, 100% ENH drop, auto-resize & P&B."""
    from volora.codec_klt_uep import (
        DEFAULT_KLT_BASES_PATH,
        KLTUEPConfig,
        VoLoRaKLTUEPDecoder,
        VoLoRaKLTUEPEncoder,
    )

    assert DEFAULT_KLT_BASES_PATH.exists(), "Expected pre-trained KLT bases .npz"
    frames = generate_drone_scene(num_frames=6, width=128, height=96, fps=5.0)
    enc = VoLoRaKLTUEPEncoder(KLTUEPConfig(width=128, height=96, qp_index=2))
    dec_full = VoLoRaKLTUEPDecoder(width=160, height=112)  # auto-resize
    dec_base = VoLoRaKLTUEPDecoder(width=128, height=96)

    for b in enc.bases:
        assert float(np.max(np.abs(b @ b.T - np.eye(64, dtype=np.float32)))) < 1e-4

    for f in frames:
        ef = enc.encode_frame(f, base_budget_bytes=550, enh_budget_bytes=350, max_base_packets=4, max_enh_packets=3)
        rgb = dec_full.decode_frame_packets(ef.base_packets, ef.enh_packets)
        assert rgb.shape == (96, 128, 3)
        assert int(np.max(np.abs(ef.local_recon_rgb.astype(int) - rgb.astype(int)))) == 0
        dec_base.decode_frame_packets(ef.base_packets, [])
        assert float(np.max(np.abs(enc.ref_base_y - dec_base.ref_base_y))) < 1e-4

    enc_g = VoLoRaKLTUEPEncoder(KLTUEPConfig(width=128, height=96, enable_chroma=False))
    dec_g = VoLoRaKLTUEPDecoder(width=128, height=96)
    ef_g = enc_g.encode_frame(frames[0], base_budget_bytes=400, enh_budget_bytes=250)
    rgb_g = dec_g.decode_frame_packets(ef_g.base_packets, ef_g.enh_packets)
    assert np.array_equal(rgb_g[:, :, 0], rgb_g[:, :, 1])
    print("[PASS] VoLoRa-KLT-UEP (8 orthonormal Kodak bases, 0-drift sync, 100% ENH drop, P&B)")


def test_ordered_profiles_crypto_roi_and_universal_av() -> None:
    """Verify ordered CodecProfile (0x01..0x07), ChaCha20 crypto, ROI, and AV on any codec."""
    import threading
    from scripts.dual_board_video import VirtualDualHeltecRF
    from scripts.volora_rx import RxDisplayState, rx_loop
    from scripts.volora_tx import TxState, tx_loop
    from volora.codec_registry import CODEC_KEYS, DecoderPool, create_encoder, resolve_codec_and_audio
    from volora.crypto import PacketCipher, pack_ota, unpack_ota
    from volora.modem_serial import HeltecSerialLink
    from volora.pipeline import run_simulation, run_wavelet_uep_simulation
    from volora.protocol import CodecProfile
    from volora.roi import compute_roi_map

    # 1. Canonical ordered CodecProfile IDs (0x01..0x07)
    assert [
        int(CodecProfile.DCT_EEP_YCBCR),
        int(CodecProfile.DCT_EEP_GRAY),
        int(CodecProfile.DCT_UEP),
        int(CodecProfile.KLT_UEP),
        int(CodecProfile.WAVELET_UEP),
        int(CodecProfile.WAVELET_COMPACT),
        int(CodecProfile.NEURAL_RVQ),
    ] == [1, 2, 3, 4, 5, 6, 7]
    assert resolve_codec_and_audio("av") == ("compact", True)
    assert resolve_codec_and_audio("klt", enable_audio=True) == ("klt", True)

    # 2. ChaCha20 zero-overhead per-packet encryption
    cipher_ok = PacketCipher("volora-secret-915")
    cipher_bad = PacketCipher("wrong-key")
    plain_pkt = OTAPacket(
        pkt_type=PacketType.DATA_BASE,
        session_id=0x77,
        frame_id=5,
        pkt_idx=1,
        k_data=3,
        m_parity=1,
        codec_profile=int(CodecProfile.KLT_UEP),
        sub_header=2,
        payload=b"VoLoRa-encrypted-payload-test-12345",
    )
    raw_enc = pack_ota(plain_pkt, cipher_ok)
    assert len(raw_enc) == len(plain_pkt.pack()), "ChaCha20 must add 0 bytes of payload overhead"
    raw_hdr_pkt = OTAPacket.unpack(raw_enc)
    assert bool(raw_hdr_pkt.flags & PacketFlags.CRYPTO)
    assert raw_hdr_pkt.payload != plain_pkt.payload

    dec_pkt, missing = unpack_ota(raw_enc, cipher_ok)
    assert not missing and dec_pkt.payload == plain_pkt.payload
    _, missing_no_key = unpack_ota(raw_enc, None)
    assert missing_no_key is True
    dec_wrong, _ = unpack_ota(raw_enc, cipher_bad)
    assert dec_wrong.payload != plain_pkt.payload

    # 3. ROI salience map + ROI + Crypto end-to-end simulation across codecs
    frames = generate_drone_scene(num_frames=4, width=128, height=96, fps=5.0)
    y0 = 0.299 * frames[0][:, :, 0] + 0.587 * frames[0][:, :, 1] + 0.114 * frames[0][:, :, 2]
    y1 = 0.299 * frames[1][:, :, 0] + 0.587 * frames[1][:, :, 1] + 0.114 * frames[1][:, :, 2]
    scores, roi_mask = compute_roi_map(y1, y0, tile_size=16)
    assert scores.shape == (6, 8) and roi_mask.shape == (6, 8) and bool(np.any(roi_mask))

    res_dct = run_simulation(frames, PROFILES["P0_SF5_BW500"], enable_roi=True, crypto_key="secret1")
    assert res_dct.avg_psnr_db > 18.0
    res_klt, _ = run_wavelet_uep_simulation(frames, PROFILES["P0_SF5_BW500"], klt_mode=True, enable_roi=True, crypto_key="secret1")
    assert res_klt.avg_psnr_db > 18.0
    res_nvq, _ = run_wavelet_uep_simulation(frames, PROFILES["P0_SF5_BW500"], neural_mode=True, enable_roi=True, crypto_key="secret1")
    assert res_nvq.avg_psnr_db > 16.0

    # 4. Registry factory + DecoderPool + Universal AV (audio on KLT + DCT) with Crypto & ROI!
    pool = DecoderPool(width=128, height=96)
    for key in CODEC_KEYS:
        enc, cprof, is_uep = create_encoder(key, 128, 96, enable_roi=True)
        if is_uep:
            ef = enc.encode_frame(frames[0], base_budget_bytes=450, enh_budget_bytes=250)
            rgb, cname, _ = pool.decode(cprof, ef.base_packets, ef.enh_packets)
        else:
            ef = enc.encode_frame(frames[0], max_bytes_budget=600)
            rgb, cname, _ = pool.decode(cprof, ef.packets, [])
        assert rgb.shape == (96, 128, 3) and len(cname) > 0

    prof = PROFILES["P0_SF5_BW500"]
    for test_codec in ("klt", "dct"):
        emu = VirtualDualHeltecRF(prof, loss_rate=0.0, realtime=False)
        tx_link = HeltecSerialLink(stream=emu.pipe_a)
        rx_link = HeltecSerialLink(stream=emu.pipe_b)
        tx_st = TxState(width=128, height=96, profile_name=prof.name, codec_name=test_codec)
        rx_st = RxDisplayState(width=128, height=96, profile_name=prof.name)
        t_rx = threading.Thread(
            target=rx_loop,
            args=(rx_link, rx_st, 0x77, prof.profile_id, 0.25, True, False, 10, "auto", None, None, True, None, None, None, tx_st, "av-secret"),
            daemon=True,
        )
        t_rx.start()
        tx_loop(
            tx_link=tx_link,
            state=tx_st,
            prof=prof,
            source="drone",
            codec=test_codec,
            fps=5.0,
            max_frames=3,
            enable_audio=True,
            enable_roi=True,
            crypto_key="av-secret",
        )
        rx_st.stop_event.set()
        t_rx.join(timeout=2.0)
        tx_link.close()
        rx_link.close()
        assert rx_st.rx_frames >= 2, f"Expected >=2 RX frames for {test_codec}+AV, got {rx_st.rx_frames}"
        assert rx_st.rx_audio_pkts >= 1, f"Expected audio packets for {test_codec}+AV"
        assert "+AV" in rx_st.active_codec
        assert rx_st.crypto_errors == 0

    print("[PASS] Ordered CodecProfile, ChaCha20 Crypto, ROI & Universal AV (all modes)")


if __name__ == "__main__":
    test_cobs_serial_framing()
    test_ota_and_feedback_packets()
    test_cauchy_rs_fec()
    test_sx1262_phy_toa()
    test_codec_exact_sync()
    test_cdf53_wavelet_invertibility()
    test_wavelet_uep_sync_and_enh_drop_resilience()
    test_max_packets_zero_drift_and_auto_resolution()
    test_serial_driver_robustness()
    test_wavelet_compact_mode()
    test_flexible_input_and_grayscale_modes()
    test_neural_vq_audio_phy_adapt_and_telemetry()
    test_dct_uep_mode()
    test_klt_uep_mode()
    test_ordered_profiles_crypto_roi_and_universal_av()
    print("ALL TESTS PASSED!")
