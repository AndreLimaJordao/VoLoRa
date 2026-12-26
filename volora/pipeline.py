"""End-to-end VoLoRa P2P simulation pipeline: Codec -> FEC -> SX1262 Channel -> De-FEC -> Decoder.

Includes:
- Closed-loop TDD feedback (`CTRL_FB`) every `feedback_interval` frames
- Adaptive JSCC (automatically adjusts FEC parity M and codec QP based on measured loss)
- Exact PSNR and SSIM evaluation per frame
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
import numpy as np
from scipy.ndimage import uniform_filter

from .channel import LoRaChannelSimulator, RadioLink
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
from .crypto import make_cipher, pack_ota, unpack_ota
from .fec import SystematicRSFEC
from .phy import PHYProfile
from .protocol import (
    FeedbackPayload,
    OTA_HEADER_SIZE,
    OTAPacket,
    PacketFlags,
    PacketType,
)


def compute_psnr(orig: np.ndarray, recon: np.ndarray) -> float:
    mse = float(np.mean((orig.astype(np.float32) - recon.astype(np.float32)) ** 2))
    if mse <= 1e-10:
        return 60.0
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def compute_ssim(orig: np.ndarray, recon: np.ndarray) -> float:
    """Fast luminance SSIM using a 7x7 uniform window."""
    y1 = 0.299 * orig[:, :, 0] + 0.587 * orig[:, :, 1] + 0.114 * orig[:, :, 2]
    y2 = 0.299 * recon[:, :, 0] + 0.587 * recon[:, :, 1] + 0.114 * recon[:, :, 2]
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = uniform_filter(y1, size=7)
    mu2 = uniform_filter(y2, size=7)
    sigma1_sq = uniform_filter(y1 * y1, size=7) - mu1 * mu1
    sigma2_sq = uniform_filter(y2 * y2, size=7) - mu2 * mu2
    sigma12 = uniform_filter(y1 * y2, size=7) - mu1 * mu2
    num = (2.0 * mu1 * mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


@dataclass(slots=True)
class FrameMetrics:
    frame_idx: int
    codec_bytes: int
    ota_packets_sent: int
    data_packets_k: int
    fec_packets_m: int
    ota_packets_rx: int
    fec_recovered: int
    unrecovered_data_loss: int
    airtime_s: float
    psnr_db: float
    ssim: float
    qp_index: int
    tiles_intra: int
    tiles_inter: int
    tiles_mv_copy: int


@dataclass
class RunResult:
    profile_name: str
    scene_name: str
    target_fps: float
    channel_loss_cfg: float
    burst_prob_cfg: float
    fec_enabled: bool
    frames_orig: list[np.ndarray]
    frames_rx: list[np.ndarray]
    metrics: list[FrameMetrics]
    total_sim_time_s: float
    tx_duty_cycle: float
    raw_ota_loss_rate: float
    effective_data_loss_rate: float
    total_fec_recovered: int
    avg_video_kbps: float
    avg_ota_kbps: float
    achieved_fps: float
    avg_psnr_db: float
    avg_ssim: float
    steady_psnr_db: float
    steady_ssim: float


def run_simulation(
    frames: list[np.ndarray],
    profile: PHYProfile,
    scene_name: str = "custom",
    target_fps: float = 5.0,
    packet_loss_rate: float = 0.0,
    burst_loss_prob: float = 0.0,
    fec_overhead: float = 0.25,
    adaptive_jscc: bool = True,
    codec_cfg: CodecConfig | None = None,
    feedback_interval: int = 3,
    seed: int = 42,
    enable_roi: bool = False,
    crypto_key: str | None = None,
) -> RunResult:
    """Run an end-to-end VoLoRa transmission over the SX1262 channel simulator."""
    h, w, _ = frames[0].shape
    cfg = codec_cfg or CodecConfig(width=w, height=h, enable_roi=enable_roi)
    cfg.width = w
    cfg.height = h
    if enable_roi:
        cfg.enable_roi = True
    cipher = make_cipher(crypto_key)

    sim = LoRaChannelSimulator(
        profile=profile,
        packet_loss_rate=packet_loss_rate,
        burst_loss_prob=burst_loss_prob,
        seed=seed,
    )
    encoder = VoLoRaEncoder(cfg)
    decoder = VoLoRaDecoder(width=w, height=h, enable_deblock=cfg.enable_deblock)
    fec = SystematicRSFEC()

    # Dynamic JSCC state
    cur_fec_ratio = fec_overhead
    cur_qp = cfg.qp_index
    session_id = 0x42
    cprof = codec_profile_id(cfg)

    rx_frames: list[np.ndarray] = []
    frame_metrics: list[FrameMetrics] = []

    total_data_sent = 0
    total_data_unrecovered = 0
    total_fec_recovered = 0

    # Window stats for CTRL_FB
    win_tx = 0
    win_lost = 0
    win_fec_rec = 0
    last_rssi = -85.0
    last_snr = 6.0

    for idx, orig_rgb in enumerate(frames):
        # Compute exact per-frame byte budget from SX1262 physical goodput / target_fps
        goodput_bps = profile.effective_goodput_bps(
            ota_bytes=252,
            header_bytes=OTA_HEADER_SIZE,
            fec_ratio=cur_fec_ratio,
            tdd_duty=0.92,
        )
        # First 2 frames get a 1.6x bootstrap boost so initial screen converges fast
        boost = 1.6 if idx < 2 else 1.0
        frame_budget_bytes = max(
            180,
            int((goodput_bps / 8.0) / max(0.25, target_fps) * boost),
        )

        # Closed-loop budget-aware QP rate controller (JSCC)
        if adaptive_jscc:
            if idx == 0:
                bpp = frame_budget_bytes / float(w * h)
                if bpp > 0.065:
                    cur_qp = 1
                elif bpp > 0.038:
                    cur_qp = 2
                elif bpp > 0.022:
                    cur_qp = 3
                else:
                    cur_qp = 4
            else:
                last_m = frame_metrics[-1]
                util = last_m.codec_bytes / max(1.0, float(frame_budget_bytes))
                if util < 0.72 and cur_qp > 0:
                    cur_qp -= 1  # Spare LoRa airtime -> sharper quantization!
                elif util > 0.96 and last_m.tiles_intra + last_m.tiles_inter < 28 and cur_qp < 6:
                    cur_qp += 1  # Congested frame -> coarsen QP to fit more tiles!

        enc = encoder.encode_frame(
            orig_rgb,
            max_bytes_budget=frame_budget_bytes,
            qp_override=cur_qp,
            max_packets=14,
        )
        data_pkts = enc.packets

        k_data = len(data_pkts)
        m_parity = 0
        if cur_fec_ratio > 0.0 and k_data > 0:
            m_parity = max(1, min(15 - k_data, int(math.ceil(k_data * cur_fec_ratio / max(0.1, 1.0 - cur_fec_ratio)))))
            # Cap parity reasonably
            m_parity = min(m_parity, max(1, k_data))

        parity_pkts = fec.encode(data_pkts, m_parity) if m_parity > 0 else []

        # Wrap into 8-byte OTA packets
        ota_burst: list[bytes] = []
        total_burst_pkts = k_data + m_parity
        ask_fb = ((idx + 1) % feedback_interval == 0)

        for p_idx, payload in enumerate(data_pkts):
            flags = PacketFlags.KEY_SYNC if p_idx == 0 else PacketFlags.NONE
            if ask_fb and p_idx == total_burst_pkts - 1:
                flags |= PacketFlags.FB_REQ
            pkt = OTAPacket(
                pkt_type=PacketType.DATA_BASE,
                session_id=session_id,
                frame_id=enc.frame_id,
                pkt_idx=p_idx,
                k_data=k_data,
                m_parity=m_parity,
                codec_profile=cprof,
                sub_header=enc.qp_index,
                payload=payload,
                flags=flags,
            )
            ota_burst.append(pack_ota(pkt, cipher))

        for j, p_payload in enumerate(parity_pkts):
            p_idx = k_data + j
            flags = PacketFlags.FB_REQ if (ask_fb and p_idx == total_burst_pkts - 1) else PacketFlags.NONE
            pkt = OTAPacket(
                pkt_type=PacketType.FEC_PARITY,
                session_id=session_id,
                frame_id=enc.frame_id,
                pkt_idx=p_idx,
                k_data=k_data,
                m_parity=m_parity,
                codec_profile=cprof,
                sub_header=enc.qp_index,
                payload=p_payload,
                flags=flags,
            )
            ota_burst.append(pack_ota(pkt, cipher))

        # Transmit over simulated SX1262 channel
        rx_results, burst_airtime = sim.transmit_burst(ota_burst, expect_feedback=ask_fb)

        # Receiver unpacks OTA packets & runs systematic Cauchy RS recovery
        rx_map: dict[int, bytes] = {}
        for r in rx_results:
            pkt, crypto_missing = unpack_ota(r.raw, cipher)
            if not crypto_missing and pkt.session_id == session_id and pkt.frame_id == enc.frame_id:
                rx_map[pkt.pkt_idx] = pkt.payload
                last_rssi = r.rssi_dbm
                last_snr = r.snr_db

        recovered_list, n_rec = fec.decode(k_data, m_parity, rx_map)
        valid_codec_pkts = [p for p in recovered_list if p is not None]
        unrecovered = k_data - len(valid_codec_pkts)

        total_data_sent += k_data
        total_data_unrecovered += unrecovered
        total_fec_recovered += n_rec

        win_tx += total_burst_pkts
        win_lost += total_burst_pkts - len(rx_results)
        win_fec_rec += n_rec

        # Decode available packets (with error concealment for any unrecovered tiles)
        rx_rgb = decoder.decode_frame_packets(valid_codec_pkts)
        rx_frames.append(rx_rgb)

        # TDD Feedback window (RX -> TX CTRL_FB)
        if ask_fb:
            win_loss_pct = int(round(100.0 * win_lost / max(1, win_tx)))
            fb_payload = FeedbackPayload(
                last_frame_id=enc.frame_id,
                rssi_dbm=int(round(last_rssi)),
                snr_x4=int(round(last_snr * 4.0)),
                loss_pct=win_loss_pct,
                fec_recovered=min(255, win_fec_rec),
                suggested_phy=profile.profile_id,
                rx_goodput_bps=int(sim.stats.ota_throughput_bps),
            )
            fb_pkt = OTAPacket(
                pkt_type=PacketType.CTRL_FB,
                session_id=session_id,
                frame_id=enc.frame_id,
                pkt_idx=0,
                k_data=1,
                m_parity=0,
                codec_profile=cprof,
                sub_header=0,
                payload=fb_payload.pack(),
            )
            fb_rx = sim.transmit_feedback(fb_pkt.pack())
            if fb_rx is not None and adaptive_jscc and fec_overhead > 0.0:
                fb = FeedbackPayload.unpack(OTAPacket.unpack(fb_rx.raw).payload)
                # Closed-loop adaptive FEC sizing based on observed channel loss
                target_fec = min(0.45, max(0.12, (fb.loss_pct / 100.0) * 1.8 + 0.08))
                cur_fec_ratio = 0.6 * cur_fec_ratio + 0.4 * target_fec
            win_tx = 0
            win_lost = 0
            win_fec_rec = 0

        psnr = compute_psnr(orig_rgb, rx_rgb)
        ssim = compute_ssim(orig_rgb, rx_rgb)
        frame_metrics.append(
            FrameMetrics(
                frame_idx=idx,
                codec_bytes=enc.total_bytes,
                ota_packets_sent=total_burst_pkts,
                data_packets_k=k_data,
                fec_packets_m=m_parity,
                ota_packets_rx=len(rx_results),
                fec_recovered=n_rec,
                unrecovered_data_loss=unrecovered,
                airtime_s=burst_airtime,
                psnr_db=psnr,
                ssim=ssim,
                qp_index=enc.qp_index,
                tiles_intra=enc.tiles_intra,
                tiles_inter=enc.tiles_inter,
                tiles_mv_copy=enc.tiles_mv_copy,
            )
        )

    sim_t = max(1e-6, sim.stats.sim_time_s)
    total_codec_bytes = sum(m.codec_bytes for m in frame_metrics)
    steady_start = min(5, len(frame_metrics) - 1)
    steady_slice = frame_metrics[steady_start:]

    return RunResult(
        profile_name=profile.name,
        scene_name=scene_name,
        target_fps=target_fps,
        channel_loss_cfg=packet_loss_rate,
        burst_prob_cfg=burst_loss_prob,
        fec_enabled=fec_overhead > 0.0,
        frames_orig=frames,
        frames_rx=rx_frames,
        metrics=frame_metrics,
        total_sim_time_s=sim_t,
        tx_duty_cycle=sim.stats.duty_cycle,
        raw_ota_loss_rate=sim.stats.loss_rate,
        effective_data_loss_rate=total_data_unrecovered / max(1, total_data_sent),
        total_fec_recovered=total_fec_recovered,
        avg_video_kbps=(total_codec_bytes * 8.0 / sim_t) / 1000.0,
        avg_ota_kbps=(sim.stats.tx_bytes_ota * 8.0 / sim_t) / 1000.0,
        achieved_fps=len(frames) / sim_t,
        avg_psnr_db=float(np.mean([m.psnr_db for m in frame_metrics])),
        avg_ssim=float(np.mean([m.ssim for m in frame_metrics])),
        steady_psnr_db=float(np.mean([m.psnr_db for m in steady_slice])),
        steady_ssim=float(np.mean([m.ssim for m in steady_slice])),
    )


def run_wavelet_uep_simulation(
    frames: list[np.ndarray],
    profile: PHYProfile,
    scene_name: str = "custom",
    target_fps: float = 5.0,
    packet_loss_rate: float = 0.0,
    burst_loss_prob: float = 0.0,
    base_fec_overhead: float = 0.35,
    enh_fec_overhead: float = 0.0,
    adaptive_jscc: bool = True,
    codec_cfg: WaveletCodecConfig | WaveletCompactConfig | NeuralVQConfig | DCTUEPConfig | KLTUEPConfig | None = None,
    feedback_interval: int = 3,
    seed: int = 42,
    compact_mode: bool = False,
    neural_mode: bool = False,
    dct_uep_mode: bool = False,
    klt_mode: bool = False,
    enable_roi: bool = False,
    crypto_key: str | None = None,
) -> tuple[RunResult, dict[str, float]]:
    """Run VoLoRa-Wavelet-UEP, Wavelet-Compact, DCT-UEP, KLT-UEP, or Neural-VQ with UEP."""
    h, w, _ = frames[0].shape
    cipher = make_cipher(crypto_key)
    if klt_mode:
        cfg = codec_cfg if isinstance(codec_cfg, KLTUEPConfig) else KLTUEPConfig(width=w, height=h, enable_roi=enable_roi)
        cfg.width = w
        cfg.height = h
        if enable_roi:
            cfg.enable_roi = True
        encoder = VoLoRaKLTUEPEncoder(cfg)
        decoder = VoLoRaKLTUEPDecoder(width=w, height=h, enable_deblock=cfg.enable_deblock)
        cprof = klt_uep_profile_id()
    elif dct_uep_mode:
        cfg = codec_cfg if isinstance(codec_cfg, DCTUEPConfig) else DCTUEPConfig(width=w, height=h, enable_roi=enable_roi)
        cfg.width = w
        cfg.height = h
        if enable_roi:
            cfg.enable_roi = True
        encoder = VoLoRaDCTUEPEncoder(cfg)
        decoder = VoLoRaDCTUEPDecoder(width=w, height=h, enable_deblock=cfg.enable_deblock)
        cprof = dct_uep_profile_id()
    elif neural_mode:
        cfg = codec_cfg if isinstance(codec_cfg, NeuralVQConfig) else NeuralVQConfig(width=w, height=h, enable_roi=enable_roi)
        cfg.width = w
        cfg.height = h
        if enable_roi:
            cfg.enable_roi = True
        encoder = VoLoRaNeuralVQEncoder(cfg)
        decoder = VoLoRaNeuralVQDecoder(width=w, height=h, enable_deblock=cfg.enable_deblock)
        cprof = neural_vq_profile_id()
    elif compact_mode:
        cfg = codec_cfg if isinstance(codec_cfg, WaveletCompactConfig) else WaveletCompactConfig(width=w, height=h, enable_roi=enable_roi)
        cfg.width = w
        cfg.height = h
        if enable_roi:
            cfg.enable_roi = True
        encoder = VoLoRaWaveletCompactEncoder(cfg)
        decoder = VoLoRaWaveletCompactDecoder(width=w, height=h, enable_deblock=cfg.enable_deblock)
        cprof = wavelet_compact_profile_id()
    else:
        cfg = codec_cfg if isinstance(codec_cfg, WaveletCodecConfig) else WaveletCodecConfig(width=w, height=h, enable_roi=enable_roi)
        cfg.width = w
        cfg.height = h
        if enable_roi:
            cfg.enable_roi = True
        encoder = VoLoRaWaveletEncoder(cfg)
        decoder = VoLoRaWaveletDecoder(width=w, height=h)
        cprof = wavelet_profile_id()

    sim = LoRaChannelSimulator(
        profile=profile,
        packet_loss_rate=packet_loss_rate,
        burst_loss_prob=burst_loss_prob,
        seed=seed,
    )
    fec = SystematicRSFEC()

    cur_base_fec = base_fec_overhead
    cur_qp = cfg.qp_index
    session_id = 0x55

    rx_frames: list[np.ndarray] = []
    frame_metrics: list[FrameMetrics] = []

    total_base_sent = 0
    total_base_unrec = 0
    total_enh_sent = 0
    total_enh_lost = 0
    total_fec_rec = 0
    total_spatial_nb_hits = 0
    total_intra = 0

    win_tx = 0
    win_lost = 0
    win_fec_rec = 0
    last_rssi = -85.0
    last_snr = 6.0

    for idx, orig_rgb in enumerate(frames):
        # Compute net payload budget accounting for asymmetric UEP FEC (only BASE pays strong FEC!)
        avg_fec = cfg.base_budget_share * cur_base_fec + (1.0 - cfg.base_budget_share) * enh_fec_overhead
        goodput_bps = profile.effective_goodput_bps(
            ota_bytes=252,
            header_bytes=OTA_HEADER_SIZE,
            fec_ratio=avg_fec,
            tdd_duty=0.92,
        )
        boost = 1.5 if idx < 2 else 1.0
        total_budget = max(180, int((goodput_bps / 8.0) / max(0.25, target_fps) * boost))
        base_budget = int(total_budget * cfg.base_budget_share)
        enh_budget = max(0, total_budget - base_budget)

        # Closed-loop QP rate control
        if adaptive_jscc:
            if idx == 0:
                bpp = total_budget / float(w * h)
                cur_qp = 1 if bpp > 0.06 else (2 if bpp > 0.036 else (3 if bpp > 0.020 else 4))
            else:
                last_m = frame_metrics[-1]
                util = last_m.codec_bytes / max(1.0, float(total_budget))
                if util < 0.72 and cur_qp > 0:
                    cur_qp -= 1
                elif util > 0.95 and last_m.tiles_mv_copy < 20 and last_m.psnr_db < 23.0 and cur_qp < 5:
                    cur_qp += 1

        enc = encoder.encode_frame(
            orig_rgb,
            base_budget_bytes=base_budget,
            enh_budget_bytes=enh_budget,
            qp_override=cur_qp,
            max_base_packets=12,
            max_enh_packets=12,
        )
        base_pkts = enc.base_packets
        enh_pkts = enc.enh_packets
        k_base = len(base_pkts)
        k_enh = len(enh_pkts)

        # Strong FEC ONLY on DATA_BASE (UEP!)
        m_base = 0
        if cur_base_fec > 0.0 and k_base > 0:
            m_base = max(1, min(15 - k_base, int(math.ceil(k_base * cur_base_fec / max(0.1, 1.0 - cur_base_fec)))))
            m_base = min(m_base, max(1, k_base + 1))
        base_parity = fec.encode(base_pkts, m_base) if m_base > 0 else []

        # Build OTA burst: [DATA_BASE (0..k_base-1)] + [FEC_PARITY (k_base..k_base+m_base-1)] + [DATA_ENH (0..k_enh-1)]
        ota_burst: list[bytes] = []
        ask_fb = ((idx + 1) % feedback_interval == 0)
        total_burst = k_base + m_base + k_enh

        seq_in_burst = 0
        for p_idx, payload in enumerate(base_pkts):
            flags = PacketFlags.KEY_SYNC if p_idx == 0 else PacketFlags.NONE
            if ask_fb and seq_in_burst == total_burst - 1:
                flags |= PacketFlags.FB_REQ
            ota_burst.append(
                pack_ota(
                    OTAPacket(
                        pkt_type=PacketType.DATA_BASE,
                        session_id=session_id,
                        frame_id=enc.frame_id,
                        pkt_idx=p_idx,
                        k_data=k_base,
                        m_parity=m_base,
                        codec_profile=cprof,
                        sub_header=enc.qp_index,
                        payload=payload,
                        flags=flags,
                    ),
                    cipher,
                )
            )
            seq_in_burst += 1

        for j, p_payload in enumerate(base_parity):
            p_idx = k_base + j
            flags = PacketFlags.FB_REQ if (ask_fb and seq_in_burst == total_burst - 1) else PacketFlags.NONE
            ota_burst.append(
                pack_ota(
                    OTAPacket(
                        pkt_type=PacketType.FEC_PARITY,
                        session_id=session_id,
                        frame_id=enc.frame_id,
                        pkt_idx=p_idx,
                        k_data=k_base,
                        m_parity=m_base,
                        codec_profile=cprof,
                        sub_header=enc.qp_index,
                        payload=p_payload,
                        flags=flags,
                    ),
                    cipher,
                )
            )
            seq_in_burst += 1

        for e_idx, e_payload in enumerate(enh_pkts):
            flags = PacketFlags.FB_REQ if (ask_fb and seq_in_burst == total_burst - 1) else PacketFlags.NONE
            ota_burst.append(
                pack_ota(
                    OTAPacket(
                        pkt_type=PacketType.DATA_ENH,
                        session_id=session_id,
                        frame_id=enc.frame_id,
                        pkt_idx=e_idx,
                        k_data=k_enh,
                        m_parity=0,
                        codec_profile=cprof,
                        sub_header=enc.qp_index,
                        payload=e_payload,
                        flags=flags,
                    ),
                    cipher,
                )
            )
            seq_in_burst += 1

        rx_results, burst_airtime = sim.transmit_burst(ota_burst, expect_feedback=ask_fb)

        rx_base_map: dict[int, bytes] = {}
        rx_enh_list: list[bytes] = []
        for r in rx_results:
            pkt, crypto_missing = unpack_ota(r.raw, cipher)
            if crypto_missing or pkt.session_id != session_id or pkt.frame_id != enc.frame_id:
                continue
            last_rssi = r.rssi_dbm
            last_snr = r.snr_db
            if pkt.pkt_type in (PacketType.DATA_BASE, PacketType.FEC_PARITY):
                rx_base_map[pkt.pkt_idx] = pkt.payload
            elif pkt.pkt_type == PacketType.DATA_ENH:
                rx_enh_list.append(pkt.payload)

        rec_base_list, n_rec = fec.decode(k_base, m_base, rx_base_map)
        valid_base = [p for p in rec_base_list if p is not None]
        base_unrec = k_base - len(valid_base)
        enh_lost = k_enh - len(rx_enh_list)

        total_base_sent += k_base
        total_base_unrec += base_unrec
        total_enh_sent += k_enh
        total_enh_lost += enh_lost
        total_fec_rec += n_rec
        total_spatial_nb_hits += enc.spatial_nb_hits
        total_intra += enc.tiles_intra

        win_tx += total_burst
        win_lost += total_burst - len(rx_results)
        win_fec_rec += n_rec

        rx_rgb = decoder.decode_frame_packets(valid_base, rx_enh_list)
        rx_frames.append(rx_rgb)

        if ask_fb:
            win_loss_pct = int(round(100.0 * win_lost / max(1, win_tx)))
            fb_pkt = OTAPacket(
                pkt_type=PacketType.CTRL_FB,
                session_id=session_id,
                frame_id=enc.frame_id,
                pkt_idx=0,
                k_data=1,
                m_parity=0,
                codec_profile=cprof,
                sub_header=0,
                payload=FeedbackPayload(
                    last_frame_id=enc.frame_id,
                    rssi_dbm=int(round(last_rssi)),
                    snr_x4=int(round(last_snr * 4.0)),
                    loss_pct=win_loss_pct,
                    fec_recovered=min(255, win_fec_rec),
                    suggested_phy=profile.profile_id,
                    rx_goodput_bps=int(sim.stats.ota_throughput_bps),
                ).pack(),
            )
            fb_rx = sim.transmit_feedback(fb_pkt.pack())
            if fb_rx is not None and adaptive_jscc and base_fec_overhead > 0.0:
                fb = FeedbackPayload.unpack(OTAPacket.unpack(fb_rx.raw).payload)
                # UEP adapts BASE FEC aggressively while keeping ENH free!
                target_base_fec = min(0.55, max(0.20, (fb.loss_pct / 100.0) * 2.4 + 0.14))
                cur_base_fec = 0.6 * cur_base_fec + 0.4 * target_base_fec
            win_tx = 0
            win_lost = 0
            win_fec_rec = 0

        psnr = compute_psnr(orig_rgb, rx_rgb)
        ssim = compute_ssim(orig_rgb, rx_rgb)
        frame_metrics.append(
            FrameMetrics(
                frame_idx=idx,
                codec_bytes=enc.total_bytes,
                ota_packets_sent=total_burst,
                data_packets_k=k_base + k_enh,
                fec_packets_m=m_base,
                ota_packets_rx=len(rx_results),
                fec_recovered=n_rec,
                unrecovered_data_loss=base_unrec + enh_lost,
                airtime_s=burst_airtime,
                psnr_db=psnr,
                ssim=ssim,
                qp_index=enc.qp_index,
                tiles_intra=enc.tiles_intra,
                tiles_inter=enc.tiles_inter,
                tiles_mv_copy=enc.tiles_mv_copy,
            )
        )

    sim_t = max(1e-6, sim.stats.sim_time_s)
    total_codec_bytes = sum(m.codec_bytes for m in frame_metrics)
    steady_start = min(5, len(frame_metrics) - 1)
    steady_slice = frame_metrics[steady_start:]

    res = RunResult(
        profile_name=profile.name,
        scene_name=scene_name,
        target_fps=target_fps,
        channel_loss_cfg=packet_loss_rate,
        burst_prob_cfg=burst_loss_prob,
        fec_enabled=base_fec_overhead > 0.0,
        frames_orig=frames,
        frames_rx=rx_frames,
        metrics=frame_metrics,
        total_sim_time_s=sim_t,
        tx_duty_cycle=sim.stats.duty_cycle,
        raw_ota_loss_rate=sim.stats.loss_rate,
        effective_data_loss_rate=total_base_unrec / max(1, total_base_sent),  # Base loss post-FEC!
        total_fec_recovered=total_fec_rec,
        avg_video_kbps=(total_codec_bytes * 8.0 / sim_t) / 1000.0,
        avg_ota_kbps=(sim.stats.tx_bytes_ota * 8.0 / sim_t) / 1000.0,
        achieved_fps=len(frames) / sim_t,
        avg_psnr_db=float(np.mean([m.psnr_db for m in frame_metrics])),
        avg_ssim=float(np.mean([m.ssim for m in frame_metrics])),
        steady_psnr_db=float(np.mean([m.psnr_db for m in steady_slice])),
        steady_ssim=float(np.mean([m.ssim for m in steady_slice])),
    )
    uep_stats = {
        "base_loss_post_fec": total_base_unrec / max(1, total_base_sent),
        "enh_loss_rate": total_enh_lost / max(1, total_enh_sent),
        "spatial_nb_hit_rate": total_spatial_nb_hits / max(1, total_intra),
        "base_pkts_sent": float(total_base_sent),
        "enh_pkts_sent": float(total_enh_sent),
    }
    return res, uep_stats

