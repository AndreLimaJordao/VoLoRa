#!/usr/bin/env python3
"""VoLoRa Standalone Transmitter (PC-TX + 1x Heltec WiFi LoRa 32 V4.3 R2).

Roda em um computador dedicado como TRANSMISSOR de vídeo sobre LoRa 915 MHz.
No outro computador, rode `scripts/volora_rx.py`.

Exemplos de uso:
  # Descobrir porta USB-C da Heltec V4.3:
  python scripts/volora_tx.py --list-ports

  # Transmitir webcam em SF5 / 500 kHz com Wavelet-UEP (bancada: --power 2):
  python scripts/volora_tx.py --port COM3 --source webcam --codec wavelet --profile P0_SF5_BW500 --power 2

  # Transmitir cena sintética em longo alcance (SF7 / 500 kHz, +14 dBm no SX1262 -> ~24-26 dBm na antena):
  python scripts/volora_tx.py --port /dev/ttyACM0 --source drone --codec wavelet --profile P2_SF7_BW500 --fps 3 --power 14
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from volora.audio_codec import (
    AUDIO_SAMPLE_RATE,
    LiveAudioIO,
    encode_audio_chunk,
    generate_synthetic_voice_chunk,
)
from volora.codec_registry import (
    CODEC_CLI_CHOICES,
    create_encoder,
    resolve_codec_and_audio,
)
from volora.crypto import make_cipher, pack_ota, unpack_ota
from volora.fec import SystematicRSFEC
from volora.media import ColorMode, FitMode, list_serial_ports, open_frame_source, snap_dim_16
from volora.modem_serial import HeltecSerialLink, ModemTelemetry
from volora.phy import PHYProfile, PROFILES
from volora.phy_adapt import PhyAdaptationController
from volora.protocol import (
    FeedbackPayload,
    OTA_HEADER_SIZE,
    OTAPacket,
    PacketFlags,
    PacketType,
    ReconfigPayload,
)
from volora.telemetry import TelemetryLogger


@dataclass
class TxState:
    width: int
    height: int
    profile_name: str
    codec_name: str
    lock: threading.Lock = field(default_factory=threading.Lock)
    stop_event: threading.Event = field(default_factory=threading.Event)

    latest_rgb: np.ndarray | None = None
    tx_frames: int = 0
    tx_pkts_total: int = 0
    tx_bytes_total: int = 0
    last_codec_bytes: int = 0
    cur_qp: int = 2
    cur_fec: float = 0.30
    last_kbps: float = 0.0
    last_fps: float = 0.0
    fb_count: int = 0
    remote_rssi: int = 0
    remote_snr: float = 0.0
    remote_loss: int = 0
    temp_c: float = 0.0
    duty_cycle_pct: int = 0
    crc_errors: int = 0
    tx_drops: int = 0
    audio_pkts_sent: int = 0
    phy_switches: int = 0
    tx_history: dict[int, np.ndarray] = field(default_factory=dict)


def tx_loop(
    tx_link: HeltecSerialLink,
    state: TxState,
    prof: PHYProfile,
    source: str = "webcam",
    camera_index: int = 0,
    codec: str = "compact",
    fps: float = 5.0,
    max_frames: int = 0,
    fec_init: float = 0.30,
    session_id: int = 0x77,
    fb_interval: int = 3,
    fit_mode: FitMode = "crop",
    color_mode: ColorMode = "ycbcr420",
    enable_audio: bool = False,
    enable_roi: bool = False,
    crypto_key: str | None = None,
    phy_adapt: PhyAdaptationController | None = None,
    telemetry: TelemetryLogger | None = None,
    on_frame: Callable[[np.ndarray], bool] | None = None,
    on_log: Callable[[str], None] | None = None,
) -> None:
    """Core VoLoRa TX loop shared by both CLI (`volora_tx.py`) and GUI (`volora_gui.py`)."""
    enable_chroma = (color_mode == "ycbcr420")
    base_codec, is_av = resolve_codec_and_audio(codec, enable_audio=enable_audio)
    cipher = make_cipher(crypto_key)
    source_iter = open_frame_source(
        source=source,
        width=state.width,
        height=state.height,
        fps=fps,
        max_frames=max_frames,
        camera_index=camera_index,
        fit_mode=fit_mode,
        color_mode=color_mode,
    )

    audio_io = LiveAudioIO(mode="tx") if is_av else None

    fec = SystematicRSFEC()
    active_enc, cprof, is_uep = create_encoder(
        base_codec,
        width=state.width,
        height=state.height,
        enable_chroma=enable_chroma,
        enable_roi=enable_roi,
        intra_refresh_tiles=6,
    )

    active_prof = prof
    cur_fec = fec_init
    cur_qp = 2
    last_codec_bytes = 0
    frame_period_s = 1.0 / max(0.25, fps)

    tx_frames = 0
    tx_pkts_total = 0
    tx_bytes_total = 0
    audio_pkts_sent = 0
    phy_switches = 0
    fb_count = 0
    remote_rssi = 0
    remote_snr = 0.0
    remote_loss = 0
    t0 = time.monotonic()

    def _perform_phy_switch(target_prof: PHYProfile, is_revert: bool = False) -> None:
        nonlocal active_prof, phy_switches
        if target_prof.profile_id == active_prof.profile_id:
            return
        rseq = phy_adapt.next_reconfig_seq() if phy_adapt is not None else 1
        delay_ms = max(80, int(active_prof.time_on_air_s(32) * 3000))
        rc_pkt = pack_ota(
            OTAPacket(
                pkt_type=PacketType.CTRL_RECONFIG,
                session_id=session_id,
                frame_id=tx_frames & 0xFF,
                pkt_idx=0,
                k_data=1,
                m_parity=0,
                codec_profile=cprof,
                sub_header=target_prof.profile_id,
                payload=ReconfigPayload(rseq, target_prof.profile_id, delay_ms).pack(),
                flags=PacketFlags.FB_REQ,
            ),
            cipher,
        )
        if not is_revert:
            try:
                tx_link.transmit_burst([rc_pkt, rc_pkt], expect_feedback=True)
                # Brief window for RX ACK before switching
                tx_link.recv_ota_packet(timeout_s=min(0.25, delay_ms / 1000.0))
            except Exception:
                pass
        tx_link.set_phy(target_prof)
        old_name = active_prof.name
        active_prof = target_prof
        phy_switches += 1
        if phy_adapt is not None:
            phy_adapt.commit_switch(target_prof, is_revert=is_revert)
        with state.lock:
            state.profile_name = active_prof.name
            state.phy_switches = phy_switches
        tag = "REVERT" if is_revert else "ADAPT"
        if on_log is not None:
            on_log(f"[PHY {tag}] {old_name} -> {active_prof.name}")
        if telemetry is not None:
            telemetry.log(
                frame_id=tx_frames & 0xFF,
                profile=active_prof.name,
                codec=codec,
                color=color_mode,
                width=state.width,
                height=state.height,
                event=f"PHY_{tag}:{old_name}->{active_prof.name}",
            )

    with state.lock:
        state.cur_fec = cur_fec
        state.cur_qp = cur_qp

    try:
        for idx, orig_rgb in enumerate(source_iter):
            if state.stop_event.is_set():
                break

            t_frame_start = time.monotonic()

            eff_fec_share = (0.52 * cur_fec) if is_uep else cur_fec
            goodput_bps = active_prof.effective_goodput_bps(
                ota_bytes=252,
                header_bytes=OTA_HEADER_SIZE,
                fec_ratio=eff_fec_share,
                tdd_duty=0.90,
            )
            boost = 1.5 if idx < 2 else 1.0
            total_budget = max(180, int((goodput_bps / 8.0) / max(0.25, fps) * boost))

            audio_payload = b""
            if is_av:
                audio_budget = max(36, min(110, int(total_budget * 0.16)))
                total_budget = max(160, total_budget - audio_budget)
                target_samples = int(round(frame_period_s * AUDIO_SAMPLE_RATE))
                pcm = audio_io.read_chunk(target_samples) if audio_io is not None else None
                if pcm is None:
                    pcm = generate_synthetic_voice_chunk(idx, duration_s=frame_period_s)
                audio_payload = encode_audio_chunk(pcm, max_bytes=audio_budget)

            if idx > 0:
                util = last_codec_bytes / max(1.0, float(total_budget))
                if util < 0.72 and cur_qp > 0:
                    cur_qp -= 1
                elif util > 0.96 and cur_qp < 5:
                    cur_qp += 1

            ota_burst: list[bytes] = []
            ask_fb = (fb_interval > 0) and ((idx + 1) % fb_interval == 0)
            has_audio_pkt = bool(audio_payload)

            if not is_uep:
                enc = active_enc.encode_frame(
                    orig_rgb,
                    max_bytes_budget=total_budget,
                    qp_override=cur_qp,
                    max_packets=12,
                )
                data_pkts = enc.packets
                k_data = len(data_pkts)
                m_par = 0
                if cur_fec > 0.0 and k_data > 0:
                    m_par = max(1, min(15 - k_data, int(math.ceil(k_data * cur_fec / max(0.1, 1.0 - cur_fec)))))
                par_pkts = fec.encode(data_pkts, m_par) if m_par > 0 else []
                total_b = k_data + m_par + (1 if has_audio_pkt else 0)
                fid = enc.frame_id
                last_codec_bytes = enc.total_bytes

                seq_i = 0
                for p_idx, pl in enumerate(data_pkts):
                    fl = PacketFlags.KEY_SYNC if p_idx == 0 else PacketFlags.NONE
                    if ask_fb and seq_i == total_b - 1:
                        fl |= PacketFlags.FB_REQ
                    ota_burst.append(
                        pack_ota(OTAPacket(PacketType.DATA_BASE, session_id, fid, p_idx, k_data, m_par, cprof, cur_qp, pl, fl), cipher)
                    )
                    seq_i += 1
                for j, ppl in enumerate(par_pkts):
                    p_idx = k_data + j
                    fl = PacketFlags.FB_REQ if (ask_fb and seq_i == total_b - 1) else PacketFlags.NONE
                    ota_burst.append(
                        pack_ota(OTAPacket(PacketType.FEC_PARITY, session_id, fid, p_idx, k_data, m_par, cprof, cur_qp, ppl, fl), cipher)
                    )
                    seq_i += 1
                if has_audio_pkt:
                    fl = PacketFlags.FB_REQ if (ask_fb and seq_i == total_b - 1) else PacketFlags.NONE
                    ota_burst.append(
                        pack_ota(OTAPacket(PacketType.DATA_AUDIO, session_id, fid, 0, 1, 0, cprof, 0, audio_payload, fl), cipher)
                    )
                    audio_pkts_sent += 1
            else:
                base_b = int(total_budget * 0.52)
                enh_b = max(0, total_budget - base_b)
                enc_w = active_enc.encode_frame(
                    orig_rgb,
                    base_budget_bytes=base_b,
                    enh_budget_bytes=enh_b,
                    qp_override=cur_qp,
                    max_base_packets=12,
                    max_enh_packets=12,
                )
                base_pkts = enc_w.base_packets
                enh_pkts = enc_w.enh_packets
                k_base = len(base_pkts)
                k_enh = len(enh_pkts)
                m_base = 0
                if cur_fec > 0.0 and k_base > 0:
                    m_base = max(1, min(15 - k_base, int(math.ceil(k_base * cur_fec / max(0.1, 1.0 - cur_fec)))))
                base_par = fec.encode(base_pkts, m_base) if m_base > 0 else []
                total_b = k_base + m_base + k_enh + (1 if has_audio_pkt else 0)
                fid = enc_w.frame_id
                last_codec_bytes = enc_w.total_bytes

                seq_i = 0
                for p_idx, pl in enumerate(base_pkts):
                    fl = PacketFlags.KEY_SYNC if p_idx == 0 else PacketFlags.NONE
                    if ask_fb and seq_i == total_b - 1:
                        fl |= PacketFlags.FB_REQ
                    ota_burst.append(
                        pack_ota(OTAPacket(PacketType.DATA_BASE, session_id, fid, p_idx, k_base, m_base, cprof, cur_qp, pl, fl), cipher)
                    )
                    seq_i += 1
                for j, ppl in enumerate(base_par):
                    p_idx = k_base + j
                    fl = PacketFlags.FB_REQ if (ask_fb and seq_i == total_b - 1) else PacketFlags.NONE
                    ota_burst.append(
                        pack_ota(OTAPacket(PacketType.FEC_PARITY, session_id, fid, p_idx, k_base, m_base, cprof, cur_qp, ppl, fl), cipher)
                    )
                    seq_i += 1
                for e_idx, epl in enumerate(enh_pkts):
                    fl = PacketFlags.FB_REQ if (ask_fb and seq_i == total_b - 1) else PacketFlags.NONE
                    ota_burst.append(
                        pack_ota(OTAPacket(PacketType.DATA_ENH, session_id, fid, e_idx, k_enh, 0, cprof, cur_qp, epl, fl), cipher)
                    )
                    seq_i += 1
                if has_audio_pkt:
                    fl = PacketFlags.FB_REQ if (ask_fb and seq_i == total_b - 1) else PacketFlags.NONE
                    ota_burst.append(
                        pack_ota(OTAPacket(PacketType.DATA_AUDIO, session_id, fid, 0, 1, 0, cprof, 0, audio_payload, fl), cipher)
                    )
                    audio_pkts_sent += 1

            if state.stop_event.is_set():
                break

            if ota_burst:
                tx_link.transmit_burst(ota_burst, expect_feedback=ask_fb)
                tx_pkts_total += len(ota_burst)
                tx_bytes_total += sum(len(x) for x in ota_burst)
            tx_frames += 1

            # Wait for remote RX CTRL_FB inside TDD window
            if ask_fb and not state.stop_event.is_set():
                fb_wait = max(0.08, active_prof.time_on_air_s(24) * 3.0 + 0.06)
                fb_rx = tx_link.recv_ota_packet(timeout_s=fb_wait)
                got_valid_fb = False
                if fb_rx is not None:
                    try:
                        fb_ota, _ = unpack_ota(fb_rx.raw, cipher)
                        if fb_ota.pkt_type == PacketType.CTRL_FB and fb_ota.session_id == session_id:
                            fb = FeedbackPayload.unpack(fb_ota.payload)
                            got_valid_fb = True
                            fb_count += 1
                            remote_rssi = fb.rssi_dbm
                            remote_snr = fb.snr_x4 / 4.0
                            remote_loss = fb.loss_pct
                            if fec_init > 0.0:
                                target_f = min(0.50, max(0.15, (fb.loss_pct / 100.0) * 2.0 + 0.12))
                                cur_fec = 0.65 * cur_fec + 0.35 * target_f
                            if phy_adapt is not None:
                                target_prof = phy_adapt.on_feedback(remote_snr, remote_loss)
                                if target_prof is not None:
                                    _perform_phy_switch(target_prof, is_revert=False)
                    except ValueError:
                        pass
                if not got_valid_fb and phy_adapt is not None:
                    rev_prof = phy_adapt.on_feedback_missed()
                    if rev_prof is not None:
                        _perform_phy_switch(rev_prof, is_revert=True)

            el = max(0.05, time.monotonic() - t0)
            kbps = (tx_bytes_total * 8.0 / el) / 1000.0
            fps_real = tx_frames / el

            with state.lock:
                state.latest_rgb = orig_rgb
                state.tx_history[fid] = orig_rgb
                if len(state.tx_history) > 32:
                    del state.tx_history[next(iter(state.tx_history))]
                state.tx_frames = tx_frames
                state.tx_pkts_total = tx_pkts_total
                state.tx_bytes_total = tx_bytes_total
                state.last_codec_bytes = last_codec_bytes
                state.cur_qp = cur_qp
                state.cur_fec = cur_fec
                state.last_kbps = kbps
                state.last_fps = fps_real
                state.fb_count = fb_count
                state.remote_rssi = remote_rssi
                state.remote_snr = remote_snr
                state.remote_loss = remote_loss
                state.audio_pkts_sent = audio_pkts_sent
                temp_c = state.temp_c
                duty = state.duty_cycle_pct
                crc_err = state.crc_errors
                tx_drp = state.tx_drops

            if telemetry is not None:
                telemetry.log(
                    frame_id=fid,
                    profile=active_prof.name,
                    codec=codec,
                    color=color_mode,
                    width=state.width,
                    height=state.height,
                    codec_bytes=last_codec_bytes,
                    audio_bytes=len(audio_payload),
                    ota_pkts=len(ota_burst),
                    rssi_dbm=remote_rssi if fb_count > 0 else "",
                    snr_db=f"{remote_snr:.2f}" if fb_count > 0 else "",
                    loss_pct=remote_loss if fb_count > 0 else "",
                    qp=cur_qp,
                    fec_ratio=f"{cur_fec:.3f}",
                    fps=f"{fps_real:.2f}",
                    kbps=f"{kbps:.2f}",
                    temp_c=f"{temp_c:.1f}",
                    duty_cycle_pct=duty,
                    crc_errors=crc_err,
                    tx_drops=tx_drp,
                )

            if on_log is not None and (tx_frames == 1 or tx_frames % 5 == 0):
                on_log(
                    f"[TX F{tx_frames:04d} {active_prof.name}] pkts={len(ota_burst):2d} bytes={last_codec_bytes:4d} "
                    f"QP={cur_qp} FEC={cur_fec*100:4.0f}% | {kbps:4.1f} kbps {fps_real:4.2f} fps | "
                    f"RX_FB({fb_count}): RSSI={remote_rssi}dBm SNR={remote_snr:+.1f}dB Loss={remote_loss}% | "
                    f"T={temp_c:.0f}C DC={duty}%"
                )

            if on_frame is not None and not on_frame(orig_rgb):
                state.stop_event.set()
                break

            rem = frame_period_s - (time.monotonic() - t_frame_start)
            if rem > 0.005:
                state.stop_event.wait(rem)
    finally:
        if audio_io is not None:
            audio_io.close()
        close_fn = getattr(source_iter, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


def main() -> None:
    p = argparse.ArgumentParser(description="VoLoRa Standalone Transmitter (PC-TX + Heltec V4.3)")
    p.add_argument("--list-ports", action="store_true", help="Lista portas USB/seriais e sai")
    p.add_argument("--port", type=str, default=None, help="Porta serial da Heltec TX (ex: COM3 ou /dev/ttyACM0)")
    p.add_argument("--source", type=str, default="webcam", help="webcam | drone | talking | fast | video.mp4/.gif")
    p.add_argument("--camera", type=int, default=0, help="Índice da webcam (quando --source webcam)")
    p.add_argument(
        "--codec",
        choices=list(CODEC_CLI_CHOICES),
        default="compact",
        help="dct | dct_uep | klt (Switched KLT-UEP) | wavelet | compact | neural (RVQ-3) | av (atalho compact+audio)",
    )
    p.add_argument("--audio", action="store_true", help="Ativa canal de voz 8 kHz (AV) em QUALQUER modo de CODEC")
    p.add_argument("--roi", action="store_true", help="Ativa priorização por Região de Interesse (ROI) no encoder")
    p.add_argument("--crypto-key", type=str, default=None, help="Opcional: senha p/ criptografia ChaCha20 ponta a ponta")
    p.add_argument("--profile", choices=list(PROFILES.keys()), default="P0_SF5_BW500")
    p.add_argument("--fps", type=float, default=5.0, help="FPS alvo")
    p.add_argument("--frames", type=int, default=0, help="Limite de frames (0 = infinito até Ctrl+C / Q)")
    p.add_argument("--width", type=int, default=160, help="Largura de saída (ajustada para múltiplo de 16, máx 240)")
    p.add_argument("--height", type=int, default=112, help="Altura de saída (ajustada para múltiplo de 16, máx 240)")
    p.add_argument(
        "--fit",
        choices=["crop", "letterbox", "stretch"],
        default="crop",
        help="Como ajustar entrada de qualquer dimensão (crop | letterbox | stretch)",
    )
    p.add_argument(
        "--color",
        choices=["ycbcr420", "gray"],
        default="ycbcr420",
        help="Escala de cor transmitida: ycbcr420 (colorido) ou gray (P&B, economiza ~25%% de banda)",
    )
    p.add_argument("--fec", type=float, default=0.30, help="Redundância FEC inicial (0.0 desativa)")
    p.add_argument("--power", type=int, default=2, help="Drive SX1262 em dBm (-9..16; bancada <= 4, campo até 16)")
    p.add_argument("--fem-bypass", action="store_true", help="Desliga PA externo KCT8103L (bancada muito próxima)")
    p.add_argument("--session-id", type=int, default=0x77, help="ID de sessão 0..255 (deve bater com o RX)")
    p.add_argument("--sync-word", type=lambda x: int(x, 0), default=0x12, help="LoRa Sync Word (ex: 0x12)")
    p.add_argument("--fb-interval", type=int, default=3, help="Pede feedback TDD CTRL_FB a cada N frames")
    p.add_argument(
        "--adapt-profiles",
        type=str,
        default=None,
        help="Lista separada por vírgula de perfis permitidos p/ troca dinâmica (ex: P0_SF5_BW500,P1_SF6_BW500,P2_SF7_BW500)",
    )
    p.add_argument("--log-csv", type=str, default=None, help="Opcional: grava telemetria por frame em CSV")
    p.add_argument("--preview", action="store_true", help="Abre janela local de preview do vídeo enviado (OpenCV)")
    args = p.parse_args()

    if args.list_ports:
        list_serial_ports()
        return
    if not args.port:
        p.error("Informe --port (use --list-ports para descobrir a porta da Heltec V4.3).")

    width = snap_dim_16(args.width)
    height = snap_dim_16(args.height)
    prof = PROFILES[args.profile]
    state = TxState(
        width=width,
        height=height,
        profile_name=prof.name,
        codec_name=f"{args.codec.upper()} ({args.color})",
        cur_fec=args.fec,
    )

    def on_telem(t: ModemTelemetry) -> None:
        with state.lock:
            state.temp_c = t.temp_c
            state.duty_cycle_pct = t.duty_cycle_pct
            state.crc_errors = t.crc_errors
            state.tx_drops = t.tx_drops

    adapt_ctrl = None
    if args.adapt_profiles:
        allowed = [s.strip() for s in args.adapt_profiles.split(",") if s.strip()]
        adapt_ctrl = PhyAdaptationController(prof, allowed_profiles=allowed, enabled=True)

    telem_logger = TelemetryLogger(args.log_csv, role="tx") if args.log_csv else None

    tx_link = HeltecSerialLink(
        port=args.port,
        on_telemetry=on_telem,
        sync_word=args.sync_word,
        tx_power_override=args.power,
        fem_pa_en=not args.fem_bypass,
    )

    cv2_mod = None
    if args.preview:
        try:
            import cv2 as _cv2  # type: ignore
            cv2_mod = _cv2
        except ImportError:
            print("[WARN] --preview requer opencv-python; continuando apenas no terminal.")

    def on_frame_preview(orig_rgb: np.ndarray) -> bool:
        if cv2_mod is None:
            return True
        bgr = cv2_mod.cvtColor(orig_rgb, cv2_mod.COLOR_RGB2BGR)
        bgr_big = cv2_mod.resize(bgr, (width * 3, height * 3), interpolation=cv2_mod.INTER_NEAREST)
        cv2_mod.imshow("VoLoRa TX Preview (Q para sair)", bgr_big)
        return (cv2_mod.waitKey(1) & 0xFF) not in (ord("q"), ord("Q"), 27)

    try:
        pong = tx_link.ping(timeout_s=2.5)
        print(f"[TX] Heltec V4.{pong.hw_rev - 40} OK | radio_ok={pong.radio_ok} | tx_queue={pong.tx_queue_depth}")
        if not pong.radio_ok:
            raise RuntimeError("SX1262 reportou radio_ok=False! Verifique o firmware / pinos V4.3.")

        tx_link.set_phy(prof)
        print(
            f"[TX] PHY={prof.name} (915.25 MHz, SF{prof.sf}, BW{prof.bw_hz//1000} kHz, "
            f"SX={args.power} dBm, FEM_PA={'OFF' if args.fem_bypass else 'ON'}) | "
            f"Codec={args.codec.upper()} | Session=0x{args.session_id:02X}"
        )
        print("[TX] Transmitindo vídeo... (Ctrl+C para encerrar)")

        tx_loop(
            tx_link=tx_link,
            state=state,
            prof=prof,
            source=args.source,
            camera_index=args.camera,
            codec=args.codec,
            fps=args.fps,
            max_frames=args.frames,
            fec_init=args.fec,
            session_id=args.session_id,
            fb_interval=args.fb_interval,
            fit_mode=args.fit,
            color_mode=args.color,
            enable_audio=args.audio,
            enable_roi=args.roi,
            crypto_key=args.crypto_key,
            phy_adapt=adapt_ctrl,
            telemetry=telem_logger,
            on_frame=on_frame_preview if cv2_mod is not None else None,
            on_log=print,
        )
    except KeyboardInterrupt:
        state.stop_event.set()
        print("\n[TX] Encerrado pelo usuário.")
    finally:
        state.stop_event.set()
        if telem_logger is not None:
            telem_logger.close()
        if cv2_mod is not None:
            cv2_mod.destroyAllWindows()
        tx_link.close()


if __name__ == "__main__":
    main()
