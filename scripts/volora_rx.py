#!/usr/bin/env python3
"""VoLoRa Standalone Receiver (PC-RX + 1x Heltec WiFi LoRa 32 V4.3 R2).

Roda em um computador dedicado como RECEPTOR de vídeo sobre LoRa 915 MHz.
No outro computador, rode `scripts/volora_tx.py`.

Recursos:
  - Detecta automaticamente o codec pelo cabeçalho OTA (0x01 Classic-DCT ou 0x03 Wavelet-UEP)!
  - Aplica De-FEC Cauchy Reed-Solomon em GF(2^8) e exibe o vídeo ao vivo (OpenCV ou Tkinter).
  - Envia feedback TDD (CTRL_FB com RSSI, SNR e % de perda) de volta para o PC-TX.
  - Opcionalmente grava o vídeo recebido em GIF (--save-gif).

Exemplos de uso:
  # Descobrir porta USB-C da Heltec V4.3:
  python scripts/volora_rx.py --list-ports

  # Receber vídeo em SF5 / 500 kHz com janela ao vivo:
  python scripts/volora_rx.py --port COM4 --profile P0_SF5_BW500

  # Receber e gravar em GIF (bancada muito próxima -> --fem-bypass opcional no CTRL_FB):
  python scripts/volora_rx.py --port /dev/ttyACM0 --profile P2_SF7_BW500 --save-gif recebido.gif
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from volora.audio_codec import LiveAudioIO, decode_audio_chunk
from volora.codec_registry import DecoderPool, SPEC_BY_PROFILE
from volora.crypto import make_cipher, pack_ota, unpack_ota
from volora.fec import SystematicRSFEC
from volora.media import format_output_frame, list_serial_ports, snap_dim_16
from volora.modem_serial import HeltecSerialLink, ModemTelemetry
from volora.phy import PROFILES
from volora.phy_adapt import profile_by_id
from volora.pipeline import compute_psnr, compute_ssim
from volora.protocol import (
    CodecProfile,
    FeedbackPayload,
    OTAPacket,
    PacketFlags,
    PacketType,
    ReconfigPayload,
)
from volora.telemetry import TelemetryLogger


@dataclass
class RxDisplayState:
    width: int
    height: int
    profile_name: str
    lock: threading.Lock = field(default_factory=threading.Lock)
    stop_event: threading.Event = field(default_factory=threading.Event)

    latest_rgb: np.ndarray | None = None
    active_codec: str = "AGUARDANDO..."
    rx_frames: int = 0
    rx_pkts: int = 0
    fec_recovered: int = 0
    base_unrecovered: int = 0
    enh_lost: int = 0
    fb_sent: int = 0
    last_rssi: float = 0.0
    last_snr: float = 0.0
    last_kbps: float = 0.0
    last_fps: float = 0.0
    rx_temp_c: float = 0.0
    crc_errors: int = 0
    crypto_errors: int = 0
    rx_audio_pkts: int = 0
    phy_switches: int = 0
    last_psnr: float = 0.0
    last_ssim: float = 0.0
    recorded: list[tuple[np.ndarray, str]] = field(default_factory=list)
    recorded_pairs: list[tuple[np.ndarray, np.ndarray, str]] = field(default_factory=list)


def render_rx_hud(state: RxDisplayState, scale: int = 4) -> np.ndarray:
    with state.lock:
        img = state.latest_rgb
        hud1 = (
            f"VoLoRa RX | {state.profile_name} | {state.active_codec} | "
            f"F:{state.rx_frames} PKTS:{state.rx_pkts} T:{state.rx_temp_c:.0f}C"
        )
        hud2 = (
            f"RSSI:{state.last_rssi:.1f}dBm SNR:{state.last_snr:+.1f}dB | "
            f"{state.last_kbps:.1f} kbps {state.last_fps:.1f} fps | "
            f"FEC rec:{state.fec_recovered} FB:{state.fb_sent}"
        )

    w, h = state.width, state.height
    sw, sh = w * scale, h * scale
    hud_h = 42
    if img is None:
        img = np.zeros((h, w, 3), dtype=np.uint8)

    pil_rx = Image.fromarray(img).resize((sw, sh), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (sw, sh + hud_h), (11, 15, 22))
    canvas.paste(pil_rx, (0, hud_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), hud1, fill=(110, 235, 175))
    draw.text((8, 22), hud2, fill=(225, 232, 240))
    return np.asarray(canvas, dtype=np.uint8)


def rx_loop(
    rx_link: HeltecSerialLink,
    state: RxDisplayState,
    session_id: int,
    profile_id: int,
    burst_timeout_s: float,
    enable_fb: bool,
    save_gif: bool,
    max_gif_frames: int = 600,
    out_color: str = "auto",
    out_width: int | None = None,
    out_height: int | None = None,
    allow_phy_reconfig: bool = True,
    allowed_phy_ids: set[int] | None = None,
    telemetry: TelemetryLogger | None = None,
    on_log=None,
    ref_tx_state=None,
    crypto_key: str | None = None,
) -> None:
    fec = SystematicRSFEC()
    dec_pool = DecoderPool(width=state.width, height=state.height, enable_deblock=True)
    cipher = make_cipher(crypto_key)
    audio_io: LiveAudioIO | None = None
    audio_seen = False
    crypto_warned = False

    active_profile_id = profile_id
    active_burst_timeout = burst_timeout_s
    last_reconfig_seq = -1

    cur_fid: int | None = None
    last_finalized_fid: int | None = None
    cur_cprof: int = int(CodecProfile.WAVELET_COMPACT)
    base_map: dict[int, bytes] = {}
    enh_map: dict[int, bytes] = {}
    k_base = 0
    m_base = 0
    k_enh = 0
    fb_requested = False
    last_pkt_t = time.monotonic()

    win_expected = 0
    win_received = 0
    win_fec_rec = 0
    rx_bytes_total = 0
    rx_audio_bytes_frame = 0
    t_first_rx: float | None = None
    last_rssi = -80.0
    last_snr = 5.0

    def finalize_frame() -> None:
        nonlocal cur_fid, last_finalized_fid, base_map, enh_map, k_base, m_base, k_enh, fb_requested
        nonlocal win_expected, win_received, win_fec_rec, t_first_rx, rx_audio_bytes_frame

        if cur_fid is None:
            return
        fid = cur_fid

        rec_list, n_rec = fec.decode(k_base, m_base, base_map)
        valid_base = [p for p in rec_list if p is not None]
        unrec = max(0, k_base - len(valid_base))
        enh_ordered = [enh_map[i] for i in sorted(enh_map)]

        rx_rgb, cname, is_uep = dec_pool.decode(cur_cprof, valid_base, enh_ordered)
        enh_drop = max(0, k_enh - len(enh_ordered)) if is_uep else 0
        if rx_audio_bytes_frame > 0 or audio_seen:
            cname = f"{cname}+AV"

        if out_color != "auto" or (out_width is not None and out_height is not None):
            rx_rgb = format_output_frame(rx_rgb, out_width=out_width, out_height=out_height, color_mode=out_color)  # type: ignore[arg-type]

        now = time.monotonic()
        if t_first_rx is None:
            t_first_rx = now
        elapsed = max(0.05, now - t_first_rx)
        cur_kbps = (rx_bytes_total * 8.0 / elapsed) / 1000.0

        win_expected += k_base + m_base + k_enh
        win_received += len(base_map) + len(enh_ordered)
        win_fec_rec += n_rec

        psnr_val: float | None = None
        ssim_val: float | None = None
        ref_orig: np.ndarray | None = None
        if ref_tx_state is not None:
            with ref_tx_state.lock:
                ref_orig = ref_tx_state.tx_history.get(fid)
            if ref_orig is not None and ref_orig.shape == rx_rgb.shape:
                psnr_val = compute_psnr(ref_orig, rx_rgb)
                ssim_val = compute_ssim(ref_orig, rx_rgb)

        with state.lock:
            state.rx_frames += 1
            state.active_codec = cname
            state.fec_recovered += n_rec
            state.base_unrecovered += unrec
            state.enh_lost += enh_drop
            state.height, state.width = rx_rgb.shape[:2]
            state.latest_rgb = rx_rgb
            state.last_rssi = last_rssi
            state.last_snr = last_snr
            state.last_fps = state.rx_frames / elapsed
            state.last_kbps = cur_kbps
            if psnr_val is not None:
                state.last_psnr = psnr_val
            if ssim_val is not None:
                state.last_ssim = ssim_val
            temp_c = state.rx_temp_c
            crc_err = state.crc_errors
            prof_name = state.profile_name
            cur_fps = state.last_fps
            if save_gif and len(state.recorded) < max_gif_frames:
                hud = f"F{fid:03d} {cname} RSSI:{last_rssi:.0f} SNR:{last_snr:+.1f}"
                if psnr_val is not None:
                    hud += f" PSNR:{psnr_val:.1f}dB"
                state.recorded.append((rx_rgb.copy(), hud))
                if ref_orig is not None and len(state.recorded_pairs) < max_gif_frames:
                    state.recorded_pairs.append((ref_orig.copy(), rx_rgb.copy(), hud))

        loss_pct_frame = int(round(100.0 * max(0, win_expected - win_received) / max(1, win_expected)))
        if telemetry is not None:
            telemetry.log(
                frame_id=fid,
                profile=prof_name,
                codec=cname,
                color=out_color,
                width=rx_rgb.shape[1],
                height=rx_rgb.shape[0],
                codec_bytes=sum(len(p) for p in valid_base) + sum(len(p) for p in enh_ordered),
                audio_bytes=rx_audio_bytes_frame,
                ota_pkts=len(base_map) + len(enh_ordered),
                rssi_dbm=f"{last_rssi:.1f}",
                snr_db=f"{last_snr:.2f}",
                loss_pct=loss_pct_frame,
                fec_recovered=n_rec,
                base_unrecovered=unrec,
                enh_lost=enh_drop,
                psnr_db=f"{psnr_val:.2f}" if psnr_val is not None else "",
                fps=f"{cur_fps:.2f}",
                kbps=f"{cur_kbps:.2f}",
                temp_c=f"{temp_c:.1f}",
                crc_errors=crc_err,
            )

        if fb_requested and enable_fb:
            fb_payload = FeedbackPayload(
                last_frame_id=fid,
                rssi_dbm=int(round(last_rssi)),
                snr_x4=int(round(last_snr * 4.0)),
                loss_pct=loss_pct_frame,
                fec_recovered=min(255, win_fec_rec),
                suggested_phy=active_profile_id,
                rx_goodput_bps=int(cur_kbps * 1000),
            )
            fb_pkt = OTAPacket(
                pkt_type=PacketType.CTRL_FB,
                session_id=session_id,
                frame_id=fid,
                pkt_idx=0,
                k_data=1,
                m_parity=0,
                codec_profile=cur_cprof,
                sub_header=0,
                payload=fb_payload.pack(),
            )
            try:
                rx_link.send_ota_packet(pack_ota(fb_pkt, cipher), timeout_s=1.0)
                with state.lock:
                    state.fb_sent += 1
            except Exception:
                pass
            win_expected = 0
            win_received = 0
            win_fec_rec = 0

        last_finalized_fid = fid
        cur_fid = None
        base_map = {}
        enh_map = {}
        k_base = m_base = k_enh = 0
        rx_audio_bytes_frame = 0
        fb_requested = False

    try:
        while not state.stop_event.is_set():
            res = rx_link.recv_ota_packet(timeout_s=0.04)
            now = time.monotonic()

            if res is None:
                if cur_fid is not None and (now - last_pkt_t) >= active_burst_timeout:
                    finalize_frame()
                continue

            try:
                pkt, crypto_missing = unpack_ota(res.raw, cipher)
            except ValueError:
                continue
            if crypto_missing:
                with state.lock:
                    state.crypto_errors += 1
                if not crypto_warned:
                    crypto_warned = True
                    if on_log is not None:
                        on_log("[RX CRYPTO] Pacote criptografado recebido sem chave! Informe --crypto-key.")
                continue
            if pkt.session_id != session_id or pkt.pkt_type == PacketType.CTRL_FB:
                continue

            # Synchronized Dynamic PHY Reconfiguration from TX!
            if pkt.pkt_type == PacketType.CTRL_RECONFIG:
                if not allow_phy_reconfig:
                    continue
                try:
                    rc = ReconfigPayload.unpack(pkt.payload)
                except Exception:
                    continue
                if rc.reconfig_seq == last_reconfig_seq:
                    continue
                if allowed_phy_ids is not None and rc.target_phy_id not in allowed_phy_ids:
                    continue
                target_prof = profile_by_id(rc.target_phy_id)
                if target_prof is None:
                    continue
                last_reconfig_seq = rc.reconfig_seq
                # Send ACK CTRL_FB before switching radio!
                if enable_fb:
                    ack_fb = pack_ota(
                        OTAPacket(
                            pkt_type=PacketType.CTRL_FB,
                            session_id=session_id,
                            frame_id=pkt.frame_id,
                            pkt_idx=0,
                            k_data=1,
                            m_parity=0,
                            codec_profile=pkt.codec_profile,
                            sub_header=rc.reconfig_seq,
                            payload=FeedbackPayload(
                                last_frame_id=pkt.frame_id,
                                rssi_dbm=int(round(res.rssi_dbm)),
                                snr_x4=int(round(res.snr_db * 4.0)),
                                loss_pct=0,
                                fec_recovered=0,
                                suggested_phy=target_prof.profile_id,
                                rx_goodput_bps=0,
                            ).pack(),
                        ),
                        cipher,
                    )
                    try:
                        rx_link.send_ota_packet(ack_fb, timeout_s=0.8)
                    except Exception:
                        pass
                try:
                    rx_link.set_phy(target_prof)
                    active_profile_id = target_prof.profile_id
                    active_burst_timeout = max(0.18, target_prof.time_on_air_s(255) * 3.2)
                    with state.lock:
                        old_p = state.profile_name
                        state.profile_name = target_prof.name
                        state.phy_switches += 1
                    if on_log is not None:
                        on_log(f"[RX PHY SWITCH] {old_p} -> {target_prof.name}")
                    if telemetry is not None:
                        telemetry.log(
                            frame_id=pkt.frame_id,
                            profile=target_prof.name,
                            event=f"PHY_SWITCH:{old_p}->{target_prof.name}",
                        )
                except Exception as exc:
                    if on_log is not None:
                        on_log(f"[WARN] Falha ao trocar PHY RX para {target_prof.name}: {exc}")
                continue

            # Audio packets are independent of video frame finalization -> process immediately!
            if pkt.pkt_type == PacketType.DATA_AUDIO:
                audio_seen = True
                rx_audio_bytes_frame += len(pkt.payload)
                rx_bytes_total += len(pkt.payload)
                if audio_io is None:
                    audio_io = LiveAudioIO(mode="rx")
                pcm = decode_audio_chunk(pkt.payload)
                audio_io.play_chunk(pcm)
                with state.lock:
                    state.rx_pkts += 1
                    state.rx_audio_pkts += 1
                if (pkt.flags & PacketFlags.FB_REQ) and cur_fid is not None:
                    fb_requested = True
                    finalize_frame()
                continue

            # Ignore trailing redundant parity/duplicate packets for an already-finalized frame
            if cur_fid is None and pkt.frame_id == last_finalized_fid:
                continue

            if cur_fid is not None and pkt.frame_id != cur_fid:
                finalize_frame()

            if cur_fid is None:
                cur_fid = pkt.frame_id
                cur_cprof = pkt.codec_profile

            last_pkt_t = now
            last_rssi = res.rssi_dbm
            last_snr = res.snr_db
            rx_bytes_total += len(pkt.payload)
            with state.lock:
                state.rx_pkts += 1

            if pkt.pkt_type in (PacketType.DATA_BASE, PacketType.FEC_PARITY):
                k_base = pkt.k_data
                m_base = pkt.m_parity
                base_map[pkt.pkt_idx] = pkt.payload
            elif pkt.pkt_type == PacketType.DATA_ENH:
                k_enh = pkt.k_data
                enh_map[pkt.pkt_idx] = pkt.payload

            if pkt.flags & PacketFlags.FB_REQ:
                fb_requested = True

            # FB_REQ is always set on the LAST packet of the TX burst -> finalize immediately
            base_decodable = (k_base > 0 and len(base_map) >= k_base)
            spec = SPEC_BY_PROFILE.get(int(cur_cprof))
            is_scalable = spec.is_uep if spec is not None else True
            audio_done = (not audio_seen) or (rx_audio_bytes_frame > 0)
            if fb_requested:
                finalize_frame()
            elif not is_scalable and base_decodable and audio_done:
                finalize_frame()
            elif is_scalable and base_decodable and (k_enh > 0 and len(enh_map) >= k_enh) and audio_done:
                finalize_frame()

        if cur_fid is not None:
            finalize_frame()
    finally:
        if audio_io is not None:
            audio_io.close()


def run_rx_display(state: RxDisplayState, scale: int = 4) -> None:
    try:
        import cv2  # type: ignore
        win_name = "VoLoRa RX Live — Video over LoRa 915 MHz (Q para sair)"
        while not state.stop_event.is_set():
            rgb = render_rx_hud(state, scale=scale)
            cv2.imshow(win_name, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if (cv2.waitKey(35) & 0xFF) in (ord("q"), ord("Q"), 27):
                state.stop_event.set()
                break
        cv2.destroyAllWindows()
        return
    except ImportError:
        pass

    try:
        import tkinter as tk
        from PIL import ImageTk

        root = tk.Tk()
        root.title("VoLoRa RX Live — Video over LoRa 915 MHz")
        lbl = tk.Label(root, bg="#0b0f16")
        lbl.pack()
        photo_ref = [None]

        def on_close() -> None:
            state.stop_event.set()
            root.destroy()

        root.protocol("WM_DELETE_WINDOW", on_close)

        def refresh() -> None:
            if state.stop_event.is_set():
                root.destroy()
                return
            rgb = render_rx_hud(state, scale=scale)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            photo_ref[0] = photo
            lbl.configure(image=photo)
            root.after(45, refresh)

        root.after(45, refresh)
        root.mainloop()
    except Exception as exc:
        print(f"[INFO] Janela gráfica indisponível ({exc}); rodando em modo console.")
        run_rx_console(state)


def run_rx_console(state: RxDisplayState) -> None:
    last_print = 0.0
    while not state.stop_event.is_set():
        now = time.monotonic()
        if now - last_print >= 1.0:
            last_print = now
            with state.lock:
                print(
                    f"[RX] F={state.rx_frames:4d} PKTS={state.rx_pkts:5d} ({state.active_codec}) | "
                    f"RSSI={state.last_rssi:5.1f}dBm SNR={state.last_snr:+4.1f}dB | "
                    f"{state.last_kbps:4.1f} kbps {state.last_fps:4.2f} fps | "
                    f"FEC_rec={state.fec_recovered} FB_sent={state.fb_sent} T={state.rx_temp_c:.1f}C"
                )
        time.sleep(0.08)


def main() -> None:
    p = argparse.ArgumentParser(description="VoLoRa Standalone Receiver (PC-RX + Heltec V4.3)")
    p.add_argument("--list-ports", action="store_true", help="Lista portas USB/seriais e sai")
    p.add_argument("--port", type=str, default=None, help="Porta serial da Heltec RX (ex: COM4 ou /dev/ttyACM0)")
    p.add_argument("--profile", choices=list(PROFILES.keys()), default="P0_SF5_BW500")
    p.add_argument("--width", type=int, default=160, help="Largura inicial do decoder (auto-detectada pelo cabeçalho)")
    p.add_argument("--height", type=int, default=112, help="Altura inicial do decoder (auto-detectada pelo cabeçalho)")
    p.add_argument("--out-width", type=int, default=None, help="Largura opcional de saída/exibição (qualquer dimensão)")
    p.add_argument("--out-height", type=int, default=None, help="Altura opcional de saída/exibição (qualquer dimensão)")
    p.add_argument(
        "--color",
        choices=["auto", "ycbcr420", "gray"],
        default="auto",
        help="Escala de cor na saída RX: auto (segue o TX), ycbcr420 ou gray (força P&B)",
    )
    p.add_argument("--session-id", type=int, default=0x77, help="ID de sessão 0..255 (deve bater com o TX)")
    p.add_argument("--sync-word", type=lambda x: int(x, 0), default=0x12, help="LoRa Sync Word (ex: 0x12)")
    p.add_argument("--power", type=int, default=2, help="Drive SX1262 p/ envio de CTRL_FB (-9..16)")
    p.add_argument("--fem-bypass", action="store_true", help="Desliga PA externo ao enviar CTRL_FB")
    p.add_argument("--no-fb", action="store_true", help="Modo somente-escuta (não envia CTRL_FB de volta)")
    p.add_argument("--scale", type=int, default=4, help="Zoom da janela ao vivo")
    p.add_argument("--headless", action="store_true", help="Sem janela gráfica (apenas logs no terminal)")
    p.add_argument("--no-reconfig", action="store_true", help="Ignora comandos CTRL_RECONFIG de troca dinâmica de PHY")
    p.add_argument("--crypto-key", type=str, default=None, help="Opcional: senha ChaCha20 (deve bater com o TX)")
    p.add_argument("--log-csv", type=str, default=None, help="Opcional: grava telemetria RX por frame em CSV")
    p.add_argument("--save-gif", type=str, default=None, help="Opcional: grava o vídeo recebido em GIF")
    args = p.parse_args()

    if args.list_ports:
        list_serial_ports()
        return
    if not args.port:
        p.error("Informe --port (use --list-ports para descobrir a porta da Heltec V4.3).")

    prof = PROFILES[args.profile]
    init_w = snap_dim_16(args.width)
    init_h = snap_dim_16(args.height)
    state = RxDisplayState(width=init_w, height=init_h, profile_name=prof.name)

    def on_telem(t: ModemTelemetry) -> None:
        with state.lock:
            state.rx_temp_c = t.temp_c
            state.crc_errors = t.crc_errors

    telem_logger = TelemetryLogger(args.log_csv, role="rx") if args.log_csv else None

    rx_link = HeltecSerialLink(
        port=args.port,
        on_telemetry=on_telem,
        sync_word=args.sync_word,
        tx_power_override=args.power,
        fem_pa_en=not args.fem_bypass,
    )

    try:
        pong = rx_link.ping(timeout_s=2.5)
        print(f"[RX] Heltec V4.{pong.hw_rev - 40} OK | radio_ok={pong.radio_ok}")
        if not pong.radio_ok:
            raise RuntimeError("SX1262 reportou radio_ok=False! Verifique o firmware / pinos V4.3.")

        rx_link.set_phy(prof)
        print(
            f"[RX] Escutando em {prof.name} (915.25 MHz, SF{prof.sf}, BW{prof.bw_hz//1000} kHz) | "
            f"Session=0x{args.session_id:02X} | Auto-detect CODEC (DCT/Wavelet) | "
            f"TDD FB={'OFF' if args.no_fb else 'ON'}"
        )

        burst_timeout = max(0.18, prof.time_on_air_s(255) * 3.2)
        t_rx = threading.Thread(
            target=rx_loop,
            args=(
                rx_link,
                state,
                args.session_id,
                prof.profile_id,
                burst_timeout,
                not args.no_fb,
                bool(args.save_gif),
                600,
                args.color,
                args.out_width,
                args.out_height,
                not args.no_reconfig,
                None,
                telem_logger,
                print,
                None,
                args.crypto_key,
            ),
            daemon=True,
        )
        t_rx.start()

        try:
            if args.headless:
                run_rx_console(state)
            else:
                run_rx_display(state, scale=args.scale)
        except KeyboardInterrupt:
            state.stop_event.set()

        t_rx.join(timeout=2.0)

        if args.save_gif and state.recorded:
            out_path = Path(args.save_gif)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sw, sh = state.width * 2, state.height * 2
            hud_h = 22
            pil_frames = []
            for rgb, hud in state.recorded:
                c = Image.new("RGB", (sw, sh + hud_h), (11, 15, 22))
                c.paste(Image.fromarray(rgb).resize((sw, sh), Image.Resampling.NEAREST), (0, hud_h))
                ImageDraw.Draw(c).text((6, 4), hud, fill=(110, 235, 175))
                pil_frames.append(c)
            dur_ms = max(70, int(round(1000.0 / max(0.5, state.last_fps or 4.0))))
            pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=dur_ms, loop=0)
            print(f"[SAVED] GIF recebido salvo em: {out_path} ({len(pil_frames)} frames)")
    finally:
        state.stop_event.set()
        if telem_logger is not None:
            telem_logger.close()
        rx_link.close()


if __name__ == "__main__":
    main()
