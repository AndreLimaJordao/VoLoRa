"""PC-side USB-CDC Serial Driver for the Heltec WiFi LoRa 32 V4.3 (R2) VoLoRa Modem.

Compatible with:
  firmware/volora_modem_heltec_v43_r2/volora_cobs.h
  firmware/volora_modem_heltec_v43_r2/volora_modem_heltec_v43_r2.ino

Implements the same `RadioLink` interface as `LoRaChannelSimulator`, plus
credit-based TX pacing (via `EVT_TX_DONE.tx_slots_free`) to prevent bufferbloat.
"""

from __future__ import annotations

import queue
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from .channel import RadioLink, RxResult
from .phy import PHYProfile
from .protocol import (
    OTA_MAX_BYTES,
    SerialCmd,
    pack_serial_frame,
    unpack_serial_frame,
)

# Exact struct layouts matching C++ `#pragma pack(push, 1)` in volora_cobs.h
FMT_CMD_SET_PHY   = "<BIIBBBBbBB"  # 16 bytes
FMT_EVT_TX_DONE   = "<BbBBI"       # 8 bytes
FMT_EVT_RX_HDR    = "<IhbBi"       # 12 bytes
FMT_EVT_TELEMETRY = "<IIIHHhBB"    # 20 bytes
FMT_EVT_PONG      = "<BBbBI"       # 8 bytes


@dataclass(slots=True)
class ModemPong:
    proto_ver: int
    hw_rev: int
    radio_ok: bool
    tx_queue_depth: int
    uptime_ms: int


@dataclass(slots=True)
class TxDoneEvent:
    tx_seq: int
    status: int
    tx_slots_free: int
    air_time_us: int


@dataclass(slots=True)
class ModemTelemetry:
    uptime_ms: int
    tx_pkts: int
    rx_pkts: int
    crc_errors: int
    tx_drops: int
    temp_c: float
    duty_cycle_pct: int
    tx_slots_free: int


def pack_cmd_set_phy(
    profile: PHYProfile,
    sync_word: int = 0x12,
    tx_power_dbm: int | None = None,
    fem_pa_en: bool = True,
) -> bytes:
    """Serialize PHYProfile into the 16-byte CmdSetPhyPayload expected by Heltec V4.3."""
    mod = 0 if profile.modulation == "LORA" else 1
    bw_or_br = profile.bw_hz if mod == 0 else profile.gfsk_bitrate_bps
    pwr = profile.tx_power_dbm if tx_power_dbm is None else int(tx_power_dbm)
    # Clamp to safe SX1262 drive into KCT8103L PA
    pwr = max(-9, min(16, pwr))
    flags = (
        (0x01 if profile.crc_enabled else 0)
        | (0x02 if profile.explicit_header else 0)
        | (0x04 if fem_pa_en else 0)
    )
    return struct.pack(
        FMT_CMD_SET_PHY,
        mod,
        int(profile.freq_hz),
        int(bw_or_br),
        int(profile.sf),
        int(profile.cr_denom),
        int(profile.preamble_symbols),
        sync_word & 0xFF,
        pwr,
        flags,
        0,
    )


def unpack_evt_tx_done(payload: bytes) -> TxDoneEvent:
    seq, st, slots, _rsv, air_us = struct.unpack(FMT_EVT_TX_DONE, payload)
    return TxDoneEvent(tx_seq=seq, status=st, tx_slots_free=slots, air_time_us=air_us)


def unpack_evt_rx_pkt(payload: bytes) -> tuple[RxResult, int]:
    hdr_sz = struct.calcsize(FMT_EVT_RX_HDR)
    rx_us, rssi_x10, snr_x4, _rsv, freq_err = struct.unpack_from(FMT_EVT_RX_HDR, payload, 0)
    raw_ota = payload[hdr_sz:]
    res = RxResult(
        raw=raw_ota,
        rx_time_s=rx_us / 1e6,
        rssi_dbm=rssi_x10 / 10.0,
        snr_db=snr_x4 / 4.0,
    )
    return res, freq_err


def unpack_evt_telemetry(payload: bytes) -> ModemTelemetry:
    up, txp, rxp, crc_e, drops, temp_x10, dc, slots = struct.unpack(FMT_EVT_TELEMETRY, payload)
    return ModemTelemetry(
        uptime_ms=up,
        tx_pkts=txp,
        rx_pkts=rxp,
        crc_errors=crc_e,
        tx_drops=drops,
        temp_c=temp_x10 / 10.0,
        duty_cycle_pct=dc,
        tx_slots_free=slots,
    )


def unpack_evt_pong(payload: bytes) -> ModemPong:
    ver, hw, ok, qd, up = struct.unpack(FMT_EVT_PONG, payload)
    return ModemPong(
        proto_ver=ver,
        hw_rev=hw,
        radio_ok=bool(ok),
        tx_queue_depth=qd,
        uptime_ms=up,
    )


class HeltecSerialLink(RadioLink):
    """Thread-safe USB-CDC serial driver for Heltec WiFi LoRa 32 V4.3 (R2).

    Important for ESP32-S3 Native USB:
    Opens the port with `dsrdtr=False, rtscts=False` so opening the serial link
    does NOT accidentally trigger an ESP32-S3 hardware reset.
    """

    def __init__(
        self,
        port: str | None = None,
        baudrate: int = 921600,
        stream: Any = None,
        on_telemetry: Callable[[ModemTelemetry], None] | None = None,
        sync_word: int = 0x12,
        tx_power_override: int | None = None,
        fem_pa_en: bool = True,
    ) -> None:
        self.sync_word = sync_word
        self.tx_power_override = tx_power_override
        self.fem_pa_en = fem_pa_en
        self.on_telemetry = on_telemetry

        if stream is not None:
            self._ser = stream
        else:
            if port is None:
                raise ValueError("Must specify serial port (e.g. /dev/ttyACM0 or COM5) or stream")
            try:
                import serial  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "pyserial is required for hardware modem mode: pip install pyserial"
                ) from exc
            self._ser = serial.Serial(
                port=port,
                baudrate=baudrate,
                timeout=0.05,
                dsrdtr=False,
                rtscts=False,
            )

        self._write_lock = threading.Lock()
        self._seq = 0
        self._stop = threading.Event()
        self._rx_pkts: queue.Queue[RxResult] = queue.Queue(maxsize=256)
        self._tx_done: queue.Queue[TxDoneEvent] = queue.Queue(maxsize=64)
        self._pong_q: queue.Queue[ModemPong] = queue.Queue(maxsize=8)
        self.last_telemetry: ModemTelemetry | None = None
        self.tx_credits = 4  # Matches TX_QUEUE_DEPTH in firmware
        self.serial_frame_errors = 0
        self.tx_errors = 0
        self.tx_queue_drops = 0
        self.last_error: Exception | None = None

        self._reader = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader.start()

    def __enter__(self) -> "HeltecSerialLink":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self._stop.set()
        if self._reader.is_alive() and threading.current_thread() is not self._reader:
            self._reader.join(timeout=1.0)
        if hasattr(self._ser, "close"):
            try:
                self._ser.close()
            except Exception:
                pass

    def _raise_if_broken(self) -> None:
        if self.last_error is not None:
            raise RuntimeError(f"Serial link error: {self.last_error}") from self.last_error

    def _next_seq(self) -> int:
        self._seq = (self._seq + 1) & 0xFF
        return self._seq

    def _send(self, cmd: SerialCmd, payload: bytes) -> int:
        self._raise_if_broken()
        with self._write_lock:
            seq = self._next_seq()
            frame = pack_serial_frame(cmd, seq, payload)
            try:
                self._ser.write(frame)
                if hasattr(self._ser, "flush"):
                    self._ser.flush()
            except Exception as exc:
                self.last_error = exc
                self._stop.set()
                raise RuntimeError(f"Serial write failed: {exc}") from exc
        return seq

    def _reader_loop(self) -> None:
        buf = bytearray()
        while not self._stop.is_set():
            try:
                chunk = self._ser.read(256)
            except Exception as exc:
                if not self._stop.is_set():
                    self.last_error = exc
                    self._stop.set()
                break
            if not chunk:
                continue
            for b in chunk:
                if b == 0:
                    if buf:
                        self._dispatch_frame(bytes(buf))
                        buf.clear()
                else:
                    buf.append(b)
                    if len(buf) > 320:
                        self.serial_frame_errors += 1
                        buf.clear()

    def _dispatch_frame(self, cobs_raw: bytes) -> None:
        try:
            cmd, _seq, payload = unpack_serial_frame(cobs_raw)
        except (ValueError, struct.error):
            self.serial_frame_errors += 1
            return

        try:
            if cmd == SerialCmd.EVT_RX_PKT:
                if len(payload) < struct.calcsize(FMT_EVT_RX_HDR):
                    self.serial_frame_errors += 1
                    return
                res, _ferr = unpack_evt_rx_pkt(payload)
                try:
                    self._rx_pkts.put_nowait(res)
                except queue.Full:
                    # Drop oldest RX packet to preserve low latency for live video
                    try:
                        self._rx_pkts.get_nowait()
                        self._rx_pkts.put_nowait(res)
                    except queue.Empty:
                        pass
            elif cmd == SerialCmd.EVT_TX_DONE:
                ev = unpack_evt_tx_done(payload)
                self.tx_credits = ev.tx_slots_free
                if ev.status != 0:
                    self.tx_errors += 1
                    if ev.status == -120:
                        self.tx_queue_drops += 1
                try:
                    self._tx_done.put_nowait(ev)
                except queue.Full:
                    try:
                        self._tx_done.get_nowait()
                        self._tx_done.put_nowait(ev)
                    except queue.Empty:
                        pass
            elif cmd == SerialCmd.EVT_TELEMETRY:
                telem = unpack_evt_telemetry(payload)
                self.last_telemetry = telem
                if self.on_telemetry:
                    self.on_telemetry(telem)
            elif cmd == SerialCmd.EVT_PONG:
                pong = unpack_evt_pong(payload)
                self.tx_credits = pong.tx_queue_depth
                try:
                    self._pong_q.put_nowait(pong)
                except queue.Full:
                    pass
        except (ValueError, struct.error):
            self.serial_frame_errors += 1

    def _wait_tx_done(self, seq: int, timeout_s: float) -> TxDoneEvent:
        deadline = time.monotonic() + timeout_s
        while True:
            self._raise_if_broken()
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"Timed out waiting for EVT_TX_DONE (seq={seq}) from Heltec V4.3")
            try:
                ev = self._tx_done.get(timeout=min(0.1, rem))
            except queue.Empty:
                continue
            if ev.tx_seq == seq:
                return ev

    def ping(self, timeout_s: float = 2.0) -> ModemPong:
        # Drain any stale pongs before sending a new ping
        while True:
            try:
                self._pong_q.get_nowait()
            except queue.Empty:
                break
        self._send(SerialCmd.CMD_PING, b"")
        deadline = time.monotonic() + timeout_s
        while True:
            self._raise_if_broken()
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Timed out waiting for EVT_PONG from Heltec V4.3")
            try:
                return self._pong_q.get(timeout=min(0.1, rem))
            except queue.Empty:
                continue

    def set_mode(self, mode: int, timeout_s: float = 2.0) -> None:
        """Set modem radio mode: 0 = MODE_IDLE (standby), 1 = MODE_RX_CONT."""
        seq = self._send(SerialCmd.CMD_SET_MODE, struct.pack("<B", mode & 0xFF))
        ev = self._wait_tx_done(seq, timeout_s=timeout_s)
        if ev.status != 0:
            raise RuntimeError(f"SX1262 CMD_SET_MODE failed with RadioLib code {ev.status}")

    def set_phy(self, profile: PHYProfile) -> None:
        payload = pack_cmd_set_phy(
            profile,
            sync_word=self.sync_word,
            tx_power_dbm=self.tx_power_override,
            fem_pa_en=self.fem_pa_en,
        )
        seq = self._send(SerialCmd.CMD_SET_PHY, payload)
        ev = self._wait_tx_done(seq, timeout_s=2.0)
        if ev.status != 0:
            raise RuntimeError(f"SX1262 CMD_SET_PHY failed with RadioLib code {ev.status}")

    def send_ota_packet(self, ota_bytes: bytes, timeout_s: float = 2.0) -> TxDoneEvent:
        """Send a single OTA packet with credit pacing and wait for EVT_TX_DONE."""
        if not (1 <= len(ota_bytes) <= OTA_MAX_BYTES):
            raise ValueError(f"OTA packet length {len(ota_bytes)} out of range 1..{OTA_MAX_BYTES}")
        seq = self._send(SerialCmd.CMD_TX_PKT, ota_bytes)
        return self._wait_tx_done(seq, timeout_s=timeout_s)

    def recv_ota_packet(self, timeout_s: float = 0.2) -> RxResult | None:
        self._raise_if_broken()
        try:
            return self._rx_pkts.get(timeout=timeout_s)
        except queue.Empty:
            self._raise_if_broken()
            return None

    def transmit_burst(
        self,
        packets: list[bytes],
        expect_feedback: bool = True,
    ) -> tuple[list[RxResult], float]:
        """Transmit a pipelined burst of OTA packets using shallow-queue credit pacing.

        Keeps up to min(2, tx_credits) packets in flight inside the ESP32-S3 queue so
        back-to-back SPI uploads achieve minimum inter-frame spacing without bufferbloat.
        """
        t0 = time.monotonic()
        pending_seqs: set[int] = set()
        airtime_us = 0

        def _drain_one(timeout_s: float = 3.0) -> None:
            nonlocal airtime_us
            deadline = time.monotonic() + timeout_s
            while pending_seqs:
                self._raise_if_broken()
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(
                        f"Timed out waiting for EVT_TX_DONE ({len(pending_seqs)} packets in flight)"
                    )
                try:
                    ev = self._tx_done.get(timeout=min(0.1, rem))
                except queue.Empty:
                    continue
                if ev.tx_seq in pending_seqs:
                    pending_seqs.discard(ev.tx_seq)
                    airtime_us += ev.air_time_us
                    return

        for raw in packets:
            max_inflight = max(1, min(2, self.tx_credits))
            while len(pending_seqs) >= max_inflight:
                _drain_one(timeout_s=3.0)
                max_inflight = max(1, min(2, self.tx_credits))
            seq = self._send(SerialCmd.CMD_TX_PKT, raw)
            pending_seqs.add(seq)

        # Drain remaining EVT_TX_DONE acks for this burst
        while pending_seqs:
            _drain_one(timeout_s=3.0)

        elapsed = airtime_us / 1e6 if airtime_us > 0 else (time.monotonic() - t0)
        return [], elapsed

    def transmit_feedback(self, raw_feedback: bytes) -> RxResult | None:
        self.send_ota_packet(raw_feedback)
        return None
