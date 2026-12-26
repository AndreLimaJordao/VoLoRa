"""RadioLink abstraction and physically-grounded SX1262 LoRa Channel Simulator."""

from __future__ import annotations

import abc
import time
from dataclasses import dataclass, field
import numpy as np

from .phy import PHYProfile
from .protocol import OTA_MAX_BYTES


@dataclass(slots=True)
class RxResult:
    """A single packet received from the RF link with physical metadata."""

    raw: bytes
    rx_time_s: float
    rssi_dbm: float
    snr_db: float


@dataclass(slots=True)
class LinkStats:
    tx_packets: int = 0
    rx_packets: int = 0
    dropped_packets: int = 0
    tx_bytes_ota: int = 0
    rx_bytes_ota: int = 0
    tx_airtime_s: float = 0.0
    rx_airtime_s: float = 0.0
    turnaround_time_s: float = 0.0
    sim_time_s: float = 0.0
    burst_loss_events: int = 0

    @property
    def loss_rate(self) -> float:
        return self.dropped_packets / self.tx_packets if self.tx_packets > 0 else 0.0

    @property
    def duty_cycle(self) -> float:
        return self.tx_airtime_s / self.sim_time_s if self.sim_time_s > 0 else 0.0

    @property
    def ota_throughput_bps(self) -> float:
        return (self.rx_bytes_ota * 8.0 / self.sim_time_s) if self.sim_time_s > 0 else 0.0


class RadioLink(abc.ABC):
    """Transport interface shared by the LoRa Simulator and future Heltec V4.3 Serial Modem."""

    @abc.abstractmethod
    def set_phy(self, profile: PHYProfile) -> None:
        ...

    @abc.abstractmethod
    def transmit_burst(self, packets: list[bytes], expect_feedback: bool = True) -> tuple[list[RxResult], float]:
        """Transmit a half-duplex burst of OTA packets.

        Returns:
            (received_packets_at_peer, elapsed_airtime_s)
        """
        ...

    @abc.abstractmethod
    def transmit_feedback(self, raw_feedback: bytes) -> RxResult | None:
        """Send compact CTRL_FB back inside the TDD RX window."""
        ...


class LoRaChannelSimulator(RadioLink):
    """Half-duplex SX1262 LoRa channel simulator with realistic RF impairments.

    Supports:
    - SX1262 Time-on-Air (SF5..SF12, BW 125/250/500, CR 4/5..4/8, GFSK)
    - Strict 255-byte MTU enforcement
    - Half-duplex TDD turnaround overhead (TX -> RX -> TX)
    - Independent PER or Gilbert-Elliott 2-state burst fading loss model
    - Optional real-time pacing (`realtime=True`) or fast-forward simulation
    """

    def __init__(
        self,
        profile: PHYProfile,
        packet_loss_rate: float = 0.0,
        burst_loss_prob: float = 0.0,
        burst_recovery_prob: float = 0.45,
        mean_rssi_dbm: float = -88.0,
        mean_snr_db: float = 6.5,
        snr_jitter_db: float = 1.8,
        realtime: bool = False,
        seed: int = 42,
    ) -> None:
        self.profile = profile
        self.packet_loss_rate = float(np.clip(packet_loss_rate, 0.0, 0.99))
        self.burst_loss_prob = float(np.clip(burst_loss_prob, 0.0, 0.99))
        self.burst_recovery_prob = float(np.clip(burst_recovery_prob, 0.05, 1.0))
        self.mean_rssi_dbm = mean_rssi_dbm
        self.mean_snr_db = mean_snr_db
        self.snr_jitter_db = snr_jitter_db
        self.realtime = realtime
        self.rng = np.random.default_rng(seed)
        self.stats = LinkStats()
        self._in_bad_state = False

    def set_phy(self, profile: PHYProfile) -> None:
        self.profile = profile

    def _should_drop(self) -> tuple[bool, float, float]:
        """Evaluate Gilbert-Elliott + SNR demodulation floor loss for one packet."""
        # Update 2-state fading Markov chain (if burst_loss_prob > 0)
        if self.burst_loss_prob > 0.0:
            if not self._in_bad_state:
                if self.rng.random() < self.burst_loss_prob:
                    self._in_bad_state = True
                    self.stats.burst_loss_events += 1
            else:
                if self.rng.random() < self.burst_recovery_prob:
                    self._in_bad_state = False

        snr = float(self.rng.normal(self.mean_snr_db, self.snr_jitter_db))
        rssi = float(self.rng.normal(self.mean_rssi_dbm, 2.0))
        if self._in_bad_state:
            snr -= 12.0
            rssi -= 14.0

        # Hard SNR floor (realistic steep PER waterfall around SX1262 demod limit)
        margin = snr - self.profile.snr_demod_floor_db
        snr_drop_prob = 0.0
        if margin < 0.0:
            snr_drop_prob = 0.95
        elif margin < 2.0:
            snr_drop_prob = 0.35 * (2.0 - margin) / 2.0

        total_drop_prob = 1.0 - (1.0 - self.packet_loss_rate) * (1.0 - snr_drop_prob)
        if self._in_bad_state:
            total_drop_prob = max(total_drop_prob, 0.75)

        dropped = bool(self.rng.random() < total_drop_prob)
        return dropped, rssi, snr

    def transmit_burst(self, packets: list[bytes], expect_feedback: bool = True) -> tuple[list[RxResult], float]:
        received: list[RxResult] = []
        burst_elapsed = 0.0

        for idx, raw in enumerate(packets):
            if len(raw) > OTA_MAX_BYTES:
                raise ValueError(f"Packet size {len(raw)} exceeds MTU ({OTA_MAX_BYTES} bytes)")
            toa = self.profile.time_on_air_s(len(raw))
            ifs = (self.profile.ifs_ms / 1000.0) if idx > 0 else 0.0
            dt = toa + ifs
            self.stats.tx_packets += 1
            self.stats.tx_bytes_ota += len(raw)
            self.stats.tx_airtime_s += toa
            self.stats.sim_time_s += dt
            burst_elapsed += dt

            dropped, rssi, snr = self._should_drop()
            if dropped:
                self.stats.dropped_packets += 1
            else:
                self.stats.rx_packets += 1
                self.stats.rx_bytes_ota += len(raw)
                received.append(RxResult(raw=raw,rx_time_s=self.stats.sim_time_s,rssi_dbm=rssi,snr_db=snr)
                )

        if expect_feedback:
            # Half-duplex turnaround TX -> RX on sender
            ta = self.profile.turnaround_ms / 1000.0
            self.stats.turnaround_time_s += ta
            self.stats.sim_time_s += ta
            burst_elapsed += ta

        if self.realtime and burst_elapsed > 0:
            time.sleep(burst_elapsed)

        return received, burst_elapsed

    def transmit_feedback(self, raw_feedback: bytes) -> RxResult | None:
        if len(raw_feedback) > OTA_MAX_BYTES:
            raise ValueError("Feedback packet exceeds SX1262 MTU")
        toa = self.profile.time_on_air_s(len(raw_feedback))
        ta = self.profile.turnaround_ms / 1000.0  # RX -> TX turnaround after feedback
        dt = toa + ta
        self.stats.rx_airtime_s += toa
        self.stats.turnaround_time_s += ta
        self.stats.sim_time_s += dt

        dropped, rssi, snr = self._should_drop()
        if self.realtime:
            time.sleep(dt)
        if dropped:
            return None
        return RxResult(raw=raw_feedback, rx_time_s=self.stats.sim_time_s, rssi_dbm=rssi, snr_db=snr)
