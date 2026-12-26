"""SX1262 physical layer model (915 MHz Brazil/ISM) for VoLoRa.

Implements the Semtech SX1261/SX1262 datasheet (Section 6.1.4)
Time-on-Air formulas (including the SF5/SF6 6.25 sync-symbol adjustment),
sensitivity thresholds, and realistic RF channel profiles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


ModulationType = Literal["LORA", "GFSK"]


@dataclass(frozen=True, slots=True)
class PHYProfile:
    """Radio configuration for an SX1262 transceiver (Heltec V4.3 R2)."""

    profile_id: int
    name: str
    modulation: ModulationType
    freq_hz: int = 915_250_000
    # LoRa parameters
    sf: int = 5                 # 5..12
    bw_hz: int = 500_000        # 125_000, 250_000, 500_000
    cr_denom: int = 5           # 5..8 -> CR 4/5 .. 4/8
    preamble_symbols: int = 12  # SX1262 datasheet recommends >=12 for SF5/SF6
    explicit_header: bool = True
    crc_enabled: bool = True
    # GFSK parameters (optional turbo mode on SX1262)
    gfsk_bitrate_bps: int = 100_000
    # Hardware timing & RF parameters (Heltec V4.3 R2)
    tx_power_dbm: int = 14          # Up to 28 dBm on V4.3 High-Power PA
    turnaround_ms: float = 2.5      # SPI upload + PA ramp + TX/RX switch overhead
    ifs_ms: float = 1.5             # Inter-frame spacing between back-to-back TX pkts

    @property
    def symbol_duration_s(self) -> float:
        if self.modulation != "LORA":
            return 1.0 / self.gfsk_bitrate_bps
        return (1 << self.sf) / float(self.bw_hz)

    @property
    def low_data_rate_opt(self) -> bool:
        """LDRO is required by SX1262 when T_sym >= 16.38 ms."""
        return self.modulation == "LORA" and self.symbol_duration_s >= 0.01638

    @property
    def raw_bitrate_bps(self) -> float:
        if self.modulation == "GFSK":
            return float(self.gfsk_bitrate_bps)
        cr = 4.0 / float(self.cr_denom)
        return self.sf * (self.bw_hz / float(1 << self.sf)) * cr

    @property
    def snr_demod_floor_db(self) -> float:
        """Approximate SX1262 demodulation SNR limit in dB."""
        if self.modulation == "GFSK":
            return 8.0
        # Semtech datasheet values: SF5=-2.5, SF6=-5.0, SF7=-7.5, ..., SF12=-20.0
        return -2.5 * (self.sf - 4)

    @property
    def sensitivity_dbm(self) -> float:
        """Theoretical receiver sensitivity (NF ~ 6 dB on SX1262)."""
        if self.modulation == "GFSK":
            return -108.0
        noise_floor = -174.0 + 10.0 * math.log10(self.bw_hz) + 6.0
        return noise_floor + self.snr_demod_floor_db

    def time_on_air_s(self, payload_bytes: int) -> float:
        """Exact Time-on-Air (seconds) for an OTA packet of `payload_bytes`."""
        if self.modulation == "GFSK":
            # Preamble (4B) + Sync (3B) + Len (1B) + Payload + CRC (2B)
            total_bits = (4 + 3 + 1 + payload_bytes + 2) * 8
            return total_bits / float(self.gfsk_bitrate_bps)

        t_sym = self.symbol_duration_s
        cr = self.cr_denom - 4  # 1..4
        ih = 0 if self.explicit_header else 1
        crc = 1 if self.crc_enabled else 0
        de = 1 if self.low_data_rate_opt else 0

        if self.sf in (5, 6):
            n_preamble = self.preamble_symbols + 6.25
            num = 8 * payload_bytes + 16 * crc - 4 * self.sf + 20 * (1 - ih)
            den = 4 * self.sf
        else:
            n_preamble = self.preamble_symbols + 4.25
            num = 8 * payload_bytes - 4 * self.sf + 8 + 16 * crc + 20 * (1 - ih)
            den = 4 * (self.sf - 2 * de)

        payload_blocks = max(0, math.ceil(num / den))
        n_payload = 8 + payload_blocks * (cr + 4)
        return (n_preamble + n_payload) * t_sym

    def effective_goodput_bps(
        self,
        ota_bytes: int = 255,
        header_bytes: int = 8,
        fec_ratio: float = 0.0,
        tdd_duty: float = 0.90,
    ) -> float:
        """Estimated application-layer goodput accounting for ToA, IFS, header, FEC & TDD."""
        pkt_time = self.time_on_air_s(ota_bytes) + (self.ifs_ms / 1000.0)
        useful_bytes = max(1, ota_bytes - header_bytes)
        net_factor = (1.0 - fec_ratio) * tdd_duty
        return (useful_bytes * 8.0 / pkt_time) * net_factor


# Pre-defined VoLoRa 915 MHz (Brazil / ANATEL BW=500 kHz) PHY profiles
PROFILES: dict[str, PHYProfile] = {
    "P0_SF5_BW500": PHYProfile(
        profile_id=0,
        name="P0_SF5_BW500",
        modulation="LORA",
        sf=5,
        bw_hz=500_000,
        cr_denom=5,
        preamble_symbols=12,
        tx_power_dbm=14,
    ),
    "P1_SF6_BW500": PHYProfile(
        profile_id=1,
        name="P1_SF6_BW500",
        modulation="LORA",
        sf=6,
        bw_hz=500_000,
        cr_denom=5,
        preamble_symbols=12,
        tx_power_dbm=17,
    ),
    "P2_SF7_BW500": PHYProfile(
        profile_id=2,
        name="P2_SF7_BW500",
        modulation="LORA",
        sf=7,
        bw_hz=500_000,
        cr_denom=5,
        preamble_symbols=8,
        tx_power_dbm=20,
    ),
    "P3_SF8_BW500": PHYProfile(
        profile_id=3,
        name="P3_SF8_BW500",
        modulation="LORA",
        sf=8,
        bw_hz=500_000,
        cr_denom=5,
        preamble_symbols=8,
        tx_power_dbm=22,
    ),
    "P4_SF9_BW500": PHYProfile(
        profile_id=4,
        name="P4_SF9_BW500",
        modulation="LORA",
        sf=9,
        bw_hz=500_000,
        cr_denom=5,
        preamble_symbols=8,
        tx_power_dbm=24,
    ),
    "P5_SF7_BW125": PHYProfile(
        profile_id=5,
        name="P5_SF7_BW125",
        modulation="LORA",
        sf=7,
        bw_hz=125_000,
        cr_denom=5,
        preamble_symbols=8,
        tx_power_dbm=22,
    ),
    "PT_GFSK_100K": PHYProfile(
        profile_id=6,
        name="PT_GFSK_100K",
        modulation="GFSK",
        gfsk_bitrate_bps=100_000,
        tx_power_dbm=14,
    ),
}
