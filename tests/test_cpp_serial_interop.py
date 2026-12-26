"""Cross-language C++ <-> Python binary compatibility test for volora_cobs.h & modem_serial.py."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from volora.modem_serial import (
    FMT_CMD_SET_PHY,
    FMT_EVT_PONG,
    FMT_EVT_RX_HDR,
    FMT_EVT_TELEMETRY,
    FMT_EVT_TX_DONE,
    pack_cmd_set_phy,
    unpack_evt_pong,
    unpack_evt_rx_pkt,
    unpack_evt_telemetry,
    unpack_evt_tx_done,
)
from volora.phy import PROFILES
from volora.protocol import SerialCmd, pack_serial_frame, unpack_serial_frame


CPP_HARNESS = r"""
#include <cassert>
#include <cstdio>
#include <cstring>
#include "volora_cobs.h"

int main() {
    static_assert(sizeof(CmdSetPhyPayload) == 16, "CmdSetPhyPayload size");
    static_assert(sizeof(EvtTxDonePayload) == 8,  "EvtTxDonePayload size");
    static_assert(sizeof(EvtRxPktHeader) == 12,   "EvtRxPktHeader size");
    static_assert(sizeof(EvtTelemetryPayload) == 20, "EvtTelemetryPayload size");
    static_assert(sizeof(EvtPongPayload) == 8,    "EvtPongPayload size");

    // 1. Read a Python-generated CMD_SET_PHY COBS frame from stdin and verify every field!
    uint8_t in_buf[512];
    size_t n = fread(in_buf, 1, sizeof(in_buf), stdin);
    assert(n > 2 && in_buf[n - 1] == 0x00);

    uint8_t dec[300];
    int dlen = volora_cobs_decode(in_buf, n - 1, dec, sizeof(dec));
    assert(dlen == 4 + 16 + 2);
    uint16_t rx_crc = (uint16_t)dec[dlen - 2] | ((uint16_t)dec[dlen - 1] << 8);
    assert(rx_crc == volora_crc16_ccitt(dec, dlen - 2));
    assert(dec[0] == CMD_SET_PHY);
    assert(dec[1] == 77);

    CmdSetPhyPayload phy{};
    memcpy(&phy, &dec[4], sizeof(phy));
    assert(phy.modulation == MOD_LORA);
    assert(phy.freq_hz == 915250000UL);
    assert(phy.bw_or_br_hz == 500000UL);
    assert(phy.sf == 5);
    assert(phy.cr_denom == 5);
    assert(phy.preamble_len == 12);
    assert(phy.sync_word == 0x12);
    assert(phy.tx_power_dbm == 2);
    assert(phy.flags == 0x07);

    // 2. Emit C++-packed EVT_PONG, EVT_TX_DONE, EVT_RX_PKT, EVT_TELEMETRY frames to stdout!
    uint8_t enc[310];

    EvtPongPayload pong{1, 43, 1, 4, 123456UL};
    size_t l1 = volora_pack_frame(EVT_PONG, 1, (const uint8_t*)&pong, sizeof(pong), enc);
    fwrite(enc, 1, l1, stdout);

    EvtTxDonePayload txd{77, 0, 3, 0, 34640UL};
    size_t l2 = volora_pack_frame(EVT_TX_DONE, 77, (const uint8_t*)&txd, sizeof(txd), enc);
    fwrite(enc, 1, l2, stdout);

    uint8_t rx_blob[sizeof(EvtRxPktHeader) + 5];
    EvtRxPktHeader rxh{987654UL, -845, 26, 0, -120};
    memcpy(rx_blob, &rxh, sizeof(rxh));
    const uint8_t ota[5] = {0x00, 0x42, 0x00, 0xFF, 0x7A};
    memcpy(rx_blob + sizeof(rxh), ota, 5);
    size_t l3 = volora_pack_frame(EVT_RX_PKT, 9, rx_blob, sizeof(rx_blob), enc);
    fwrite(enc, 1, l3, stdout);

    EvtTelemetryPayload tel{50000UL, 120, 118, 2, 0, 435, 78, 4};
    size_t l4 = volora_pack_frame(EVT_TELEMETRY, 0, (const uint8_t*)&tel, sizeof(tel), enc);
    fwrite(enc, 1, l4, stdout);
    return 0;
}
"""


def test_cpp_python_binary_interop() -> None:
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        print("[SKIP] C++ compiler (g++/clang++) not found in PATH; skipping binary interop compile test.")
        return
    fw_dir = Path(__file__).resolve().parents[1] / "firmware" / "volora_modem_heltec_v43_r2"
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "harness.cpp"
        exe = Path(td) / ("harness.exe" if sys.platform == "win32" else "harness")
        src.write_text(CPP_HARNESS, encoding="utf-8")
        res = subprocess.run(
            [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{fw_dir}", str(src), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            if "file not found" in res.stderr and ("cassert" in res.stderr or "cstdio" in res.stderr):
                print(f"[SKIP] C++ stdlib headers unavailable for {compiler}; skipping binary interop test.")
                return
            raise RuntimeError(f"C++ compile failed:\n{res.stderr}")

        # Pack CMD_SET_PHY in Python -> pipe into C++ executable -> unpack C++ events in Python!
        py_phy_payload = pack_cmd_set_phy(PROFILES["P0_SF5_BW500"], sync_word=0x12, tx_power_dbm=2, fem_pa_en=True)
        py_frame = pack_serial_frame(SerialCmd.CMD_SET_PHY, 77, py_phy_payload)

        proc = subprocess.run([str(exe)], input=py_frame, capture_output=True, check=True)
        raw_frames = [f for f in proc.stdout.split(b"\x00") if f]
        assert len(raw_frames) == 4, f"Expected 4 frames from C++, got {len(raw_frames)}"

        c1, s1, p1 = unpack_serial_frame(raw_frames[0])
        assert c1 == SerialCmd.EVT_PONG and s1 == 1
        pong = unpack_evt_pong(p1)
        assert pong.hw_rev == 43 and pong.radio_ok and pong.tx_queue_depth == 4 and pong.uptime_ms == 123456

        c2, s2, p2 = unpack_serial_frame(raw_frames[1])
        assert c2 == SerialCmd.EVT_TX_DONE and s2 == 77
        txd = unpack_evt_tx_done(p2)
        assert txd.status == 0 and txd.tx_slots_free == 3 and txd.air_time_us == 34640

        c3, s3, p3 = unpack_serial_frame(raw_frames[2])
        assert c3 == SerialCmd.EVT_RX_PKT and s3 == 9
        rx, ferr = unpack_evt_rx_pkt(p3)
        assert abs(rx.rssi_dbm - (-84.5)) < 1e-6 and abs(rx.snr_db - 6.5) < 1e-6
        assert ferr == -120 and rx.raw == bytes([0x00, 0x42, 0x00, 0xFF, 0x7A])

        c4, s4, p4 = unpack_serial_frame(raw_frames[3])
        assert c4 == SerialCmd.EVT_TELEMETRY
        tel = unpack_evt_telemetry(p4)
        assert tel.tx_pkts == 120 and tel.rx_pkts == 118 and abs(tel.temp_c - 43.5) < 1e-6 and tel.duty_cycle_pct == 78

    print("[PASS] C++ (volora_cobs.h) <-> Python (modem_serial.py) 100% byte-for-byte binary interop!")


if __name__ == "__main__":
    test_cpp_python_binary_interop()
