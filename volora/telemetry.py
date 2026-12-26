"""Structured CSV Telemetry Logger for VoLoRa bench & field experiments."""

from __future__ import annotations

import csv
import datetime
import threading
import time
from pathlib import Path
from typing import Any


TELEMETRY_FIELDS: tuple[str, ...] = (
    "elapsed_s",
    "timestamp_iso",
    "role",
    "frame_id",
    "profile",
    "codec",
    "color",
    "width",
    "height",
    "codec_bytes",
    "audio_bytes",
    "ota_pkts",
    "rssi_dbm",
    "snr_db",
    "loss_pct",
    "fec_recovered",
    "base_unrecovered",
    "enh_lost",
    "psnr_db",
    "qp",
    "fec_ratio",
    "fps",
    "kbps",
    "temp_c",
    "duty_cycle_pct",
    "crc_errors",
    "tx_drops",
    "event",
)


class TelemetryLogger:
    """Thread-safe incremental CSV logger with periodic flush (safe on Ctrl+C)."""

    def __init__(self, path: str | Path, role: str = "tx") -> None:
        self.path = Path(path)
        self.role = role
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._rows_written = 0
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=TELEMETRY_FIELDS, extrasaction="ignore")
        self._writer.writeheader()
        self._fh.flush()

    def log(self, **kwargs: Any) -> None:
        with self._lock:
            if self._fh.closed:
                return
            row = {k: "" for k in TELEMETRY_FIELDS}
            row["elapsed_s"] = f"{time.monotonic() - self._t0:.3f}"
            row["timestamp_iso"] = datetime.datetime.now().isoformat(timespec="milliseconds")
            row["role"] = self.role
            for k, v in kwargs.items():
                if k in row and v is not None:
                    row[k] = v
            self._writer.writerow(row)
            self._rows_written += 1
            if self._rows_written % 5 == 0 or kwargs.get("event"):
                self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.flush()
                self._fh.close()

    def __enter__(self) -> "TelemetryLogger":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()
