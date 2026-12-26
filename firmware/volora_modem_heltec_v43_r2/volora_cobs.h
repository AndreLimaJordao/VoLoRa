#pragma once
/*
 * VoLoRa Serial Protocol — COBS Framing + CRC-16/CCITT + Binary Payloads
 *
 * Byte-for-byte compatible with Python `volora/protocol.py` & `volora/modem_serial.py`.
 *
 * Wire format on USB CDC:
 *   COBS_ENCODE( [cmd:1 | seq:1 | len:2 LE | payload:len | crc16_ccitt:2 LE] ) + 0x00
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum VoloraSerialCmd : uint8_t {
  CMD_SET_PHY    = 0x01,
  CMD_TX_PKT     = 0x02,
  CMD_SET_MODE   = 0x03,
  CMD_PING       = 0x04,
  EVT_RX_PKT     = 0x81,
  EVT_TX_DONE    = 0x82,
  EVT_TELEMETRY  = 0x83,
  EVT_PONG       = 0x84,
};

enum VoloraModulation : uint8_t {
  MOD_LORA = 0,
  MOD_GFSK = 1,
};

enum VoloraModemMode : uint8_t {
  MODE_IDLE    = 0,
  MODE_RX_CONT = 1,
};

// Packed binary structs (little-endian, matching Python struct.pack("<..."))
#pragma pack(push, 1)

// CMD_SET_PHY payload (16 bytes)
struct CmdSetPhyPayload {
  uint8_t  modulation;      // 0 = LoRa, 1 = GFSK
  uint32_t freq_hz;         // e.g. 915250000
  uint32_t bw_or_br_hz;     // LoRa BW in Hz (125000/250000/500000) or GFSK bitrate bps
  uint8_t  sf;              // 5..12 (LoRa)
  uint8_t  cr_denom;        // 5..8 -> CR 4/5..4/8 (LoRa)
  uint8_t  preamble_len;    // e.g. 12 for SF5/SF6, 8 for SF7..12
  uint8_t  sync_word;       // e.g. 0x12 private, 0x34 LoRaWAN
  int8_t   tx_power_dbm;    // Target antenna/SX drive (mapped safely to KCT8103L)
  uint8_t  flags;           // bit0: crc_on, bit1: explicit_hdr, bit2: fem_pa_en
  uint8_t  reserved;
};

// EVT_TX_DONE payload (8 bytes)
struct EvtTxDonePayload {
  uint8_t  tx_seq;          // Matches CMD_TX_PKT seq
  int8_t   status;          // 0 = OK, negative = RadioLib/queue error
  uint8_t  tx_slots_free;   // Remaining slots in shallow TX queue (pacing credit!)
  uint8_t  reserved;
  uint32_t air_time_us;     // Measured physical TX duration in microseconds
};

// EVT_RX_PKT header followed by raw OTA payload bytes (12 bytes + N)
struct EvtRxPktHeader {
  uint32_t rx_time_us;      // micros() timestamp at DIO1 RX_DONE
  int16_t  rssi_x10;        // RSSI in 0.1 dBm units
  int8_t   snr_x4;          // SNR in 0.25 dB units
  uint8_t  reserved;
  int32_t  freq_err_hz;     // Frequency error estimate in Hz
};

// EVT_TELEMETRY payload (20 bytes, emitted every 1000 ms)
struct EvtTelemetryPayload {
  uint32_t uptime_ms;
  uint32_t tx_pkts;
  uint32_t rx_pkts;
  uint16_t crc_errors;
  uint16_t tx_drops;
  int16_t  temp_c_x10;      // ESP32-S3 internal temperature in 0.1 C
  uint8_t  duty_cycle_pct;  // Rolling TX duty cycle (0..100%)
  uint8_t  tx_slots_free;
};

// EVT_PONG payload (8 bytes)
struct EvtPongPayload {
  uint8_t  proto_ver;       // 1
  uint8_t  hw_rev;          // 43 = Heltec V4.3 R2, 42 = V4.2
  int8_t   radio_ok;        // 1 = SX1262 ready, 0 = init failed
  uint8_t  tx_queue_depth;  // 4
  uint32_t uptime_ms;
};

#pragma pack(pop)

inline uint16_t volora_crc16_ccitt(const uint8_t* data, size_t len, uint16_t init = 0xFFFF) {
  uint16_t crc = init;
  for (size_t i = 0; i < len; ++i) {
    crc ^= (uint16_t)data[i] << 8;
    for (int b = 0; b < 8; ++b) {
      if (crc & 0x8000) {
        crc = (uint16_t)((crc << 1) ^ 0x1021);
      } else {
        crc = (uint16_t)(crc << 1);
      }
    }
  }
  return crc;
}

inline size_t volora_cobs_encode(const uint8_t* input, size_t length, uint8_t* output) {
  size_t read_idx = 0;
  size_t write_idx = 1;
  size_t code_idx = 0;
  uint8_t code = 1;

  while (read_idx < length) {
    if (input[read_idx] == 0) {
      output[code_idx] = code;
      code = 1;
      code_idx = write_idx++;
      read_idx++;
    } else {
      output[write_idx++] = input[read_idx++];
      code++;
      if (code == 0xFF) {
        output[code_idx] = code;
        code = 1;
        code_idx = write_idx++;
      }
    }
  }
  output[code_idx] = code;
  return write_idx;
}

inline int volora_cobs_decode(const uint8_t* input, size_t length, uint8_t* output, size_t max_out) {
  size_t read_idx = 0;
  size_t write_idx = 0;
  while (read_idx < length) {
    uint8_t code = input[read_idx];
    if (code == 0 || read_idx + code > length + 1) {
      return -1;
    }
    read_idx++;
    for (uint8_t i = 1; i < code; ++i) {
      if (read_idx >= length || write_idx >= max_out) return -1;
      output[write_idx++] = input[read_idx++];
    }
    if (code < 0xFF && read_idx < length) {
      if (write_idx >= max_out) return -1;
      output[write_idx++] = 0;
    }
  }
  return (int)write_idx;
}

inline size_t volora_pack_frame(
    uint8_t cmd,
    uint8_t seq,
    const uint8_t* payload,
    uint16_t len,
    uint8_t* out_cobs_with_delim) {
  uint8_t raw[300];
  raw[0] = cmd;
  raw[1] = seq;
  raw[2] = (uint8_t)(len & 0xFF);
  raw[3] = (uint8_t)((len >> 8) & 0xFF);
  if (len > 0 && payload != nullptr) {
    memcpy(&raw[4], payload, len);
  }
  uint16_t crc = volora_crc16_ccitt(raw, 4 + len);
  raw[4 + len]     = (uint8_t)(crc & 0xFF);
  raw[4 + len + 1] = (uint8_t)((crc >> 8) & 0xFF);
  size_t enc_len = volora_cobs_encode(raw, 6 + len, out_cobs_with_delim);
  out_cobs_with_delim[enc_len] = 0x00;
  return enc_len + 1;
}
