/*
 * VoLoRa RF Modem Firmware — Heltec WiFi LoRa 32 V4.3 (R2)
 * Designed for the generic Espressif `esp32` Arduino Core in Arduino IDE.
 *
 * Arduino IDE Board Settings:
 *   - Board:            "ESP32S3 Dev Module"
 *   - USB CDC On Boot:  "Enabled"
 *   - USB Mode:         "Hardware CDC and JTAG"
 *   - Flash Size:       "16MB (128Mb)"
 *   - PSRAM:            "QSPI PSRAM"       (2MB PSRAM on ESP32-S3R2)
 *   - Partition Scheme: "Default 4MB with spiffs" (or 16M Flash)
 *
 * Required Library:
 *   - RadioLib by Jan Gromes (v7.x)
 *
 * Architecture:
 *   - Core 0 (loop):      Non-blocking USB-CDC COBS parser/encoder + 1 Hz telemetry + OLED
 *   - Core 1 (radioTask): Deterministic SX1262 + KCT8103L FEM state machine driven by DIO1 IRQ
 *                         and shallow TX queue (depth=4) to guarantee zero bufferbloat.
 *
 * SAFETY WARNING:
 *   NEVER transmit without a 915 MHz antenna connected to the IPEX/SMA connector.
 *   For bench testing (< 5 meters apart), keep TX power <= +4 dBm to avoid RX LNA saturation
 *   and PA overheating on continuous video duty cycle.
 */

#include <Arduino.h>
#include <SPI.h>
#include <RadioLib.h>

#include "board_pins.h"
#include "volora_cobs.h"
#include "oled_mini.h"

#define VOLORA_ENABLE_OLED 1

// Radio & SPI objects
static SPIClass loraSpi(FSPI);
static SX1262 radio = new Module(
    PIN_LORA_NSS,
    PIN_LORA_DIO1,
    PIN_LORA_RST,
    PIN_LORA_BUSY,
    loraSpi
);

#if VOLORA_ENABLE_OLED
static MiniOled oled;
#endif

// FreeRTOS Primitives
struct TxJob {
  uint8_t seq;
  uint8_t len;
  uint8_t data[OTA_MAX_BYTES];
};

enum RadioCtrlType : uint8_t {
  RCTRL_SET_PHY  = 1,
  RCTRL_SET_MODE = 2,
};

struct RadioCtrlJob {
  RadioCtrlType type;
  uint8_t seq;
  CmdSetPhyPayload phy;
  uint8_t mode;
};

static QueueHandle_t txQueue   = nullptr;
static QueueHandle_t ctrlQueue = nullptr;
static SemaphoreHandle_t serialMux = nullptr;
static TaskHandle_t radioTaskHandle = nullptr;

// Shared Telemetry & State (updated on Core 1, read on Core 0)
static volatile bool g_radio_ok = false;
static volatile bool g_in_tx = false;
static volatile bool g_rx_irq_flag = false;
static volatile uint8_t g_mode = MODE_RX_CONT;

static volatile uint32_t g_tx_pkts = 0;
static volatile uint32_t g_rx_pkts = 0;
static volatile uint16_t g_crc_errors = 0;
static volatile uint16_t g_tx_drops = 0;
static volatile int16_t  g_last_rssi_x10 = 0;
static volatile int8_t   g_last_snr_x4 = 0;
static volatile uint32_t g_airtime_window_us = 0;
static volatile uint8_t  g_duty_pct = 0;

static CmdSetPhyPayload g_active_phy = {
  MOD_LORA,       // modulation
  915250000UL,    // freq_hz (915.25 MHz — Brazil ANATEL ISM)
  500000UL,       // bw_or_br_hz (500 kHz)
  5,              // sf = SF5
  5,              // cr_denom = 4/5
  12,             // preamble_len = 12 (SX1262 datasheet min for SF5/SF6)
  0x12,           // sync_word (private network)
  2,              // tx_power_dbm (BENCH SAFE. +2 dBm SX1262 -> ~+12-14 dBm out of KCT8103L)
  0x07,           // flags: CRC ON | Explicit Header | FEM PA ON
  0
};

// Thread-safe COBS Frame Transmitter over Native USB CDC
static void sendSerialFrame(uint8_t cmd, uint8_t seq, const void* payload, uint16_t len) {
  uint8_t enc[310];
  size_t enc_len = volora_pack_frame(cmd, seq, (const uint8_t*)payload, len, enc);
  if (xSemaphoreTake(serialMux, pdMS_TO_TICKS(50)) == pdTRUE) {
    Serial.write(enc, enc_len);
    xSemaphoreGive(serialMux);
  }
}

// DIO1 Hardware Interrupt Handler (IRAM)
static void IRAM_ATTR onDio1Rise() {
  if (!g_in_tx) {
    g_rx_irq_flag = true;
    BaseType_t woken = pdFALSE;
    if (radioTaskHandle != nullptr) {
      vTaskNotifyGiveFromISR(radioTaskHandle, &woken);
      if (woken) portYIELD_FROM_ISR();
    }
  }
}

// Heltec V4.3 KCT8103L RF Front-End Power & Enable
static void initFemHardware(bool enable_pa_path) {
  pinMode(PIN_FEM_VFEM, OUTPUT);
  pinMode(PIN_FEM_CSD, OUTPUT);
  pinMode(PIN_FEM_TX_EN, OUTPUT);

  digitalWrite(PIN_FEM_VFEM, HIGH);   // Power on KCT8103L front-end rail
  digitalWrite(PIN_FEM_CSD, HIGH);    // Enable KCT8103L chip
  digitalWrite(PIN_FEM_TX_EN, LOW);   // Default to RX LNA active
  delay(5);

  if (enable_pa_path) {
    // RadioLib automatically drives PIN_FEM_TX_EN HIGH during TX and LOW during RX/Standby
    radio.setRfSwitchPins(RADIOLIB_NC, PIN_FEM_TX_EN);
  } else {
    // Bypass / low-power bench mode: keep CTX LOW
    radio.setRfSwitchPins(RADIOLIB_NC, RADIOLIB_NC);
    digitalWrite(PIN_FEM_TX_EN, LOW);
  }
}

// Apply LoRa or GFSK PHY Configuration to SX1262
static int applyPhyConfig(const CmdSetPhyPayload& cfg) {
  g_in_tx = true;
  radio.standby();

  float freq_mhz = (float)cfg.freq_hz / 1e6f;
  int8_t sx_drive = cfg.tx_power_dbm;
  if (sx_drive < SX1262_MIN_DRIVE_DBM) sx_drive = SX1262_MIN_DRIVE_DBM;
  if (sx_drive > SX1262_MAX_DRIVE_DBM) sx_drive = SX1262_MAX_DRIVE_DBM;

  bool crc_on = (cfg.flags & 0x01) != 0;
  bool exp_hdr = (cfg.flags & 0x02) != 0;
  bool fem_pa = (cfg.flags & 0x04) != 0;

  int st = RADIOLIB_ERR_NONE;
  if (cfg.modulation == MOD_LORA) {
    float bw_khz = (float)cfg.bw_or_br_hz / 1000.0f;
    st = radio.begin(
        freq_mhz,
        bw_khz,
        cfg.sf,
        cfg.cr_denom,
        cfg.sync_word,
        sx_drive,
        cfg.preamble_len,
        LORA_TCXO_VOLTAGE,
        false  // Use internal DC-DC regulator for lower heat
    );
    if (st == RADIOLIB_ERR_NONE) {
      radio.setCRC(crc_on ? 2 : 0);
      if (exp_hdr) {
        radio.explicitHeader();
      } else {
        radio.implicitHeader(OTA_MAX_BYTES);
      }
      // SX1262 requires LowDataRateOptimize when T_sym >= 16.38 ms
      float t_sym_ms = ((float)(1UL << cfg.sf) / (float)cfg.bw_or_br_hz) * 1000.0f;
      radio.forceLDRO(t_sym_ms >= 16.38f);
    }
  } else {
    // Optional SX1262 GFSK Mode (up to 300 kbps)
    float br_kbps = (float)cfg.bw_or_br_hz / 1000.0f;
    float freq_dev_khz = br_kbps * 0.5f;
    float rx_bw_khz = min(467.0f, max(117.3f, br_kbps * 2.4f));
    st = radio.beginFSK(
        freq_mhz,
        br_kbps,
        freq_dev_khz,
        rx_bw_khz,
        sx_drive,
        32,  // preamble bits
        LORA_TCXO_VOLTAGE,
        false
    );
    if (st == RADIOLIB_ERR_NONE) {
      uint8_t sw[3] = {0xD3, 0x91, cfg.sync_word};
      radio.setSyncWord(sw, 3);
      radio.setCRC(crc_on ? 2 : 0);
      radio.variablePacketLengthMode(OTA_MAX_BYTES);
    }
  }

  if (st == RADIOLIB_ERR_NONE) {
    radio.setDio2AsRfSwitch(true);
    radio.setRxBoostedGainMode(true);
    radio.setCurrentLimit(140.0f);
    initFemHardware(fem_pa);
    g_active_phy = cfg;
    g_radio_ok = true;
  } else {
    g_radio_ok = false;
  }

  g_rx_irq_flag = false;
  g_in_tx = false;
  if (g_radio_ok && g_mode == MODE_RX_CONT) {
    radio.startReceive();
  }
  return st;
}

// Core 1: Deterministic RF Engine Task
static void radioTask(void* /*param*/) {
  loraSpi.begin(PIN_LORA_SCK, PIN_LORA_MISO, PIN_LORA_MOSI, PIN_LORA_NSS);
  initFemHardware(true);
  applyPhyConfig(g_active_phy);

  pinMode(PIN_LORA_DIO1, INPUT);
  attachInterrupt(digitalPinToInterrupt(PIN_LORA_DIO1), onDio1Rise, RISING);

  uint8_t rx_buf[OTA_MAX_BYTES];
  uint8_t evt_buf[sizeof(EvtRxPktHeader) + OTA_MAX_BYTES];

  for (;;) {
    // 1. Process high-priority radio control commands (PHY / Mode switch)
    RadioCtrlJob cjob;
    while (xQueueReceive(ctrlQueue, &cjob, 0) == pdTRUE) {
      int st = RADIOLIB_ERR_NONE;
      if (cjob.type == RCTRL_SET_PHY) {
        st = applyPhyConfig(cjob.phy);
      } else if (cjob.type == RCTRL_SET_MODE) {
        g_mode = cjob.mode;
        if (g_radio_ok) {
          if (g_mode == MODE_RX_CONT) {
            radio.startReceive();
          } else {
            radio.standby();
          }
        }
      }
      // Ack control command via EVT_TX_DONE (air_time_us = 0)
      EvtTxDonePayload ack{};
      ack.tx_seq = cjob.seq;
      ack.status = (st == RADIOLIB_ERR_NONE) ? 0 : (int8_t)max(-127, st);
      ack.tx_slots_free = (uint8_t)uxQueueSpacesAvailable(txQueue);
      ack.air_time_us = 0;
      sendSerialFrame(EVT_TX_DONE, cjob.seq, &ack, sizeof(ack));
    }

    // 2. Service RX interrupt immediately (lowest latency for TDD feedback!)
    if (g_rx_irq_flag && g_radio_ok) {
      g_rx_irq_flag = false;
      uint32_t rx_ts = micros();
      size_t pkt_len = radio.getPacketLength();
      if (pkt_len == 0 || pkt_len > OTA_MAX_BYTES) {
        pkt_len = OTA_MAX_BYTES;
      }
      int st = radio.readData(rx_buf, pkt_len);
      // Immediately re-arm RX before talking over USB so we never miss back-to-back packets!
      if (g_mode == MODE_RX_CONT) {
        radio.startReceive();
      }

      if (st == RADIOLIB_ERR_NONE && pkt_len > 0) {
        float rssi = radio.getRSSI();
        float snr  = (g_active_phy.modulation == MOD_LORA) ? radio.getSNR() : 0.0f;
        float ferr = (g_active_phy.modulation == MOD_LORA) ? radio.getFrequencyError() : 0.0f;

        g_rx_pkts++;
        g_last_rssi_x10 = (int16_t)lroundf(rssi * 10.0f);
        g_last_snr_x4   = (int8_t)constrain((int)lroundf(snr * 4.0f), -128, 127);

        EvtRxPktHeader hdr{};
        hdr.rx_time_us  = rx_ts;
        hdr.rssi_x10    = g_last_rssi_x10;
        hdr.snr_x4      = g_last_snr_x4;
        hdr.freq_err_hz = (int32_t)lroundf(ferr);

        memcpy(evt_buf, &hdr, sizeof(hdr));
        memcpy(evt_buf + sizeof(hdr), rx_buf, pkt_len);
        sendSerialFrame(EVT_RX_PKT, (uint8_t)(g_rx_pkts & 0xFF), evt_buf, (uint16_t)(sizeof(hdr) + pkt_len));
      } else if (st == RADIOLIB_ERR_CRC_MISMATCH) {
        g_crc_errors++;
      }
    }

    // 3. Transmit next queued OTA packet if available
    TxJob job;
    if (g_radio_ok && xQueueReceive(txQueue, &job, 0) == pdTRUE) {
      digitalWrite(PIN_LED_WHITE, HIGH);
      g_in_tx = true;
      uint32_t t0 = micros();
      int st = radio.transmit(job.data, job.len);
      uint32_t air_us = micros() - t0;
      g_rx_irq_flag = false;
      g_in_tx = false;

      // Immediately pivot back to Continuous RX after TX burst packet!
      if (g_mode == MODE_RX_CONT) {
        radio.startReceive();
      }
      digitalWrite(PIN_LED_WHITE, LOW);

      if (st == RADIOLIB_ERR_NONE) {
        g_tx_pkts++;
        g_airtime_window_us += air_us;
      }

      EvtTxDonePayload done{};
      done.tx_seq        = job.seq;
      done.status        = (st == RADIOLIB_ERR_NONE) ? 0 : (int8_t)max(-127, st);
      done.tx_slots_free = (uint8_t)uxQueueSpacesAvailable(txQueue);
      done.air_time_us   = air_us;
      sendSerialFrame(EVT_TX_DONE, job.seq, &done, sizeof(done));
      continue;  // Drain back-to-back TX queue with minimum IFS!
    }

    // Sleep briefly until DIO1 interrupt or new TX/CTRL notification (max 2 ms)
    ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(2));
  }
}

// Core 0: Process Verified COBS Frame from Host PC
static void handleHostFrame(const uint8_t* cobs_buf, size_t cobs_len) {
  uint8_t decoded[300];
  int dec_len = volora_cobs_decode(cobs_buf, cobs_len, decoded, sizeof(decoded));
  if (dec_len < 6) return;

  uint16_t rx_crc   = (uint16_t)decoded[dec_len - 2] | ((uint16_t)decoded[dec_len - 1] << 8);
  uint16_t calc_crc = volora_crc16_ccitt(decoded, (size_t)(dec_len - 2));
  if (rx_crc != calc_crc) return;

  uint8_t cmd = decoded[0];
  uint8_t seq = decoded[1];
  uint16_t payload_len = (uint16_t)decoded[2] | ((uint16_t)decoded[3] << 8);
  if ((size_t)(4 + payload_len + 2) != (size_t)dec_len) return;
  const uint8_t* payload = &decoded[4];

  switch (cmd) {
    case CMD_PING: {
      EvtPongPayload pong{};
      pong.proto_ver      = 1;
      pong.hw_rev         = HELTEC_V4_REV_43 ? 43 : 42;
      pong.radio_ok       = g_radio_ok ? 1 : 0;
      pong.tx_queue_depth = (uint8_t)TX_QUEUE_DEPTH;
      pong.uptime_ms      = millis();
      sendSerialFrame(EVT_PONG, seq, &pong, sizeof(pong));
      break;
    }

    case CMD_SET_PHY: {
      if (payload_len == sizeof(CmdSetPhyPayload)) {
        RadioCtrlJob job{};
        job.type = RCTRL_SET_PHY;
        job.seq  = seq;
        memcpy(&job.phy, payload, sizeof(CmdSetPhyPayload));
        xQueueSend(ctrlQueue, &job, pdMS_TO_TICKS(20));
        if (radioTaskHandle) xTaskNotifyGive(radioTaskHandle);
      }
      break;
    }

    case CMD_SET_MODE: {
      if (payload_len >= 1) {
        RadioCtrlJob job{};
        job.type = RCTRL_SET_MODE;
        job.seq  = seq;
        job.mode = payload[0];
        xQueueSend(ctrlQueue, &job, pdMS_TO_TICKS(20));
        if (radioTaskHandle) xTaskNotifyGive(radioTaskHandle);
      }
      break;
    }

    case CMD_TX_PKT: {
      if (payload_len >= 1 && payload_len <= OTA_MAX_BYTES) {
        TxJob job{};
        job.seq = seq;
        job.len = (uint8_t)payload_len;
        memcpy(job.data, payload, payload_len);
        if (xQueueSend(txQueue, &job, 0) != pdTRUE) {
          // Shallow queue full -> report immediate backpressure drop (no bufferbloat!)
          g_tx_drops++;
          EvtTxDonePayload drop{};
          drop.tx_seq        = seq;
          drop.status        = -120;  // Queue full
          drop.tx_slots_free = 0;
          drop.air_time_us   = 0;
          sendSerialFrame(EVT_TX_DONE, seq, &drop, sizeof(drop));
        } else if (radioTaskHandle) {
          xTaskNotifyGive(radioTaskHandle);
        }
      }
      break;
    }

    default:
      break;
  }
}

#if VOLORA_ENABLE_OLED
static void updateOled(float temp_c) {
  if (!oled.isPresent()) return;
  char line[24];
  oled.clear();
  snprintf(line, sizeof(line), "VOLORA V4.%d %s", HELTEC_V4_REV_43 ? 3 : 2, g_radio_ok ? "OK" : "ERR");
  oled.drawText(0, 0, line);

  if (g_active_phy.modulation == MOD_LORA) {
    snprintf(line, sizeof(line), "SF%u BW%lu %luM",
             g_active_phy.sf,
             (unsigned long)(g_active_phy.bw_or_br_hz / 1000UL),
             (unsigned long)(g_active_phy.freq_hz / 1000000UL));
  } else {
    snprintf(line, sizeof(line), "GFSK %luk %luM",
             (unsigned long)(g_active_phy.bw_or_br_hz / 1000UL),
             (unsigned long)(g_active_phy.freq_hz / 1000000UL));
  }
  oled.drawText(2, 0, line);

  snprintf(line, sizeof(line), "TX:%lu RX:%lu", (unsigned long)g_tx_pkts, (unsigned long)g_rx_pkts);
  oled.drawText(3, 0, line);

  snprintf(line, sizeof(line), "RSSI:%d SNR:%d", (int)(g_last_rssi_x10 / 10), (int)(g_last_snr_x4 / 4));
  oled.drawText(5, 0, line);

  snprintf(line, sizeof(line), "DC:%u%% T:%dC PWR:%d", g_duty_pct, (int)lroundf(temp_c), (int)g_active_phy.tx_power_dbm);
  oled.drawText(7, 0, line);
  oled.flush();
}
#endif

void setup() {
  pinMode(PIN_LED_WHITE, OUTPUT);
  digitalWrite(PIN_LED_WHITE, LOW);

  // Native ESP32-S3 USB CDC (baudrate ignored by USB Full-Speed; big RX buffer prevents overflow)
  Serial.setRxBufferSize(4096);
  Serial.begin(921600);

  serialMux = xSemaphoreCreateMutex();
  txQueue   = xQueueCreate(TX_QUEUE_DEPTH, sizeof(TxJob));
  ctrlQueue = xQueueCreate(4, sizeof(RadioCtrlJob));

#if VOLORA_ENABLE_OLED
  oled.begin();
#endif

  // Pin deterministic RF engine to Core 1 (Arduino loop runs on Core 1 by default on ESP32-S3,
  // or Core 0 when ARDUINO_RUNNING_CORE=0. Running radioTask at higher priority guarantees preemptive RF timing)
  xTaskCreatePinnedToCore(
      radioTask,
      "volora_rf",
      6144,
      nullptr,
      4,
      &radioTaskHandle,
      0  // Core 0 dedicated to RF ISR/SPI; Core 1 handles USB CDC + OLED
  );
}

void loop() {
  static uint8_t rx_frame[312];
  static size_t  rx_pos = 0;
  static uint32_t last_telem_ms = 0;
  static uint32_t last_oled_ms  = 0;

  // 1. Drain native USB CDC non-blockingly and split on 0x00 COBS delimiter
  while (Serial.available() > 0) {
    int b = Serial.read();
    if (b < 0) break;
    if (b == 0x00) {
      if (rx_pos > 0) {
        handleHostFrame(rx_frame, rx_pos);
        rx_pos = 0;
      }
    } else if (rx_pos < sizeof(rx_frame)) {
      rx_frame[rx_pos++] = (uint8_t)b;
    } else {
      // Oversized garbage frame -> reset and resync on next 0x00
      rx_pos = 0;
    }
  }

  uint32_t now = millis();

  // 2. Emit 1 Hz telemetry frame (temperature + TX duty cycle + queue health)
  if (now - last_telem_ms >= 1000) {
    uint32_t dt_ms = now - last_telem_ms;
    last_telem_ms = now;

    uint32_t air_us = g_airtime_window_us;
    g_airtime_window_us = 0;
    uint32_t pct = (dt_ms > 0) ? (air_us / (dt_ms * 10UL)) : 0;
    g_duty_pct = (uint8_t)min(100UL, pct);

    float temp_c = temperatureRead();
    EvtTelemetryPayload t{};
    t.uptime_ms      = now;
    t.tx_pkts        = g_tx_pkts;
    t.rx_pkts        = g_rx_pkts;
    t.crc_errors     = g_crc_errors;
    t.tx_drops       = g_tx_drops;
    t.temp_c_x10     = (int16_t)lroundf(temp_c * 10.0f);
    t.duty_cycle_pct = g_duty_pct;
    t.tx_slots_free  = (uint8_t)uxQueueSpacesAvailable(txQueue);
    sendSerialFrame(EVT_TELEMETRY, 0, &t, sizeof(t));

#if VOLORA_ENABLE_OLED
    if (now - last_oled_ms >= 500) {
      last_oled_ms = now;
      updateOled(temp_c);
    }
#endif
  }

  delay(1);
}
