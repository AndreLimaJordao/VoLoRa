#pragma once
/*
 * VoLoRa Modem Hardware Pinout for Heltec WiFi LoRa 32 V4.3 (R2)
 * Target in Arduino IDE (Generic Espressif esp32 core):
 *   Board:            ESP32S3 Dev Module
 *   USB CDC On Boot:  Enabled
 *   USB Mode:         Hardware CDC and JTAG
 *   Flash Size:       16MB (128Mb)
 *   PSRAM:            QSPI PSRAM (2MB on ESP32-S3R2)
 *
 * CRITICAL HARDWARE DIFFERENCE (V4.3 vs V4.2):
 *   Heltec V4.3 uses the KCT8103L RF Front-End (PA + LNA):
 *     - GPIO 7  = VFEM power supply (HIGH = ON)
 *     - GPIO 2  = KCT8103L CSD chip enable (HIGH = ON)
 *     - GPIO 5  = KCT8103L CTX TX/PA switch (HIGH = TX PA, LOW = RX LNA!)
 *   (Older V4.2 used GC1109 with CPS on GPIO 46. Do NOT hold GPIO 5 statically
 *    HIGH on V4.3 or RX loses ~21 dB of LNA gain)
 */

#include <Arduino.h>

// Set to 1 for Heltec V4.3 (KCT8103L on GPIO 5), or 0 for V4.2 (GC1109 on GPIO 46)
#define HELTEC_V4_REV_43  1

// SX1262 SPI2 Bus
static constexpr int PIN_LORA_NSS   = 8;
static constexpr int PIN_LORA_SCK   = 9;
static constexpr int PIN_LORA_MOSI  = 10;
static constexpr int PIN_LORA_MISO  = 11;
static constexpr int PIN_LORA_RST   = 12;
static constexpr int PIN_LORA_BUSY  = 13;
static constexpr int PIN_LORA_DIO1  = 14;

// SX1262 TCXO voltage powered via DIO3
static constexpr float LORA_TCXO_VOLTAGE = 1.8f;

// External RF Front-End Module (FEM: PA + LNA)
static constexpr int PIN_FEM_VFEM   = 7;   // FEM power supply enable (HIGH = ON)
static constexpr int PIN_FEM_CSD    = 2;   // FEM chip enable (HIGH = ON)
#if HELTEC_V4_REV_43
static constexpr int PIN_FEM_TX_EN  = 5;   // KCT8103L CTX: HIGH during TX, LOW during RX
#else
static constexpr int PIN_FEM_TX_EN  = 46;  // GC1109 CPS (V4.2)
#endif

// Safe SX1262 input drive limit into the external KCT8103L PA:
// KCT8103L adds ~10-12 dB gain. Driving SX1262 at +16 dBm reaches ~27-28 dBm ERP.
// Clamp SX1262 internal drive to [-9 .. +16] dBm to prevent PA saturation/overheating!
static constexpr int8_t SX1262_MIN_DRIVE_DBM = -9;
static constexpr int8_t SX1262_MAX_DRIVE_DBM = 16;

// Onboard OLED 0.96" SSD1315 (compatible with SSD1306 at I2C 0x3C)
static constexpr int PIN_VEXT_CTRL  = 36;  // Active LOW on V4.3 R2 (powers OLED & Ve)
static constexpr int PIN_OLED_SDA   = 17;
static constexpr int PIN_OLED_SCL   = 18;
static constexpr int PIN_OLED_RST   = 21;
static constexpr uint8_t OLED_I2C_ADDR = 0x3C;

// Status LED & User Button
static constexpr int PIN_LED_WHITE  = 35;
static constexpr int PIN_BTN_PRG    = 0;

// Radio & Serial Limits
static constexpr size_t OTA_MAX_BYTES   = 255;
static constexpr size_t TX_QUEUE_DEPTH  = 4;   // Shallow queue prevents bufferbloat!
