#pragma once
/*
 * Zero-dependency minimal I2C OLED driver for Heltec V4.3 (0.96" 128x64 SSD1315/SSD1306).
 * Uses ONLY built-in Arduino Wire.h so no extra display library is required.
 * Gracefully self-disables if no OLED responds at I2C 0x3C (e.g. screenless V4.3 SKU).
 */

#include <Arduino.h>
#include <Wire.h>
#include "board_pins.h"

class MiniOled {
 public:
  bool begin() {
    pinMode(PIN_VEXT_CTRL, OUTPUT);
    digitalWrite(PIN_VEXT_CTRL, LOW);  // Active LOW powers Vext / OLED on V4.3 R2
    delay(15);

    pinMode(PIN_OLED_RST, OUTPUT);
    digitalWrite(PIN_OLED_RST, LOW);
    delay(10);
    digitalWrite(PIN_OLED_RST, HIGH);
    delay(15);

    Wire.begin(PIN_OLED_SDA, PIN_OLED_SCL, 400000);
    Wire.beginTransmission(OLED_I2C_ADDR);
    if (Wire.endTransmission() != 0) {
      present_ = false;
      return false;
    }
    present_ = true;

    static const uint8_t init_cmds[] = {
      0xAE,       // Display OFF
      0xD5, 0x80, // Clock divide
      0xA8, 0x3F, // Multiplex 64
      0xD3, 0x00, // Display offset
      0x40,       // Start line 0
      0x8D, 0x14, // Charge pump ON
      0x20, 0x00, // Horizontal addressing mode
      0xA1,       // Segment remap
      0xC8,       // COM scan dec
      0xDA, 0x12, // COM pins
      0x81, 0x7F, // Contrast
      0xD9, 0xF1, // Pre-charge
      0xDB, 0x40, // VCOMH
      0xA4,       // Resume RAM
      0xA6,       // Normal display
      0xAF        // Display ON
    };
    sendCmds(init_cmds, sizeof(init_cmds));
    clear();
    flush();
    return true;
  }

  bool isPresent() const { return present_; }

  void clear() { memset(fb_, 0, sizeof(fb_)); }

  // Draw ASCII text on page row (0..7), column x (0..127)
  void drawText(uint8_t row, uint8_t x, const char* text) {
    if (!present_ || row >= 8) return;
    while (*text && x <= 122) {
      drawChar(row, x, *text++);
      x += 6;
    }
  }

  void flush() {
    if (!present_) return;
    static const uint8_t addr_cmds[] = {0x21, 0, 127, 0x22, 0, 7};
    sendCmds(addr_cmds, sizeof(addr_cmds));
    for (size_t i = 0; i < sizeof(fb_); i += 16) {
      Wire.beginTransmission(OLED_I2C_ADDR);
      Wire.write(0x40);
      Wire.write(&fb_[i], 16);
      Wire.endTransmission();
    }
  }

 private:
  bool present_ = false;
  uint8_t fb_[128 * 8];

  void sendCmds(const uint8_t* cmds, size_t n) {
    Wire.beginTransmission(OLED_I2C_ADDR);
    Wire.write(0x00);
    Wire.write(cmds, n);
    Wire.endTransmission();
  }

  // Compact 5x7 uppercase/digits/punctuation glyph lookup
  static void getGlyph(char c, uint8_t out[5]) {
    if (c >= 'a' && c <= 'z') c = (char)(c - 32);
    switch (c) {
      case '0': { const uint8_t g[5]={0x3E,0x51,0x49,0x45,0x3E}; memcpy(out,g,5); return; }
      case '1': { const uint8_t g[5]={0x00,0x42,0x7F,0x40,0x00}; memcpy(out,g,5); return; }
      case '2': { const uint8_t g[5]={0x42,0x61,0x51,0x49,0x46}; memcpy(out,g,5); return; }
      case '3': { const uint8_t g[5]={0x21,0x41,0x45,0x4B,0x31}; memcpy(out,g,5); return; }
      case '4': { const uint8_t g[5]={0x18,0x14,0x12,0x7F,0x10}; memcpy(out,g,5); return; }
      case '5': { const uint8_t g[5]={0x27,0x45,0x45,0x45,0x39}; memcpy(out,g,5); return; }
      case '6': { const uint8_t g[5]={0x3C,0x4A,0x49,0x49,0x30}; memcpy(out,g,5); return; }
      case '7': { const uint8_t g[5]={0x01,0x71,0x09,0x05,0x03}; memcpy(out,g,5); return; }
      case '8': { const uint8_t g[5]={0x36,0x49,0x49,0x49,0x36}; memcpy(out,g,5); return; }
      case '9': { const uint8_t g[5]={0x06,0x49,0x49,0x29,0x1E}; memcpy(out,g,5); return; }
      case 'A': { const uint8_t g[5]={0x7E,0x11,0x11,0x11,0x7E}; memcpy(out,g,5); return; }
      case 'B': { const uint8_t g[5]={0x7F,0x49,0x49,0x49,0x36}; memcpy(out,g,5); return; }
      case 'C': { const uint8_t g[5]={0x3E,0x41,0x41,0x41,0x22}; memcpy(out,g,5); return; }
      case 'D': { const uint8_t g[5]={0x7F,0x41,0x41,0x22,0x1C}; memcpy(out,g,5); return; }
      case 'E': { const uint8_t g[5]={0x7F,0x49,0x49,0x49,0x41}; memcpy(out,g,5); return; }
      case 'F': { const uint8_t g[5]={0x7F,0x09,0x09,0x09,0x01}; memcpy(out,g,5); return; }
      case 'G': { const uint8_t g[5]={0x3E,0x41,0x49,0x49,0x7A}; memcpy(out,g,5); return; }
      case 'H': { const uint8_t g[5]={0x7F,0x08,0x08,0x08,0x7F}; memcpy(out,g,5); return; }
      case 'I': { const uint8_t g[5]={0x00,0x41,0x7F,0x41,0x00}; memcpy(out,g,5); return; }
      case 'K': { const uint8_t g[5]={0x7F,0x08,0x14,0x22,0x41}; memcpy(out,g,5); return; }
      case 'L': { const uint8_t g[5]={0x7F,0x40,0x40,0x40,0x40}; memcpy(out,g,5); return; }
      case 'M': { const uint8_t g[5]={0x7F,0x02,0x0C,0x02,0x7F}; memcpy(out,g,5); return; }
      case 'N': { const uint8_t g[5]={0x7F,0x04,0x08,0x10,0x7F}; memcpy(out,g,5); return; }
      case 'O': { const uint8_t g[5]={0x3E,0x41,0x41,0x41,0x3E}; memcpy(out,g,5); return; }
      case 'P': { const uint8_t g[5]={0x7F,0x09,0x09,0x09,0x06}; memcpy(out,g,5); return; }
      case 'Q': { const uint8_t g[5]={0x3E,0x41,0x51,0x21,0x5E}; memcpy(out,g,5); return; }
      case 'R': { const uint8_t g[5]={0x7F,0x09,0x19,0x29,0x46}; memcpy(out,g,5); return; }
      case 'S': { const uint8_t g[5]={0x46,0x49,0x49,0x49,0x31}; memcpy(out,g,5); return; }
      case 'T': { const uint8_t g[5]={0x01,0x01,0x7F,0x01,0x01}; memcpy(out,g,5); return; }
      case 'U': { const uint8_t g[5]={0x3F,0x40,0x40,0x40,0x3F}; memcpy(out,g,5); return; }
      case 'V': { const uint8_t g[5]={0x1F,0x20,0x40,0x20,0x1F}; memcpy(out,g,5); return; }
      case 'W': { const uint8_t g[5]={0x3F,0x40,0x38,0x40,0x3F}; memcpy(out,g,5); return; }
      case 'X': { const uint8_t g[5]={0x63,0x14,0x08,0x14,0x63}; memcpy(out,g,5); return; }
      case 'Y': { const uint8_t g[5]={0x07,0x08,0x70,0x08,0x07}; memcpy(out,g,5); return; }
      case 'Z': { const uint8_t g[5]={0x61,0x51,0x49,0x45,0x43}; memcpy(out,g,5); return; }
      case ':': { const uint8_t g[5]={0x00,0x36,0x36,0x00,0x00}; memcpy(out,g,5); return; }
      case '.': { const uint8_t g[5]={0x00,0x60,0x60,0x00,0x00}; memcpy(out,g,5); return; }
      case '-': { const uint8_t g[5]={0x08,0x08,0x08,0x08,0x08}; memcpy(out,g,5); return; }
      case '+': { const uint8_t g[5]={0x08,0x08,0x3E,0x08,0x08}; memcpy(out,g,5); return; }
      case '/': { const uint8_t g[5]={0x20,0x10,0x08,0x04,0x02}; memcpy(out,g,5); return; }
      case '%': { const uint8_t g[5]={0x23,0x13,0x08,0x64,0x62}; memcpy(out,g,5); return; }
      default:  { memset(out, 0, 5); return; }
    }
  }

  void drawChar(uint8_t row, uint8_t x, char c) {
    uint8_t g[5];
    getGlyph(c, g);
    uint8_t* dst = &fb_[row * 128 + x];
    memcpy(dst, g, 5);
    dst[5] = 0;
  }
};
