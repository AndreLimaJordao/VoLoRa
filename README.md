<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/volora_icon_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/volora_icon.svg" />
    <img src="docs/volora_icon.svg" alt="VoLoRa Logo" width="380" />
  </picture>
</p>

# VoLoRa

![Language](https://img.shields.io/badge/language-Python_3.10%2B_%7C_C%2B%2B-blue.svg)
![Band](https://img.shields.io/badge/RF-915_MHz_ISM-10b981.svg)
![License](https://img.shields.io/badge/license-Apache_2.0-lightgrey.svg)
![Status](https://img.shields.io/badge/status-Active_Development-yellow.svg)

**VoLoRa** (*Video over LoRa®*) is a suite of ultra-low-bitrate video and audio CODECs, a loss-tolerant P2P protocol, systematic FEC, and a physical-layer driver/simulator for live video transmission over **915 MHz LoRa**.

---

## Architecture

```mermaid
graph LR
    subgraph HostTX [Host TX]
        SRC[Video Input] --> NORM[Normalize: Resolution + Fit + Color]
        NORM --> CODEC[CODEC: DCT / KLT / Wavelet / RVQ-3 / AV]
        CODEC --> FEC[Cauchy RS-FEC GF2⁸ + UEP]
        FEC --> OTA[OTA Header 8B + COBS/CRC16]
    end
    subgraph RF [915 MHz ISM, Half-Duplex TDD]
        TXM[LoRa Modem] -->|DATA_BASE / FEC / ENH / AUDIO| RXM[LoRa Modem]
        RXM -.->|CTRL_FB: RSSI / SNR / Loss| TXM
        TXM -.->|CTRL_RECONFIG: Dynamic PHY Switch| RXM
    end
    subgraph HostRX [Host RX]
        RXO[Unpack COBS + OTA] --> DEFEC[De-FEC Cauchy RS]
        DEFEC --> DEC[Auto-Detect Decoder + Audio]
        DEC --> OUT[Video Output]
    end
    OTA -->|USB-CDC| TXM
    RXM -->|USB-CDC| RXO
```

---

## Features

- **6 Video Modes ordered by family (`0x01..0x07`) + Audio (AV)**: the 8 kHz voice channel (`DATA_AUDIO`, ~2.4–4.8 kbps with VAD) can be enabled on any video mode (`--audio`).
- **Selectable ChaCha20 Encryption (`PacketFlags.CRYPTO`)**: per-packet RFC 8439 stream cipher with a nonce derived from the OTA header, 0 bytes of payload overhead, resilient to packet loss, enabled via `--crypto-key`.
- **Activatable Region-of-Interest (ROI) Coding (`--roi`)**: prioritizes tiles with motion, edges, and faces (optional Haar cascade), concentrating Base, Enhancement, and RVQ Stage-3 bits where the eye focuses.
- **Systematic Cauchy Reed-Solomon in GF(2⁸)**: recovers any subset of up to `M` lost packets (data or parity) with variable-length payloads.
- **Dynamic PHY Profile Switching (`CTRL_RECONFIG`)**: adapts SF/BW in real time based on RSSI/SNR/loss, supporting a custom profile subset, live pause/resume, and automatic safety revert.

---

## CODEC Modes

| Mode | `CodecProfile` | Flag `--codec` | Protection | Best Use Case |
| :--- | :---: | :---: | :---: | :--- |
| **VoLoRa-DCT (EEP)** | `0x01` / `0x02` | `dct` | EEP | Clean links / maximum simplicity and fluidity |
| **VoLoRa-DCT-UEP** | `0x03` | `dct_uep` | UEP | 2-layer DCT (low + high frequencies) with zero drift |
| **VoLoRa-KLT-UEP** | `0x04` | `klt` | UEP | Adaptive Switched KLT (8 orthonormal Kodak bases, 3 bits/block) |
| **VoLoRa-Wavelet-UEP** | `0x05` | `wavelet` | UEP | Scalable CDF 5/3 baseline + intra-packet spatial prediction |
| **VoLoRa-Wavelet-Compact** | `0x06` | `compact` | UEP | High efficiency: continuous bit-packing, `zlib`, GMC, and dynamic budget |
| **VoLoRa-Neural-VQ (RVQ-3)** | `0x07` | `neural` | UEP | 3-stage RVQ (`base` + `enh` + conditional `enh2`) pre-trained on Kodak |
| **+ 8 kHz Audio (AV)** | `PacketType.DATA_AUDIO` | `--audio` (or `--codec av`) | Orthogonal | Combines 8 kHz voice (sparse DCT + VAD) with any mode, sharing video bandwidth |

---

## PHY Profiles (915 MHz ISM — SX1262)

| Profile | Modulation | SF / Bitrate | BW | ToA (255 B) | Typical Usage |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `PT_GFSK_100K` | GFSK | 100 kbps | — | ~21 ms | Short range / maximum FPS |
| `P0_SF5_BW500` | LoRa | SF5 | 500 kHz | ~34.6 ms | Bench / short field (~35–45 kbps) |
| `P1_SF6_BW500` | LoRa | SF6 | 500 kHz | ~58 ms | Balanced (~22–28 kbps) |
| `P2_SF7_BW500` | LoRa | SF7 | 500 kHz | ~99.9 ms | Long range (~14–16 kbps) |
| `P3_SF8_BW500` | LoRa | SF8 | 500 kHz | ~178 ms | Very long range (~8 kbps, ideal B&W) |
| `P4_SF9_BW500` | LoRa | SF9 | 500 kHz | ~312.6 ms | Survival link (~4.5 kbps, 1 fps B&W) |
| `P5_SF7_BW125` | LoRa | SF7 | 125 kHz | ~399 ms | Narrowband / high sensitivity |

---

## Project Structure

```text
volora/
├── phy.py                   # SX1262 physical-layer simulation (ToA SF5–SF12, GFSK, 915 MHz profiles)
├── protocol.py              # 8B OTA header, CodecProfile (0x01..0x07), COBS + CRC-16
├── crypto.py                # Selectable ChaCha20 encryption (RFC 8439, 0B overhead)
├── roi.py                   # Region-of-Interest detection (motion + edges + optional face)
├── codec_registry.py        # Central encoder factory and auto-detect DecoderPool
├── fec.py                   # Systematic Cauchy Reed-Solomon in GF(2⁸)
├── channel.py               # RadioLink interface + half-duplex Gilbert-Elliott simulator
├── modem_serial.py          # Thread-safe USB-CDC driver for Heltec V4.3 (R2)
├── media.py                 # Input normalization (resolution/fit/color), sources, and serial ports
├── wavelet_ops.py           # Matrix CDF 5/3 DWT, GMC, Diamond Search, and deblocking
├── codec.py                 # VoLoRa-DCT (EEP) + fast BitWriter/BitReader
├── codec_dct_uep.py         # VoLoRa-DCT-UEP (2-layer DCT with zero drift)
├── codec_klt_uep.py         # VoLoRa-KLT-UEP (Switched 8-class KLT, Kodak bases)
├── codec_wavelet.py         # VoLoRa-Wavelet-UEP (CDF 5/3 + spatial prediction)
├── codec_wavelet_compact.py # VoLoRa-Wavelet-Compact (bit-packing, zlib, GMC)
├── codec_neural_vq.py       # VoLoRa-Neural-VQ (3-stage RVQ + pre-trained model)
├── audio_codec.py           # Sparse-DCT voice codec (8 kHz) + LiveAudioIO (sounddevice)
├── phy_adapt.py             # Dynamic PHY profile controller (subset, pause, safety revert)
├── telemetry.py             # Thread-safe per-frame CSV logger
├── pipeline.py              # End-to-end simulation pipelines + PSNR/SSIM
└── models/
    ├── volora_klt_bases.npz      # 8 orthonormal KLT bases (64×64) trained on Kodak
    └── volora_vq_pretrained.npz  # RVQ-3 dictionary (3×256×64) pre-trained on Kodak
firmware/
└── volora_modem_heltec_v43_r2/   # Arduino/RadioLib firmware for Heltec ESP32-S3 LoRa V4.3 (R2) + SX1262
scripts/
├── volora_tx.py             # Standalone CLI transmitter
└── volora_rx.py             # Standalone CLI receiver (auto-detects codec and resolution)
tests/
├── test_volora.py           # Unit test suite (COBS, FEC, ToA, codecs, crypto, ROI, PHY adapt, CSV)
└── test_cpp_serial_interop.py  # Binary C++ (volora_cobs.h) <-> Python interoperability test
```

---

## Getting Started

Requires **Python 3.10+**.

```bash
pip install -e ".[serial]"
# Optional (webcam/MP4, live audio, and plots):
pip install opencv-python sounddevice matplotlib
```

### Command Line

```bash
# 1. On the Receiver PC (start first — auto-detects all codec modes and resolution):
python scripts/volora_rx.py --port COM4 --profile P0_SF5_BW500 --log-csv out/rx.csv

# 2. On the Transmitter PC (e.g. Wavelet-Compact B&W with dynamic SF5/SF6/SF7 switching):
python scripts/volora_tx.py --port COM3 --source webcam --codec compact --color gray --width 128 --height 96 --profile P0_SF5_BW500 --adapt-profiles P0_SF5_BW500,P1_SF6_BW500,P2_SF7_BW500 --power 2 --log-csv out/tx.csv
```

> **RF Warning:** Never transmit without a 915 MHz antenna attached. For bench tests (< 5 m), keep `--power <= 4` (or use `--fem-bypass`).

---

## Verification

```bash
python tests/test_volora.py
python tests/test_cpp_serial_interop.py
```

---

## Real-Hardware OTA Benchmark

End-to-end live over-the-air tests executed on two Heltec WiFi LoRa 32 V4.3 (SX1262) boards placed 220 cm apart in unobstructed indoor Line-of-Sight (LOS), transmitting uncompressed benchmark sequences from [Xiph.org Derf's Test Media Collection](https://media.xiph.org/video/derf/) (`Foreman` and `Coastguard`, `160×112 YCbCr 4:2:0`).

- **RF Configuration:** `915.25 MHz`, `P0_SF5_BW500` (`SF5`, `BW 500 kHz`), `+2 dBm` SX1262 drive (`KCT8103L FEM` active), `25%` Cauchy RS-FEC, TDD `CTRL_FB` every 3 frames.
- **Measurement Protocol:** 30 frames transmitted per run (`12` warm-up + `18` steady-state); PSNR and SSIM are averaged in steady state (post-warmup, frames 13–30) and both the animated GIFs and static snapshots below capture the post-warmup sequence.

### 1. Foreman (Xiph.org) — All 6 CODEC Modes + Full Stack (`ROI + AV + ChaCha20`)

<p align="center">
  <img src="docs/bench/foreman_220cm_ota.gif" alt="VoLoRa Real 915 MHz OTA Benchmark (Animated) - Foreman" width="900" />
</p>

<details>
<summary>Static post-warmup snapshot (PNG)</summary>
<p align="center">
  <img src="docs/bench/foreman_220cm_ota.png" alt="VoLoRa Real 915 MHz OTA Benchmark (Static) - Foreman" width="900" />
</p>
</details>

| Mode | RX Frames | Avg RSSI / SNR | Steady PSNR | Steady SSIM | Achieved FPS | OTA Rate | FEC Rec. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VoLoRa-DCT (EEP)** | 30 / 30 | `-37.0 dBm` / `+9.25 dB` | `28.59 dB` | `0.869` | **2.96 fps** | `19.1 kbps` | `1` |
| **VoLoRa-DCT-UEP** | 30 / 30 | `-37.0 dBm` / `+8.00 dB` | `28.08 dB` | `0.857` | `2.72 fps` | `26.9 kbps` | `0` |
| **VoLoRa-KLT-UEP** | 30 / 30 | `-37.0 dBm` / `+9.25 dB` | **28.87 dB** | `0.873` | `2.84 fps` | `27.6 kbps` | `0` |
| **VoLoRa-Wavelet-UEP** | 30 / 30 | `-38.0 dBm` / `+9.00 dB` | `26.71 dB` | `0.808` | `2.57 fps` | `28.4 kbps` | `2` |
| **VoLoRa-Wavelet-Compact** | 30 / 30 | `-38.0 dBm` / `+9.25 dB` | `27.14 dB` | `0.827` | `2.56 fps` | `28.2 kbps` | `1` |
| **VoLoRa-Neural-VQ (RVQ-3)** | 30 / 30 | `-37.0 dBm` / `+9.25 dB` | `28.56 dB` | **0.884** | `2.50 fps` | `27.7 kbps` | `0` |
| **KLT-UEP + ROI + AV + ChaCha20** | 30 / 30 (+30 audio) | `-38.0 dBm` / `+9.00 dB` | `28.33 dB` | `0.859` | `2.55 fps` | `25.1 kbps` | `0` |

### 2. Coastguard (Xiph.org) — Textured Water & Panning Motion

<p align="center">
  <img src="docs/bench/coastguard_220cm_ota.gif" alt="VoLoRa Real 915 MHz OTA Benchmark (Animated) - Coastguard" width="900" />
</p>

<details>
<summary>Static post-warmup snapshot (PNG)</summary>
<p align="center">
  <img src="docs/bench/coastguard_220cm_ota.png" alt="VoLoRa Real 915 MHz OTA Benchmark (Static) - Coastguard" width="900" />
</p>
</details>

| Mode | RX Frames | Avg RSSI / SNR | Steady PSNR | Steady SSIM | Achieved FPS | OTA Rate | FEC Rec. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VoLoRa-KLT-UEP** | 30 / 30 | `-38.0 dBm` / `+8.75 dB` | **28.31 dB** | `0.809` | **2.81 fps** | `28.4 kbps` | `1` |
| **VoLoRa-Wavelet-Compact** | 30 / 30 | `-37.0 dBm` / `+8.50 dB` | `26.30 dB` | `0.762` | `2.75 fps` | `28.5 kbps` | `0` |
| **VoLoRa-Neural-VQ (RVQ-3)** | 30 / 30 | `-37.0 dBm` / `+9.00 dB` | `28.15 dB` | **0.819** | `2.55 fps` | `28.2 kbps` | `0` |

---

## Mathematical Foundations of the CODEC Modes

All modes share the same objective: representing a luminance frame $X_t \in \mathbb{R}^{H \times W}$ (and optional 4:2:0 chrominance $C_b, C_r$) within an extreme bit budget over a lossy channel while keeping OTA packets strictly independent (MTU = 255 B).
In scalable (UEP) modes, the temporal reference is updated exclusively by the *Base* layer (protected by *RS-FEC* in $\text{GF}(2^8)$ ), guaranteeing no drift if the *Enhancement* layer is lost:

$$\hat{X}_t^{\text{ref}} = \hat{X}_{t-1}^{\text{ref}}(\mathbf{v}) + \hat{R}_{\text{base}}, \qquad \hat{X}_t^{\text{disp}} = \hat{X}_t^{\text{ref}} + \hat{R}_{\text{enh}}$$

### 1. `VoLoRa-DCT (EEP)`: 2D Discrete Cosine Transform
Splits the frame (or temporal residual $R_t = X_t - \hat{X}_{t-1}(\mathbf{v})$ ) into $8 \times 8$ blocks and applies the 2D orthonormal DCT-II:

$$C = D \, X \, D^T, \qquad D_{u,x} = \alpha(u)\cos\!\left(\frac{(2x+1)u\pi}{16}\right), \quad u,x \in \{0,\dots,7\}$$

Coefficients are quantized by a perceptual matrix $Q$ scaled by $q$:

$$\tilde{C}_{u,v} = \mathop{\mathrm{round}}\!\left(\frac{C_{u,v}}{q \cdot Q_{u,v}}\right)$$

They are then scanned in *zig-zag* order and entropy-coded with *Run-Length + Exp-Golomb*. All packets receive uniform RS-FEC protection (EEP).

### 2. `VoLoRa-DCT-UEP`: Two-Layer 2D DCT (Zero Drift)
Applies the same 2D DCT-II $C = D \, R \, D^T$ , partitioning the zig-zag spectrum into two orthogonal bands:
- **Base** ( $k \in [0, K_B-1]$ , low frequencies): carries global structure and dominant energy, travels with strong RS-FEC, and updates $\hat{X}_t^{\text{ref}}$.
- **Enhancement** ( $k \in [K_B, K_E-1]$ , mid/high frequencies): carries sharpness and edges in *best-effort*, added only for display ($\hat{X}_t^{\text{disp}}$).

### 3. `VoLoRa-KLT-UEP`: Adaptive Karhunen-Loève Transform (8 Classes)
Whereas DCT uses fixed cosines, the KLT is the theoretically optimal linear transform for energy compaction of a stationary process, obtained from the eigendecomposition of the covariance matrix $\Sigma = U \Lambda U^T$. Because transmitting $U$ over LoRa is impractical under packet loss, VoLoRa uses *Switched KLT* with 8 orthonormal bases pre-trained on natural photos ( $\{U_c\}_{c=0}^7 \subset \mathbb{R}^{64 \times 64},\; U_c^T U_c = I$ ).

For each vectorized block $\mathbf{x} \in \mathbb{R}^{64}$ , the encoder selects the class $c^* \in \{0,\dots,7\}$ (costing only 3 bits/block) that minimizes $K$-term truncation error:

$$c^* = \arg\min_{c \in \{0,\dots,7\}} \left\| \mathbf{x} - U_{c,1:K}\, U_{c,1:K}^T \mathbf{x} \right\|_2^2, \qquad \mathbf{y} = U_{c^*}^T \mathbf{x}$$

- **Base** (RS-FEC): class indices $c^*$ + top 6 principal components $(y_0,\dots,y_5)$ updates the reference.
- **Enhancement** (*best-effort*): components $(y_6,\dots,y_{23})$ + `zlib` compression.

### 4. `VoLoRa-Wavelet-UEP`: CDF 5/3 Lifting DWT
Applies the separable CDF 5/3 Discrete Wavelet Transform (*LeGall 5/3*) on $16 \times 16$ tiles using integer *lifting* (reversible and free of $8 \times 8$ blocking artifacts):

$$d[n] = x[2n+1] - \left\lfloor \frac{x[2n] + x[2n+2]}{2} \right\rfloor \quad \text{(detail / high-pass)}$$

$$s[n] = x[2n] + \left\lfloor \frac{d[n-1] + d[n] + 2}{4} \right\rfloor \quad \text{(approximation / low-pass)}$$

Multiresolution decomposition splits each tile into $LL_2$ (coarse structure) and $LH, HL, HH$ (horizontal, vertical, and diagonal details). **Base** encodes $LL$ (+ intra-packet spatial prediction) with RS-FEC, **Enhancement** encodes fine detail subbands in *best-effort*.

### 5. `VoLoRa-Wavelet-Compact`: CDF 5/3 + GMC + Continuous Bit-Packing
Keeps the CDF 5/3 decomposition of `Wavelet-UEP` and removes bit waste with three refinements:
1. Global Motion Compensation (GMC): estimates a global vector $\mathbf{g} = (\Delta x, \Delta y)$ for the entire frame before local diamond search ( $\delta\mathbf{v}$ ), minimizing residual energy $R_t = X_t - \hat{X}_{t-1}(\mathbf{g} + \delta\mathbf{v})$ .
2. Continuous bit-packing + `zlib` (LZ77/Huffman): removes byte-alignment padding across tiles inside each MTU packet.
3. Dynamic budget + deblocking: reallocates bits by tile variance and smooths tile seams at the receiver.

### 6. `VoLoRa-Neural-VQ (RVQ-3)`: 3-Stage Residual Vector Quantization
Instead of projecting onto linear bases, normalizes each block $\mathbf{x} \in \mathbb{R}^{64}$ by its mean $\mu$ and standard deviation $\sigma = \frac{1}{8}\|\mathbf{x} - \mu\mathbf{1}\|_2$ , producing the normalized shape $\mathbf{z} = (\mathbf{x} - \mu\mathbf{1})/\sigma$. This shape is approximated as the sum of up to 3 codewords learned offline via K-Means++ in 3 codebooks $\mathcal{C}_1, \mathcal{C}_2, \mathcal{C}_3 \subset \mathbb{R}^{64}$ ($|\mathcal{C}_s| = 256$ , i.e., 8 bits/stage):

1. Stage 1 (Base, RS-FEC): $i_1 = \arg\min_j \|\mathbf{z} - \mathbf{c}_{1,j}\|_2^2$, residual $\mathbf{r}_1 = \mathbf{z} - \mathbf{c}_{1,i_1}$
2. Stage 2 (Enhancement): $i_2 = \arg\min_j \|\mathbf{r}_1 - \mathbf{c}_{2,j}\|_2^2$, residual $\mathbf{r}_2 = \mathbf{r}_1 - \mathbf{c}_{2,i_2}$
3. Stage 3 (Conditional fine enhancement, flag $b_3 \in \{0,1\}$): activated only when $\|\mathbf{r}_2\|_2$ justifies it, $i_3 = \arg\min_j \|\mathbf{r}_2 - \mathbf{c}_{3,j}\|_2^2$

Reconstruction is immediate (table lookups and vector addition):

$$\hat{\mathbf{x}} = \mu\mathbf{1} + \sigma \left( \mathbf{c}_{1,i_1} + \mathbf{c}_{2,i_2} + b_3 \, \mathbf{c}_{3,i_3} \right)$$

### 7. `+ 8 kHz Audio (Universal AV)`: Sparse 1D DCT + VAD on Any Mode
Multiplexes `DATA_AUDIO` packets (`pkt_type = 6`) on the same TDD link with any video mode (`0x01..0x07`). Audio at 8 kHz is segmented with a Hann window $w[n]$ and gated by an energy-based Voice Activity Detector (VAD) ( $\text{RMS} > \tau_{\text{VAD}}$ , saving airtime during silence). Active frames undergo a 1D DCT-II:

$$A[k] = \alpha(k)\sum_{n=0}^{N-1} w[n]a[n]\cos\!\left(\frac{\pi(2n+1)k}{2N}\right)$$

Only the Top-$K$ spectral peaks $(k_m, \hat{A}[k_m])$ are quantized and transmitted (~2.4–4.8 kbps), reconstructed at the receiver via 1D IDCT + *Overlap-Add* (OLA).

---

## Embedded Protocol & Header Standard (`VoLoRa-Wire`)

To support future fully embedded implementations (e.g., DVP/MIPI camera connected directly to ESP32-S3, STM32H7, RP2350, or SoCs with SX1262/LR1121 without a host PC), the protocol defines a *little-endian*, fixed-size, *zero-heap* binary wire format bounded by the 255-byte physical MTU of the SX1262.

### 1. Common OTA Header `v1` (8 bytes) and `v2` Extension (10 bytes)

All over-the-air packets start with the same 8 bytes (`version` in bits `[7:6]` of Byte 0 enables `v1` and `v2` coexistence on the same radio):

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|Ver| Type|Flags|  session_id   |   frame_id    |    pkt_idx    |  Bytes 0..3
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|k_data |m_par  | codec_profile |          sub_header           |  Bytes 4..7
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
| [v2: src_id]  | [v2: dst_id]  |  payload (0..247B v1 / 245B)  |  Bytes 8..N
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                [v2 optional: auth_tag 4B if CRYPTO+AUTH]      |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

| Offset | Field | Bits | Description |
| :---: | :--- | :---: | :--- |
| `0` | `version` | `2` (`[7:6]`) | `0b01` = **VoLoRa v1** (8 B P2P, current); `0b10` = **VoLoRa v2-Embedded** (+2 B `src_id`/`dst_id` for multi-node/mesh networks) |
| `0` | `pkt_type` | `3` (`[5:3]`) | `0=DATA_BASE`, `1=DATA_ENH`, `2=FEC_PARITY`, `3=CTRL_FB`, `4=CTRL_RECONFIG`, `5=BEACON`, `6=DATA_AUDIO`, `7=EXT_TLV` (reserved) |
| `0` | `flags` | `3` (`[2:0]`) | `bit0=FB_REQ` (opens TDD window), `bit1=KEY_SYNC` (frame start/sync), `bit2=CRYPTO` (ChaCha20-encrypted payload) |
| `1` | `session_id` | `8` | Session/network identifier (filters interference from other pairs on the same channel) |
| `2` | `frame_id` | `8` | Cyclic frame counter (`0..255`) |
| `3` | `pkt_idx` | `8` | Index within FEC group (`0..K-1` data, `K..K+M-1` RS parity) |
| `4` | `k_data \| m_parity` | `4 + 4` | Number of data (`K`, 0..15) and parity (`M`, 0..15) packets in the Cauchy RS group over $\text{GF}(2^8)$ |
| `5` | `codec_profile` | `8` | Codec family/mode: `0x01..0x03` DCT, `0x04` KLT, `0x05..0x06` Wavelet, `0x07` Neural-RVQ (`0x80..0xFF` custom embedded profiles) |
| `6..7` | `sub_header` | `16` LE | Dependent on `pkt_type`: `QP` / flags for video; `target_phy_id` for `CTRL_RECONFIG`; `audio_seq` for `DATA_AUDIO` |
| `8..9` | `src_id / dst_id` | `8 + 8` | *(`v2-Embedded` only)* Lightweight source/destination addressing (`0xFF` = broadcast / video multicast) |

### 2. Standardized C99 Structs

```c
#pragma pack(push, 1)

/* OTA Header v1 (8 bytes) */
typedef struct {
    uint8_t  ver_type_flags; /* [7:6]=ver(1), [5:3]=pkt_type, [2:0]=flags */
    uint8_t  session_id;
    uint8_t  frame_id;
    uint8_t  pkt_idx;
    uint8_t  k_m;            /* [7:4]=k_data, [3:0]=m_parity              */
    uint8_t  codec_profile;  /* 0x01..0x07 (ordered by family)            */
    uint16_t sub_header;     /* Little-endian                             */
} volora_ota_hdr_v1_t;

/* v2-Embedded extension (+2 bytes, ver=2) for multi-node / drone networks */
typedef struct {
    volora_ota_hdr_v1_t base;
    uint8_t src_id;          /* Transmitter node ID (0..254)              */
    uint8_t dst_id;          /* Destination node ID (0xFF = broadcast)    */
} volora_ota_hdr_v2_t;

/* Internal video payload header (3 bytes, MCU-independent) */
typedef struct {
    uint8_t flags;           /* [7:5]=QP(0..7), [4]=chroma, [3]=enh,
                                [2]=zlib, [1]=gmc/roi, [0]=reserved       */
    uint8_t tile_count;      /* Number of tiles in this independent pkt   */
    uint8_t dim_byte;        /* [7:4]=tiles_x (1..15), [3:0]=tiles_y      */
} volora_video_hdr_t;

/* CTRL_FB payload (11 bytes) for TDD RX -> TX telemetry */
typedef struct {
    uint8_t  last_frame_id;
    int8_t   rssi_dbm;       /* -128..+127 dBm                            */
    int8_t   snr_x4;         /* 0.25 dB steps (SX1262 register format)    */
    uint8_t  loss_pct;       /* 0..100 %                                  */
    uint8_t  fec_recovered;  /* Packets recovered by RS-FEC in window     */
    uint8_t  suggested_phy;  /* Suggested PHYProfile.profile_id           */
    uint32_t rx_goodput_bps; /* Little-endian                             */
} volora_fb_payload_t;

/* CTRL_RECONFIG payload (4 bytes) for synchronized PHY switching */
typedef struct {
    uint8_t  reconfig_seq;   /* Monotonic anti-duplicate sequence number  */
    uint8_t  target_phy_id;  /* Target PHY profile ID                     */
    uint16_t apply_delay_ms; /* Grace window before switching radio PHY   */
} volora_reconfig_payload_t;

/* Embedded BEACON payload (12 bytes) for discovery and capabilities */
typedef struct {
    uint8_t  hw_caps;        /* bit0=TX, bit1=RX, bit2=AUDIO, bit3=CRYPTO */
    uint8_t  codec_mask;     /* Bitmask of supported CodecProfiles        */
    uint8_t  active_phy_id;  /* Active PHY profile                        */
    int8_t   tx_power_dbm;   /* Configured TX power                       */
    uint16_t batt_mv;        /* Battery voltage in mV                     */
    int16_t  temp_c_x10;     /* Temperature in 0.1 °C                     */
    uint32_t uptime_s;       /* Node uptime in seconds                    */
} volora_beacon_payload_t;

#pragma pack(pop)
```

### 3. Compliance Guidelines for Embedded Implementations

1. **Integer Arithmetic & Flash LUTs**:
   - **`Wavelet-UEP` (`0x05`)** uses purely integer CDF 5/3 *lifting* (`>> 1`, `>> 2`), ideal for FPU-less MCUs (Cortex-M0+/M4, ESP32-C3).
   - **`KLT-UEP` (`0x04`)** and **`Neural-RVQ` (`0x07`)** can store their pre-trained tables directly in Flash quantized as `int8_t` / `Q15`:
     - KLT bases (`8 × 64 × 64 × 2 B`) = **64 KB Flash** (accelerated via SIMD PIE/DSP on ESP32-S3 / ARM CMSIS-DSP).
     - RVQ-3 codebooks (`3 × 256 × 64 × 1 B`) = **48 KB Flash**; decoding requires only 3 table lookups and additions per $8 \times 8$ block.
   - **`zlib` (`flag bit2`) is optional**: memory-constrained MCUs can emit `bit2 = 0` (raw bitstream) and PC/MCU receivers decode it identically.
2. **Typical Memory Budget (160×112 YCbCr 4:2:0)**:
   - Current framebuffer + Base reference + Enhancement cache ≈ **~110 KB SRAM**.
   - RS-FEC group buffers (`15 × 255 B`) + shallow TX queue (`4 × 255 B`) ≈ **~6 KB SRAM** (fits entirely in internal SRAM without PSRAM).
3. **Embedded Security (`PacketFlags.CRYPTO`)**:
   - **Lightweight mode (0 B overhead, `v1` default)**: ChaCha20 (RFC 8439) with a 256-bit key and a 12-byte nonce built directly from the cleartext OTA header (`pkt_type, session_id, frame_id, pkt_idx, k_m, codec_profile, sub_header, "VLRA"`). The SX1262 hardware CRC-16 ensures link integrity.
   - **Authenticated mode (optional `v2-Embedded`)**: appends a truncated **4-byte** Poly1305/SipHash tag at the end of the packet for anti-spoofing protection on open links.
4. **Decoupled Modem Bus (COBS + CRC-16/CCITT)**:
   - Any host MCU/SoC (Raspberry Pi, Jetson, STM32, or ESP32-CAM) can talk to a VoLoRa radio module over UART/USB-CDC/SPI using the same `COBS([cmd:1 | seq:1 | len:2 LE | payload:N | crc16:2 LE]) + 0x00` framing implemented in `volora_cobs.h` and `modem_serial.py`.

---

## License

Licensed under the [Apache License 2.0](LICENSE).

<div align="center">
  Built with ❤️ and 📡 by André L. Jordão!
</div>
