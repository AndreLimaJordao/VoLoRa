"""Shared media preprocessing, frame sources, and serial port discovery for VoLoRa.

Supports:
- Any input frame dimension/channel layout (2D grayscale, RGB, RGBA, arbitrary aspect ratio)
- Output dimension snapping to multiples of 16 within protocol bounds (16..240)
- Aspect-ratio fit modes: 'crop' (center-crop), 'letterbox' (pad bars), 'stretch'
- Output color modes: 'ycbcr420' (full color) or 'gray' (P&B / luminance only)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Literal
import numpy as np
from PIL import Image

from .sources import SCENES

FitMode = Literal["crop", "letterbox", "stretch"]
ColorMode = Literal["ycbcr420", "gray"]

MAX_PROTOCOL_DIM = 240  # 15 tiles * 16 px (4-bit dim_byte limit)
MIN_PROTOCOL_DIM = 16


def snap_dim_16(value: int, minimum: int = MIN_PROTOCOL_DIM, maximum: int = MAX_PROTOCOL_DIM) -> int:
    """Snap any positive pixel dimension to the nearest multiple of 16 within protocol bounds."""
    clamped = max(minimum, min(maximum, int(value)))
    snapped = int(round(clamped / 16.0)) * 16
    return max(minimum, min(maximum, snapped))


def validate_codec_dims(width: int, height: int) -> tuple[int, int]:
    """Validate codec dimensions against 4-bit tile grid & 8-bit tile_id protocol limits."""
    if width <= 0 or height <= 0 or width % 16 != 0 or height % 16 != 0:
        raise ValueError("Width and height must be positive multiples of 16")
    tiles_x = width // 16
    tiles_y = height // 16
    if tiles_x > 15 or tiles_y > 15 or (tiles_x * tiles_y) > 255:
        raise ValueError(f"Resolution {width}x{height} exceeds protocol limits (max 15x15 tiles / 240x240)")
    return tiles_x, tiles_y


def normalize_input_frame(
    frame: np.ndarray,
    target_width: int,
    target_height: int,
    fit_mode: FitMode = "stretch",
    color_mode: ColorMode = "ycbcr420",
) -> np.ndarray:
    """Convert any input image/frame (any size, gray/RGB/RGBA) to (target_height, target_width, 3) uint8 RGB."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        pil = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    elif arr.ndim == 3 and arr.shape[2] == 1:
        pil = Image.fromarray(arr[:, :, 0].astype(np.uint8)).convert("RGB")
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        pil = Image.fromarray(arr[:, :, :3].astype(np.uint8))
    else:
        raise ValueError(f"Unsupported input frame shape: {arr.shape}")

    src_w, src_h = pil.size
    if src_w != target_width or src_h != target_height:
        if fit_mode == "crop":
            src_ar = src_w / max(1.0, float(src_h))
            dst_ar = target_width / max(1.0, float(target_height))
            if src_ar > dst_ar:
                new_w = max(1, int(round(src_h * dst_ar)))
                x0 = (src_w - new_w) // 2
                pil = pil.crop((x0, 0, x0 + new_w, src_h))
            else:
                new_h = max(1, int(round(src_w / dst_ar)))
                y0 = (src_h - new_h) // 2
                pil = pil.crop((0, y0, src_w, y0 + new_h))
            pil = pil.resize((target_width, target_height), Image.Resampling.BILINEAR)
        elif fit_mode == "letterbox":
            scale = min(target_width / max(1.0, float(src_w)), target_height / max(1.0, float(src_h)))
            new_w = max(1, int(round(src_w * scale)))
            new_h = max(1, int(round(src_h * scale)))
            resized = pil.resize((new_w, new_h), Image.Resampling.BILINEAR)
            canvas = Image.new("RGB", (target_width, target_height), (0, 0, 0))
            canvas.paste(resized, ((target_width - new_w) // 2, (target_height - new_h) // 2))
            pil = canvas
        else:  # stretch
            pil = pil.resize((target_width, target_height), Image.Resampling.BILINEAR)

    if color_mode == "gray":
        pil = pil.convert("L").convert("RGB")

    return np.asarray(pil, dtype=np.uint8)


def format_output_frame(
    rgb: np.ndarray,
    out_width: int | None = None,
    out_height: int | None = None,
    color_mode: Literal["auto", "ycbcr420", "gray"] = "auto",
) -> np.ndarray:
    """Apply optional output color mode (P&B) and output resolution scaling on RX."""
    pil = Image.fromarray(rgb)
    if color_mode == "gray":
        pil = pil.convert("L").convert("RGB")
    if out_width is not None and out_height is not None:
        if pil.size != (out_width, out_height):
            pil = pil.resize((out_width, out_height), Image.Resampling.NEAREST)
    return np.asarray(pil, dtype=np.uint8)


def open_frame_source(
    source: str,
    width: int,
    height: int,
    fps: float,
    max_frames: int,
    camera_index: int = 0,
    fit_mode: FitMode = "stretch",
    color_mode: ColorMode = "ycbcr420",
) -> Iterator[np.ndarray]:
    """Yield normalized RGB uint8 frames (height, width, 3) from webcam, synthetic scene, or media file."""
    if source in SCENES:
        cycle_len = max(36, min(max_frames if max_frames > 0 else 60, 120))
        cached = SCENES[source](num_frames=cycle_len, width=width, height=height, fps=fps)
        if color_mode == "gray":
            cached = [normalize_input_frame(f, width, height, fit_mode="stretch", color_mode="gray") for f in cached]
        emitted = 0
        while max_frames <= 0 or emitted < max_frames:
            yield cached[emitted % len(cached)]
            emitted += 1
        return

    if source == "webcam":
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Para usar --source webcam, instale opencv-python: pip install opencv-python"
            ) from exc
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Não foi possível abrir a webcam índice {camera_index}")
        try:
            emitted = 0
            while max_frames <= 0 or emitted < max_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                yield normalize_input_frame(rgb, width, height, fit_mode=fit_mode, color_mode=color_mode)
                emitted += 1
        finally:
            cap.release()
        return

    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(f"Fonte de vídeo não encontrada: {source}")

    # GIF, single image, or directory of images via Pillow (supports any input size!)
    if p.is_dir() or p.suffix.lower() in {".gif", ".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        frames: list[np.ndarray] = []
        limit = max(1, max_frames or 120)
        if p.is_dir():
            files = sorted(
                f for f in p.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
            )[:limit]
            for f in files:
                raw = np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8)
                frames.append(normalize_input_frame(raw, width, height, fit_mode=fit_mode, color_mode=color_mode))
        else:
            im = Image.open(p)
            n = getattr(im, "n_frames", 1)
            for idx in range(min(n, limit)):
                im.seek(idx)
                raw = np.asarray(im.convert("RGB"), dtype=np.uint8)
                frames.append(normalize_input_frame(raw, width, height, fit_mode=fit_mode, color_mode=color_mode))
        if not frames:
            raise RuntimeError(f"Nenhum frame encontrado em: {source}")
        emitted = 0
        while max_frames <= 0 or emitted < max_frames:
            yield frames[emitted % len(frames)]
            emitted += 1
        return

    # General video file (.mp4, .avi, .mkv) via OpenCV
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Para abrir arquivos .mp4/.avi, instale opencv-python (ou use um .gif / cena sintética)."
        ) from exc
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Falha ao abrir vídeo: {source}")
    try:
        emitted = 0
        while max_frames <= 0 or emitted < max_frames:
            ok, bgr = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, bgr = cap.read()
                if not ok:
                    break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            yield normalize_input_frame(rgb, width, height, fit_mode=fit_mode, color_mode=color_mode)
            emitted += 1
    finally:
        cap.release()


def discover_serial_ports() -> list[tuple[str, str, bool]]:
    """Return list of (device, label, is_esp32) tuples with ESP32-S3 ports sorted first."""
    try:
        from serial.tools import list_ports  # type: ignore
    except ImportError:
        return []
    result: list[tuple[str, str, bool]] = []
    for p in list_ports.comports():
        is_esp = (p.vid == 0x303A)
        desc = p.description or "Porta Serial"
        tag = " [Heltec/ESP32-S3]" if is_esp else ""
        label = f"{p.device} — {desc}{tag}"
        result.append((p.device, label, is_esp))
    result.sort(key=lambda item: (not item[2], item[0]))
    return result


def list_serial_ports() -> None:
    """Print available USB/serial ports to stdout."""
    try:
        from serial.tools import list_ports  # type: ignore
    except ImportError:
        print("Instale pyserial primeiro: pip install pyserial")
        return
    ports = list(list_ports.comports())
    if not ports:
        print("Nenhuma porta serial encontrada.")
        return
    print(f"{'Porta':<18} {'VID:PID':<12} {'Descrição'}")
    print("-" * 72)
    for p in ports:
        vid_pid = f"{p.vid:04X}:{p.pid:04X}" if (p.vid and p.pid) else "----:----"
        tag = " <-- ESP32-S3 USB!" if (p.vid == 0x303A) else ""
        print(f"{p.device:<18} {vid_pid:<12} {p.description}{tag}")
