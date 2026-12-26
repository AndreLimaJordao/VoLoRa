"""Synthetic test video generators & Pillow image/GIF loader for VoLoRa benchmarks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator
import numpy as np
from PIL import Image, ImageDraw


def generate_drone_scene(
    num_frames: int = 40,
    width: int = 160,
    height: int = 112,
    fps: float = 5.0,
) -> list[np.ndarray]:
    """Outdoor monitoring/drone scene: sky, mountains, road, moving car & walker + HUD."""
    frames: list[np.ndarray] = []
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    for i in range(num_frames):
        t = i / max(1.0, fps)
        # Subtle slow drone drift (tests integer motion estimation!)
        pan_x = 1.5 * math.sin(t * 0.45)

        img = np.zeros((height, width, 3), dtype=np.float32)

        # Sky gradient (top 52%)
        horizon = int(height * 0.52)
        sky_t = np.clip(yy / max(1, horizon), 0.0, 1.0)
        img[:, :, 0] = 45 + 115 * sky_t
        img[:, :, 1] = 105 + 95 * sky_t
        img[:, :, 2] = 195 + 45 * sky_t

        # Distant mountain ridge
        ridge = (
            horizon
            - 14 * np.sin((xx + pan_x * 2) * 0.045)
            - 7 * np.cos((xx + pan_x * 2) * 0.11 + 1.0)
            - 6
        )
        mtn_mask = (yy >= ridge) & (yy < horizon)
        img[mtn_mask] = np.array([58, 78, 86], dtype=np.float32)

        # Ground (greenish field)
        gnd_mask = yy >= horizon
        gnd_t = np.clip((yy - horizon) / max(1, height - horizon), 0.0, 1.0)
        img[:, :, 0] = np.where(gnd_mask, 52 + 28 * gnd_t, img[:, :, 0])
        img[:, :, 1] = np.where(gnd_mask, 118 - 18 * gnd_t, img[:, :, 1])
        img[:, :, 2] = np.where(gnd_mask, 48 + 12 * gnd_t, img[:, :, 2])

        # Road strip
        road_y0 = int(height * 0.67)
        road_y1 = int(height * 0.85)
        road_mask = (yy >= road_y0) & (yy <= road_y1)
        img[road_mask] = np.array([68, 70, 76], dtype=np.float32)

        # Dashed center line
        dash_y = (road_y0 + road_y1) // 2
        dash_mask = (np.abs(yy - dash_y) <= 1.0) & (((xx + pan_x * 3) % 18) < 9)
        img[dash_mask] = np.array([235, 210, 75], dtype=np.float32)

        # Convert to PIL for crisp moving objects + HUD text
        pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(pil)

        # Moving red/orange vehicle along road
        car_x = int((i * 4.2 + 10) % (width + 36)) - 28
        car_y = road_y0 + 3
        draw.rectangle([car_x, car_y, car_x + 26, car_y + 11], fill=(220, 52, 38), outline=(40, 15, 15))
        draw.rectangle([car_x + 5, car_y - 5, car_x + 20, car_y + 1], fill=(235, 75, 55))
        draw.rectangle([car_x + 7, car_y - 4, car_x + 18, car_y], fill=(175, 225, 245))
        draw.ellipse([car_x + 3, car_y + 8, car_x + 9, car_y + 14], fill=(25, 25, 28))
        draw.ellipse([car_x + 17, car_y + 8, car_x + 23, car_y + 14], fill=(25, 25, 28))

        # Moving white/blue patrol drone or bird in sky
        bx = int(width - ((i * 3.1 + 20) % (width + 20)))
        by = int(20 + 7 * math.sin(i * 0.35))
        draw.ellipse([bx - 5, by - 3, bx + 5, by + 3], fill=(245, 248, 255), outline=(40, 60, 90))
        draw.line([bx - 9, by - 1, bx + 9, by - 1], fill=(30, 30, 35), width=1)

        # Crisp top-left telemetry HUD
        draw.rectangle([2, 2, 76, 14], fill=(15, 20, 28))
        draw.text((5, 3), f"F{i:02d} T{t:04.1f}s", fill=(110, 255, 140))

        frames.append(np.asarray(pil, dtype=np.uint8))
    return frames


def generate_talking_head_scene(
    num_frames: int = 40,
    width: int = 160,
    height: int = 112,
    fps: float = 5.0,
) -> list[np.ndarray]:
    """Simulated P2P video-call scene: person speaking, nodding, blinking, waving."""
    frames: list[np.ndarray] = []
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # Static warm office backdrop with window + bookshelf
    bg = np.zeros((height, width, 3), dtype=np.float32)
    bg[:, :, 0] = 48 + 20 * (xx / width)
    bg[:, :, 1] = 52 + 16 * (yy / height)
    bg[:, :, 2] = 66 + 18 * (1.0 - yy / height)
    bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)

    for i in range(num_frames):
        pil = Image.fromarray(bg_u8.copy())
        draw = ImageDraw.Draw(pil)

        # Background window & shelf
        draw.rectangle([10, 12, 46, 56], fill=(140, 185, 225), outline=(95, 85, 78), width=2)
        draw.line([28, 12, 28, 56], fill=(95, 85, 78), width=2)
        draw.line([10, 34, 46, 34], fill=(95, 85, 78), width=2)
        draw.rectangle([118, 22, 152, 82], fill=(74, 58, 48), outline=(50, 38, 30))
        draw.rectangle([122, 28, 130, 44], fill=(185, 65, 55))
        draw.rectangle([132, 30, 140, 44], fill=(65, 140, 185))
        draw.rectangle([142, 26, 149, 44], fill=(210, 175, 65))

        # Head sway & nod
        cx = width // 2 + int(round(5.0 * math.sin(i * 0.22)))
        cy = int(height * 0.44 + round(2.5 * math.cos(i * 0.31)))

        # Shoulders / shirt
        draw.ellipse([cx - 38, cy + 24, cx + 38, height + 26], fill=(42, 92, 158), outline=(28, 60, 108))
        # Neck
        draw.rectangle([cx - 8, cy + 16, cx + 8, cy + 32], fill=(214, 166, 132))
        # Head
        draw.ellipse([cx - 21, cy - 25, cx + 21, cy + 23], fill=(228, 180, 144), outline=(170, 124, 96))
        # Hair
        draw.pieslice([cx - 22, cy - 28, cx + 22, cy + 4], 185, 355, fill=(45, 34, 28))

        # Eyes (blink every 14 frames)
        blink = (i % 14) == 7
        if blink:
            draw.line([cx - 12, cy - 4, cx - 5, cy - 4], fill=(35, 28, 24), width=2)
            draw.line([cx + 5, cy - 4, cx + 12, cy - 4], fill=(35, 28, 24), width=2)
        else:
            draw.ellipse([cx - 12, cy - 7, cx - 5, cy - 1], fill=(248, 248, 248))
            draw.ellipse([cx + 5, cy - 7, cx + 12, cy - 1], fill=(248, 248, 248))
            draw.ellipse([cx - 10, cy - 6, cx - 7, cy - 2], fill=(32, 26, 24))
            draw.ellipse([cx + 7, cy - 6, cx + 10, cy - 2], fill=(32, 26, 24))

        # Animated speaking mouth
        mouth_open = int(2 + 4 * abs(math.sin(i * 0.65)))
        draw.ellipse(
            [cx - 7, cy + 8 - mouth_open // 2, cx + 7, cy + 8 + mouth_open],
            fill=(155, 58, 62),
            outline=(115, 42, 46),
        )

        # Waving hand on right side
        hx = cx + 34 + int(8 * math.sin(i * 0.55))
        hy = cy + 14 + int(10 * math.cos(i * 0.55))
        draw.ellipse([hx - 7, hy - 9, hx + 7, hy + 9], fill=(228, 180, 144), outline=(165, 118, 88))

        frames.append(np.asarray(pil, dtype=np.uint8))
    return frames


def generate_fast_motion_scene(
    num_frames: int = 40,
    width: int = 160,
    height: int = 112,
    fps: float = 5.0,
) -> list[np.ndarray]:
    """High-motion stress test: panning textured grid + bouncing colored spheres."""
    frames: list[np.ndarray] = []
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    for i in range(num_frames):
        # 2 px/frame horizontal pan -> tests motion vectors & MV_COPY
        sx = (xx + i * 2.0) % 32
        sy = (yy + i * 1.0) % 32
        checker = ((sx < 16) ^ (sy < 16)).astype(np.float32)
        bg = np.zeros((height, width, 3), dtype=np.float32)
        bg[:, :, 0] = 35 + 45 * checker
        bg[:, :, 1] = 45 + 55 * checker
        bg[:, :, 2] = 60 + 50 * checker

        pil = Image.fromarray(bg.astype(np.uint8))
        draw = ImageDraw.Draw(pil)

        # Two bright moving spheres
        x1 = int(width * 0.5 + (width * 0.34) * math.cos(i * 0.25))
        y1 = int(height * 0.5 + (height * 0.30) * math.sin(i * 0.33))
        draw.ellipse([x1 - 14, y1 - 14, x1 + 14, y1 + 14], fill=(245, 190, 45), outline=(255, 240, 180), width=2)

        x2 = int(width * 0.5 - (width * 0.32) * math.sin(i * 0.29))
        y2 = int(height * 0.5 + (height * 0.28) * math.cos(i * 0.21))
        draw.ellipse([x2 - 11, y2 - 11, x2 + 11, y2 + 11], fill=(55, 215, 235), outline=(210, 250, 255), width=2)

        frames.append(np.asarray(pil, dtype=np.uint8))
    return frames


def load_video_from_gif_or_dir(
    path: str | Path,
    width: int = 160,
    height: int = 112,
    max_frames: int = 60,
) -> list[np.ndarray]:
    """Load real frames from a GIF file or a directory of PNG/JPG images."""
    p = Path(path)
    frames: list[np.ndarray] = []
    if p.is_dir():
        files = sorted(
            f for f in p.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        )[:max_frames]
        for f in files:
            im = Image.open(f).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
            frames.append(np.asarray(im, dtype=np.uint8))
    else:
        im = Image.open(p)
        n = getattr(im, "n_frames", 1)
        for idx in range(min(n, max_frames)):
            im.seek(idx)
            rgb = im.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
            frames.append(np.asarray(rgb, dtype=np.uint8))
    return frames


SCENES = {
    "drone": generate_drone_scene,
    "talking": generate_talking_head_scene,
    "fast": generate_fast_motion_scene,
}
