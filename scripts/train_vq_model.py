#!/usr/bin/env python3
"""Offline 2-Stage Residual VQ (RVQ) Codebook Trainer for VoLoRa-Neural-VQ.

Downloads real natural photographs from the classic public-domain Kodak Lossless True Color
Image Suite (`kodim01.png`..`kodim24.png` — standard IEEE image compression benchmark) and
trains a genuine 2-stage 8x8 Residual VQ codebook (`base`: 256x64, `enh`: 256x64).

Output: `volora/models/volora_vq_pretrained.npz` (~100 KB, pure NumPy, zero PyTorch needed).

Uso:
  python scripts/train_vq_model.py --download-kodak
  python scripts/train_vq_model.py --dataset-dir caminho/para/suas/fotos
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from volora.codec_neural_vq import _build_structured_codebook
from volora.sources import SCENES, load_video_from_gif_or_dir


KODAK_MIRRORS = (
    "https://raw.githubusercontent.com/lemire/kodakimagecollection/master/kodim{idx:02d}.png",
    "http://r0k.us/graphics/kodak/kodak/kodim{idx:02d}.png",
)


def download_kodak_suite(out_dir: Path, count: int = 24) -> list[Path]:
    """Download public-domain Kodak Lossless True Color images (standard compression benchmark)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for i in range(1, count + 1):
        dst = out_dir / f"kodim{i:02d}.png"
        if dst.exists() and dst.stat().st_size > 10_000:
            saved.append(dst)
            continue
        ok = False
        for tmpl in KODAK_MIRRORS:
            url = tmpl.format(idx=i)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "VoLoRa-Trainer/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = resp.read()
                if len(data) > 10_000:
                    dst.write_bytes(data)
                    saved.append(dst)
                    ok = True
                    print(f"  [DL] kodim{i:02d}.png ({len(data)/1024:.0f} KB)")
                    break
            except Exception:
                continue
        if not ok:
            print(f"  [WARN] Não foi possível baixar kodim{i:02d}.png")
    return saved


def _extract_luma_patches(frames: list[np.ndarray], stride: int = 6, max_patches: int = 80_000) -> np.ndarray:
    patches: list[np.ndarray] = []
    for f in frames:
        y = (0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]).astype(np.float32)
        h, w = y.shape
        for y0 in range(0, h - 7, stride):
            for x0 in range(0, w - 7, stride):
                p = y[y0 : y0 + 8, x0 : x0 + 8].ravel()
                p = p - float(p.mean())
                n = float(np.linalg.norm(p))
                if n > 6.0:
                    patches.append(p)
    arr = np.asarray(patches, dtype=np.float32)
    if len(arr) > max_patches:
        rng = np.random.default_rng(2026)
        idx = rng.choice(len(arr), size=max_patches, replace=False)
        arr = arr[idx]
    return arr


def _spherical_kmeans(raw_patches: np.ndarray, init_cb: np.ndarray, iters: int = 20) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(raw_patches, axis=1, keepdims=True), 1e-5)
    unit = raw_patches / norms
    weights = norms[:, 0]
    cb = init_cb.astype(np.float32, copy=True)
    k_size = cb.shape[0]

    for _ in range(iters):
        sims = unit @ cb.T
        assign = np.argmax(sims, axis=1)
        for k in range(k_size):
            mask = assign == k
            if np.any(mask):
                c = (raw_patches[mask] * weights[mask, None]).sum(axis=0)
                c -= float(c.mean())
                n = float(np.linalg.norm(c))
                if n > 1e-5:
                    cb[k] = c / n
    return cb


def main() -> None:
    p = argparse.ArgumentParser(description="VoLoRa-Neural-VQ 2-Stage RVQ Codebook Trainer")
    p.add_argument("--download-kodak", action="store_true", help="Baixa o dataset público Kodak (24 fotos reais)")
    p.add_argument("--dataset-dir", type=str, default=None, help="Diretório adicional com fotos PNG/JPG para treino")
    p.add_argument("--out", type=str, default=str(REPO_ROOT / "volora" / "models" / "volora_vq_pretrained.npz"))
    args = p.parse_args()

    frames: list[np.ndarray] = []
    kodak_dir = REPO_ROOT / "data" / "kodak"

    if args.download_kodak:
        print(f"[TRAIN] Baixando Kodak Lossless True Color Suite em {kodak_dir}...")
        files = download_kodak_suite(kodak_dir)
        print(f"[TRAIN] {len(files)} fotos Kodak prontas.")

    # Load real Kodak photographs at multiple LoRa-relevant scales (240x160 & 160x112)
    if kodak_dir.exists():
        kodak_files = sorted(kodak_dir.glob("*.png"))
        for f in kodak_files:
            try:
                im = Image.open(f).convert("RGB")
                for sz in ((240, 160), (160, 112)):
                    arr = np.asarray(im.resize(sz, Image.Resampling.BILINEAR), dtype=np.uint8)
                    frames.append(arr)
                    frames.append(arr[:, ::-1, :].copy())  # horizontal flip augmentation
            except Exception:
                continue
        if kodak_files:
            print(f"[TRAIN] Carregadas {len(kodak_files)} fotos reais Kodak em múltiplas escalas ({len(frames)} imagens)")

    if args.dataset_dir:
        extra = load_video_from_gif_or_dir(args.dataset_dir, width=160, height=112, max_frames=200)
        frames.extend(extra)
        print(f"[TRAIN] Adicionadas {len(extra)} imagens de {args.dataset_dir}")

    # Blend with VoLoRa synthetic video scenes (HUD text, cars, talking head, edges)
    for _, gen in SCENES.items():
        frames.extend(gen(num_frames=16, width=160, height=112, fps=5.0))

    print(f"[TRAIN] Extraindo patches 8x8 de {len(frames)} imagens...")
    raw_patches = _extract_luma_patches(frames, stride=6, max_patches=75_000)
    print(f"[TRAIN] Total de patches selecionados: {len(raw_patches)}")

    init_base = _build_structured_codebook(seed=2026, fine=False)
    base_cb = _spherical_kmeans(raw_patches, init_base, iters=20)

    dots = raw_patches @ base_cb.T
    best_idx = np.argmax(dots, axis=1)
    best_gain = np.maximum(0.0, dots[np.arange(len(raw_patches)), best_idx])
    residuals = raw_patches - (base_cb[best_idx] * best_gain[:, None])
    residuals = residuals[np.linalg.norm(residuals, axis=1) > 5.0]
    print(f"[TRAIN] Patches residuais para Estágio 2 (RVQ Enh): {len(residuals)}")

    init_enh = _build_structured_codebook(seed=4096, fine=True)
    enh_cb = _spherical_kmeans(residuals, init_enh, iters=20)

    # Stage 3 RVQ: train fine residual codebook AFTER Stage-1 + Stage-2!
    dots2 = residuals @ enh_cb.T
    best_idx2 = np.argmax(dots2, axis=1)
    best_gain2 = np.maximum(0.0, dots2[np.arange(len(residuals)), best_idx2])
    residuals2 = residuals - (enh_cb[best_idx2] * best_gain2[:, None])
    residuals2 = residuals2[np.linalg.norm(residuals2, axis=1) > 4.0]
    print(f"[TRAIN] Patches residuais para Estágio 3 (RVQ Fine): {len(residuals2)}")

    init_enh2 = _build_structured_codebook(seed=8192, fine=True)
    enh2_cb = _spherical_kmeans(residuals2, init_enh2, iters=20)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        base=base_cb.astype(np.float32),
        enh=enh_cb.astype(np.float32),
        enh2=enh2_cb.astype(np.float32),
    )
    print(f"[OK] Modelo RVQ 3-estágios salvo em: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
