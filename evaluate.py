from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from compressor import compress_image, load_image


def create_sample_images(out_dir: Path) -> list[Path]:
    """Generate three distinct test images for evaluation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    # 1. Smooth gradient + geometric shapes
    p1 = out_dir / "test_geometric.png"
    x = np.linspace(0, 255, 256)
    y = np.linspace(0, 255, 256)
    xx, yy = np.meshgrid(x, y)
    img1 = np.stack(
        [
            np.clip(0.6 * xx + 0.4 * yy, 0, 255),
            np.clip(255 - 0.5 * yy, 0, 255),
            np.clip(128 + 100 * np.sin(xx / 20.0) * np.cos(yy / 20.0), 0, 255),
        ],
        axis=2,
    ).astype(np.uint8)
    pil1 = Image.fromarray(img1)
    draw = ImageDraw.Draw(pil1)
    draw.rectangle([40, 40, 120, 120], fill=(240, 60, 60), outline=(255, 255, 255))
    draw.ellipse([130, 110, 220, 200], fill=(50, 200, 120), outline=(20, 20, 20))
    pil1.save(p1)
    paths.append(p1)

    # 2. High-frequency checkerboard & chirp texture
    p2 = out_dir / "test_texture.png"
    checker = ((np.arange(256)[:, None] // 8 + np.arange(256)[None, :] // 8) % 2) * 210 + 25
    chirp = 127.5 + 127.5 * np.sin((xx ** 2 + yy ** 2) * 0.0025)
    img2 = np.stack([checker, chirp, np.clip(0.5 * checker + 0.5 * chirp, 0, 255)], axis=2).astype(np.uint8)
    Image.fromarray(img2).save(p2)
    paths.append(p2)

    # 3. Natural-like smoothed noise field
    p3 = out_dir / "test_natural_sim.png"
    rng = np.random.default_rng(42)
    noise = rng.normal(128, 45, size=(256, 256, 3))
    smooth = (
        noise
        + np.roll(noise, 1, axis=0)
        + np.roll(noise, -1, axis=0)
        + np.roll(noise, 1, axis=1)
        + np.roll(noise, -1, axis=1)
    ) / 5.0
    img3 = np.clip(smooth, 0, 255).astype(np.uint8)
    Image.fromarray(img3).save(p3)
    paths.append(p3)

    return paths


def run_evaluation(
    image_paths: list[Path],
    wavelet: str = "bior4.4",
    level: int = 3,
    ratios: list[float] | None = None,
) -> None:
    if ratios is None:
        ratios = [5.0, 10.0, 20.0]

    print(f"Wavelet: {wavelet} | Levels: {level}\n")
    header = (
        f"{'Image':<22} {'Target':>7} {'Actual':>8} {'NonZero%':>9} "
        f"{'PSNR (dB)':>10} {'MSE':>9} {'Bytes':>14}"
    )
    print(header)
    print("-" * len(header))

    for path in image_paths:
        img = load_image(path, grayscale=False)
        for target in ratios:
            _, stats = compress_image(img, wavelet=wavelet, level=level, target_ratio=target)
            size_str = f"{stats['compressed_bytes']}/{stats['raw_bytes']}"
            print(
                f"{path.name:<22} {target:>6.1f}x {stats['compression_ratio']:>7.2f}x "
                f"{stats['nonzero_coeff_pct']:>8.2f}% {stats['psnr_db']:>10.2f} "
                f"{stats['mse']:>9.2f} {size_str:>14}"
            )
        print()


if __name__ == "__main__":
    sample_paths = create_sample_images(Path("sample_images"))
    run_evaluation(sample_paths, wavelet="bior4.4", level=3, ratios=[5.0, 10.0, 20.0])