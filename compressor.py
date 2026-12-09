from __future__ import annotations

import argparse
import io
import math
from pathlib import Path
import numpy as np
from PIL import Image
import pywt


def load_image(image_path: str | Path, grayscale: bool = False) -> np.ndarray:
    """Load an image as a float64 array in [0, 255]. Shape is (H, W) or (H, W, C)."""
    with Image.open(image_path) as img:
        if grayscale:
            img = img.convert("L")
        else:
            img = img.convert("RGB")
        return np.asarray(img, dtype=np.float64)


def compute_mse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute Mean Squared Error between original and reconstructed images."""
    diff = original.astype(np.float64) - reconstructed.astype(np.float64)
    return float(np.mean(diff ** 2))


def compute_psnr(original: np.ndarray, reconstructed: np.ndarray, max_val: float = 255.0) -> float:
    """Compute Peak Signal-to-Noise Ratio (PSNR) in decibels (dB)."""
    mse = compute_mse(original, reconstructed)
    if mse == 0.0:
        return float("inf")
    return 20.0 * math.log10(max_val / math.sqrt(mse))


def _flatten_coeffs(coeffs: list) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Flatten multilevel 2D DWT coefficients into a 1D array and record detail shapes."""
    flat_parts: list[np.ndarray] = []
    shapes: list[tuple[int, int]] = []

    approx = coeffs[0]
    shapes.append(approx.shape)
    flat_parts.append(approx.ravel())

    for detail_tuple in coeffs[1:]:
        for band in detail_tuple:
            shapes.append(band.shape)
            flat_parts.append(band.ravel())

    return np.concatenate(flat_parts), shapes


def _unflatten_coeffs(flat: np.ndarray, shapes: list[tuple[int, int]], levels: int) -> list:
    """Restore multilevel 2D DWT coefficient structure from a 1D array."""
    coeffs: list = []
    idx = 0

    approx_h, approx_w = shapes[0]
    approx_size = approx_h * approx_w
    coeffs.append(flat[idx : idx + approx_size].reshape((approx_h, approx_w)))
    idx += approx_size

    shape_pos = 1
    for _ in range(levels):
        detail_bands = []
        for _ in range(3):  # cH, cV, cD
            h, w = shapes[shape_pos]
            size = h * w
            detail_bands.append(flat[idx : idx + size].reshape((h, w)))
            idx += size
            shape_pos += 1
        coeffs.append(tuple(detail_bands))

    return coeffs


def threshold_and_quantize_1d(
    flat_coeffs: np.ndarray,
    threshold: float,
    quant_step: float = 0.0,
    keep_approx: bool = True,
    approx_len: int = 0,
) -> np.ndarray:
    """
    Apply hard thresholding (zeroing magnitudes below `threshold`) and optional
    uniform mid-tread scalar quantization to non-zero detail coefficients.
    """
    out = flat_coeffs.copy()
    mask = np.abs(out) < threshold
    if keep_approx and approx_len > 0:
        mask[:approx_len] = False

    out[mask] = 0.0

    if quant_step > 0.0:
        active = ~mask
        out[active] = np.round(out[active] / quant_step) * quant_step

    return out


def _serialize_sparse_coeffs(flat_coeffs: np.ndarray, shapes: list[tuple[int, int]], levels: int) -> bytes:
    """Serialize non-zero coefficients into a compact binary buffer for size estimation."""
    buf = io.BytesIO()
    buf.write(np.array([levels, len(shapes)], dtype=np.int32).tobytes())
    for h, w in shapes:
        buf.write(np.array([h, w], dtype=np.int32).tobytes())

    nz_indices = np.flatnonzero(flat_coeffs).astype(np.int32)
    nz_values = flat_coeffs[nz_indices].astype(np.float32)

    buf.write(np.array([len(nz_indices)], dtype=np.int32).tobytes())
    buf.write(nz_indices.tobytes())
    buf.write(nz_values.tobytes())
    return buf.getvalue()


def compress_channel(
    channel: np.ndarray,
    wavelet: str = "bior4.4",
    level: int = 3,
    target_ratio: float = 10.0,
    quant_step: float = 0.0,
    keep_approx: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Compress and reconstruct a single 2D image channel toward `target_ratio`.
    Returns (reconstructed_channel, stats_dict).
    """
    max_level = pywt.dwt_max_level(min(channel.shape), pywt.Wavelet(wavelet).dec_len)
    effective_level = max(1, min(level, max_level))

    coeffs = pywt.wavedec2(channel, wavelet=wavelet, level=effective_level)
    flat_orig, shapes = _flatten_coeffs(coeffs)
    approx_len = int(np.prod(shapes[0]))

    raw_bytes = channel.size * 1  # 8-bit grayscale reference byte size
    detail_abs = np.abs(flat_orig[approx_len:] if keep_approx else flat_orig)
    max_mag = float(np.max(detail_abs)) if detail_abs.size > 0 else 0.0

    # Binary search threshold to reach target_ratio based on serialized byte size
    low, high = 0.0, max_mag
    best_flat = flat_orig.copy()
    best_threshold = 0.0

    if target_ratio > 1.0 and max_mag > 0.0:
        for _ in range(30):
            mid = 0.5 * (low + high)
            candidate = threshold_and_quantize_1d(
                flat_orig,
                threshold=mid,
                quant_step=quant_step,
                keep_approx=keep_approx,
                approx_len=approx_len,
            )
            comp_bytes = len(_serialize_sparse_coeffs(candidate, shapes, effective_level))
            ratio = raw_bytes / max(1, comp_bytes)

            best_flat = candidate
            best_threshold = mid

            if ratio < target_ratio:
                low = mid
            else:
                high = mid

    restored_coeffs = _unflatten_coeffs(best_flat, shapes, effective_level)
    reconstructed = pywt.waverec2(restored_coeffs, wavelet=wavelet)
    reconstructed = reconstructed[: channel.shape[0], : channel.shape[1]]
    reconstructed = np.clip(reconstructed, 0.0, 255.0)

    comp_bytes = len(_serialize_sparse_coeffs(best_flat, shapes, effective_level))
    achieved_ratio = raw_bytes / max(1, comp_bytes)
    nonzero_fraction = float(np.count_nonzero(best_flat)) / float(best_flat.size)

    stats = {
        "effective_level": effective_level,
        "threshold": best_threshold,
        "raw_bytes": raw_bytes,
        "compressed_bytes": comp_bytes,
        "compression_ratio": achieved_ratio,
        "nonzero_coeff_pct": nonzero_fraction * 100.0,
        "psnr_db": compute_psnr(channel, reconstructed),
        "mse": compute_mse(channel, reconstructed),
    }
    return reconstructed, stats


def compress_image(
    image: np.ndarray,
    wavelet: str = "bior4.4",
    level: int = 3,
    target_ratio: float = 10.0,
    quant_step: float = 0.0,
    keep_approx: bool = True,
) -> tuple[np.ndarray, dict]:
    """Compress and reconstruct a 2D grayscale or 3D RGB image array."""
    if image.ndim == 2:
        recon, ch_stats = compress_channel(
            image,
            wavelet=wavelet,
            level=level,
            target_ratio=target_ratio,
            quant_step=quant_step,
            keep_approx=keep_approx,
        )
        return recon, ch_stats

    if image.ndim == 3:
        channels = []
        channel_stats = []
        for c in range(image.shape[2]):
            recon_c, stats_c = compress_channel(
                image[:, :, c],
                wavelet=wavelet,
                level=level,
                target_ratio=target_ratio,
                quant_step=quant_step,
                keep_approx=keep_approx,
            )
            channels.append(recon_c)
            channel_stats.append(stats_c)

        reconstructed = np.stack(channels, axis=2)
        total_raw = sum(s["raw_bytes"] for s in channel_stats)
        total_comp = sum(s["compressed_bytes"] for s in channel_stats)

        summary = {
            "effective_level": channel_stats[0]["effective_level"],
            "threshold": float(np.mean([s["threshold"] for s in channel_stats])),
            "raw_bytes": total_raw,
            "compressed_bytes": total_comp,
            "compression_ratio": total_raw / max(1, total_comp),
            "nonzero_coeff_pct": float(np.mean([s["nonzero_coeff_pct"] for s in channel_stats])),
            "psnr_db": compute_psnr(image, reconstructed),
            "mse": compute_mse(image, reconstructed),
        }
        return reconstructed, summary

    raise ValueError(f"Unsupported image shape: {image.shape}")


def save_image(array: np.ndarray, output_path: str | Path) -> None:
    """Save a float/uint8 image array to disk."""
    uint8_img = np.clip(np.rint(array), 0, 255).astype(np.uint8)
    Image.fromarray(uint8_img).save(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wavelet-Based Image Compression Engine")
    parser.add_argument("input_image", help="Path to input image")
    parser.add_argument("-o", "--output", default="reconstructed.png", help="Output image path")
    parser.add_argument("-w", "--wavelet", default="bior4.4", help="Wavelet name (e.g., haar, db2, db4, bior4.4)")
    parser.add_argument("-l", "--level", type=int, default=3, help="Decomposition levels")
    parser.add_argument("-r", "--ratio", type=float, default=10.0, help="Target compression ratio (e.g., 5, 10, 20)")
    parser.add_argument("-q", "--quant-step", type=float, default=0.0, help="Optional scalar quantization step")
    parser.add_argument("--grayscale", action="store_true", help="Process image in grayscale")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    original = load_image(args.input_image, grayscale=args.grayscale)
    reconstructed, stats = compress_image(
        original,
        wavelet=args.wavelet,
        level=args.level,
        target_ratio=args.ratio,
        quant_step=args.quant_step,
    )
    save_image(reconstructed, args.output)

    print(f"Input:              {args.input_image}")
    print(f"Output:             {args.output}")
    print(f"Wavelet / Levels:   {args.wavelet} / {stats['effective_level']}")
    print(f"Target Ratio:       {args.ratio:.2f}x")
    print(f"Achieved Ratio:     {stats['compression_ratio']:.2f}x ({stats['compressed_bytes']} / {stats['raw_bytes']} bytes)")
    print(f"Non-zero Coeffs:    {stats['nonzero_coeff_pct']:.2f}%")
    print(f"PSNR:               {stats['psnr_db']:.2f} dB")
    print(f"MSE:                {stats['mse']:.2f}")


if __name__ == "__main__":
    main()