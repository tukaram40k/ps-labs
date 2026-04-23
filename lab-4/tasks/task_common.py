from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image


def resolve_input_path(script_dir: Path) -> Path:
    project_root = script_dir.parent
    input_path = script_dir / "image.png"
    if input_path.exists():
        return input_path

    input_path = project_root / "image.png"
    if input_path.exists():
        return input_path

    raise FileNotFoundError(
        "No input image found. Expected tasks/image.png or project-root image.png."
    )


def output_dir(script_dir: Path) -> Path:
    out = script_dir / "img"
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_image_array(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as img:
        return np.array(img)


def save_array_as_image(array: np.ndarray, path: Path) -> None:
    Image.fromarray(array.astype(np.uint8)).save(path)


def is_color(image: np.ndarray) -> bool:
    return image.ndim == 3 and image.shape[2] >= 3


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.uint8)

    rgb = image[..., :3].astype(np.float32)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def clip_to_uint8(array: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def convolve2d_same(image: np.ndarray, kernel: np.ndarray, pad_mode: str = "edge") -> np.ndarray:
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode=pad_mode)
    windows = sliding_window_view(padded, (kh, kw))
    return (windows * kernel[None, None, :, :]).sum(axis=(-2, -1))


def average_kernel(height: int, width: int) -> np.ndarray:
    return np.ones((height, width), dtype=np.float32) / float(height * width)


def normalize_abs_to_uint8(array: np.ndarray) -> np.ndarray:
    abs_array = np.abs(array)
    max_value = float(abs_array.max())
    if max_value == 0.0:
        return np.zeros(abs_array.shape, dtype=np.uint8)
    return np.clip(np.rint((abs_array / max_value) * 255.0), 0, 255).astype(np.uint8)


def equalize_histogram_gray(image_gray: np.ndarray) -> np.ndarray:
    hist, _ = np.histogram(image_gray.flatten(), bins=256, range=(0, 256))
    cdf = hist.cumsum().astype(np.float64)

    non_zero = cdf[cdf > 0]
    if non_zero.size == 0:
        return image_gray.copy()

    cdf_min = non_zero[0]
    cdf_max = cdf[-1]
    lut = np.zeros(256, dtype=np.uint8)

    if cdf_max != cdf_min:
        lut = np.clip(np.rint((cdf - cdf_min) / (cdf_max - cdf_min) * 255.0), 0, 255).astype(
            np.uint8
        )

    return lut[image_gray]


def adjust_color_channels(image_rgb: np.ndarray) -> np.ndarray:
    # MATLAB equivalent: imadjust(cc, [.2 .3 0; .6 .7 1], [])
    in_low = np.array([0.2, 0.3, 0.0], dtype=np.float32)
    in_high = np.array([0.6, 0.7, 1.0], dtype=np.float32)

    data = image_rgb[..., :3].astype(np.float32) / 255.0
    adjusted = np.empty_like(data)

    for channel in range(3):
        adjusted[..., channel] = (data[..., channel] - in_low[channel]) / (
            in_high[channel] - in_low[channel]
        )

    adjusted = np.clip(adjusted, 0.0, 1.0)
    return np.clip(np.rint(adjusted * 255.0), 0, 255).astype(np.uint8)


def save_gray_histogram(image_gray: np.ndarray, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(image_gray.flatten(), bins=256, range=(0, 255), color="black")
    ax.set_title(title)
    ax.set_xlabel("Gray level")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_color_histogram(image_rgb: np.ndarray, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [("r", "Red"), ("g", "Green"), ("b", "Blue")]
    for channel, (color, label) in enumerate(colors):
        hist, _ = np.histogram(image_rgb[..., channel].flatten(), bins=256, range=(0, 256))
        ax.plot(hist, color=color, label=f"{label} channel")

    ax.set_title(title)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def create_square_mask(shape: tuple[int, int], square_size: int = 101) -> np.ndarray:
    rows, cols = shape
    mask = np.zeros((rows, cols), dtype=np.float32)

    half = square_size // 2
    center_row = rows // 2
    center_col = cols // 2

    row_start = max(center_row - half, 0)
    row_end = min(center_row + half + 1, rows)
    col_start = max(center_col - half, 0)
    col_end = min(center_col + half + 1, cols)

    mask[row_start:row_end, col_start:col_end] = 1.0
    return mask


def create_task_4_1_geometric_image() -> np.ndarray:
    image = np.zeros((256, 256), dtype=np.float32)
    image[78:179, 78:179] = 1.0
    return image


def fourier_spectrum_image(fourier_array: np.ndarray) -> np.ndarray:
    magnitude = np.log1p(np.abs(fourier_array))
    return normalize_abs_to_uint8(magnitude)


def add_salt_and_pepper_noise(
    image_gray: np.ndarray,
    amount: float = 0.05,
    salt_vs_pepper: float = 0.5,
    seed: int = 42,
) -> np.ndarray:
    noisy = image_gray.copy().astype(np.uint8)
    random_values = np.random.default_rng(seed).random(noisy.shape)

    pepper_threshold = amount * (1.0 - salt_vs_pepper)
    salt_threshold = amount

    noisy[random_values < pepper_threshold] = 0
    noisy[(random_values >= pepper_threshold) & (random_values < salt_threshold)] = 255
    return noisy
