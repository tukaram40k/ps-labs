from pathlib import Path

import numpy as np

from task_common import (
    is_color,
    load_image_array,
    output_dir,
    resolve_input_path,
    save_array_as_image,
    to_grayscale,
)


def bayer_dither(gray: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    height, width = gray.shape
    m_height, m_width = matrix.shape

    # Convert Bayer ranks to thresholds in [0, 1], then tile to the full image size.
    threshold = (matrix.astype(np.float32) + 0.5) / float(m_height * m_width)
    tiled = np.tile(threshold, (height // m_height + 1, width // m_width + 1))[:height, :width]

    normalized = gray.astype(np.float32) / 255.0
    return np.where(normalized >= tiled, 255, 0).astype(np.uint8)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    image_path = resolve_input_path(script_dir)
    out_dir = output_dir(script_dir)

    image = load_image_array(image_path)
    gray = to_grayscale(image)

    bayer_2x2 = np.array(
        [
            [0, 2],
            [3, 1],
        ],
        dtype=np.uint8,
    )

    bayer_4x4 = np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.uint8,
    )

    dither_2x2 = bayer_dither(gray, bayer_2x2)
    dither_4x4 = bayer_dither(gray, bayer_4x4)

    gray_path = out_dir / "task-bayer-gray-input.png"
    dither_2x2_path = out_dir / "task-bayer-2x2.png"
    dither_4x4_path = out_dir / "task-bayer-4x4.png"

    save_array_as_image(gray, gray_path)
    save_array_as_image(dither_2x2, dither_2x2_path)
    save_array_as_image(dither_4x4, dither_4x4_path)

    image_type = "color" if is_color(image) else "grayscale"
    print(f"Loaded {image_type} image: {image_path}")
    print(f"Saved: {gray_path}")
    print(f"Saved: {dither_2x2_path}")
    print(f"Saved: {dither_4x4_path}")


if __name__ == "__main__":
    main()