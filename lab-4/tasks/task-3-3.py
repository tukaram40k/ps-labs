from pathlib import Path

import numpy as np

from task_common import (
    convolve2d_same,
    is_color,
    load_image_array,
    normalize_abs_to_uint8,
    output_dir,
    resolve_input_path,
    save_array_as_image,
    to_grayscale,
)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    image_path = resolve_input_path(script_dir)
    out_dir = output_dir(script_dir)

    image = load_image_array(image_path)
    gray = to_grayscale(image)

    laplacian_kernel = np.array(
        [
            [0.1667, 0.6667, 0.1667],
            [0.6667, -3.3333, 0.6667],
            [0.1667, 0.6667, 0.1667],
        ],
        dtype=np.float32,
    )

    log_kernel = np.array(
        [
            [0.0448, 0.0468, 0.0564, 0.0468, 0.0448],
            [0.0468, 0.3167, 0.7146, 0.3167, 0.0468],
            [0.0564, 0.7146, -4.9048, 0.7146, 0.0564],
            [0.0468, 0.3167, 0.7146, 0.3167, 0.0468],
            [0.0448, 0.0468, 0.0564, 0.0468, 0.0448],
        ],
        dtype=np.float32,
    )

    laplacian_response = convolve2d_same(gray.astype(np.float32), laplacian_kernel)
    log_response = convolve2d_same(gray.astype(np.float32), log_kernel)

    save_array_as_image(gray, out_dir / "task-3-3-gray-input.png")
    save_array_as_image(
        normalize_abs_to_uint8(laplacian_response),
        out_dir / "task-3-3-laplacian.png",
    )
    save_array_as_image(
        normalize_abs_to_uint8(log_response),
        out_dir / "task-3-3-log.png",
    )

    image_type = "color" if is_color(image) else "grayscale"
    print(f"Loaded {image_type} image: {image_path}")
    print(f"Saved: {out_dir / 'task-3-3-gray-input.png'}")
    print(f"Saved: {out_dir / 'task-3-3-laplacian.png'}")
    print(f"Saved: {out_dir / 'task-3-3-log.png'}")


if __name__ == "__main__":
    main()
