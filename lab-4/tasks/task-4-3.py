from pathlib import Path

import numpy as np

from task_common import (
    add_salt_and_pepper_noise,
    create_square_mask,
    fourier_spectrum_image,
    is_color,
    load_image_array,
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
    noisy = add_salt_and_pepper_noise(gray, amount=0.05, salt_vs_pepper=0.5, seed=42)

    noisy_spectrum = np.fft.fftshift(np.fft.fft2(noisy.astype(np.float32)))
    low_pass_mask = create_square_mask(gray.shape, square_size=101)
    filtered_spectrum = noisy_spectrum * low_pass_mask

    mask_path = out_dir / "task-4-3-frequency-mask.png"
    filtered_spectrum_path = out_dir / "task-4-3-filtered-spectrum.png"

    save_array_as_image((low_pass_mask * 255).astype(np.uint8), mask_path)
    save_array_as_image(fourier_spectrum_image(filtered_spectrum), filtered_spectrum_path)

    image_type = "color" if is_color(image) else "grayscale"
    print(f"Loaded {image_type} image: {image_path}")
    print(f"Saved: {mask_path}")
    print(f"Saved: {filtered_spectrum_path}")


if __name__ == "__main__":
    main()
