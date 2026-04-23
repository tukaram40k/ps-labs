from pathlib import Path

import numpy as np

from task_common import (
    add_salt_and_pepper_noise,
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

    gray_path = out_dir / "task-4-2-gray-input.png"
    noisy_path = out_dir / "task-4-2-salt-pepper.png"
    spectrum_path = out_dir / "task-4-2-fourier-spectrum-noisy.png"

    save_array_as_image(gray, gray_path)
    save_array_as_image(noisy, noisy_path)
    save_array_as_image(fourier_spectrum_image(noisy_spectrum), spectrum_path)

    image_type = "color" if is_color(image) else "grayscale"
    print(f"Loaded {image_type} image: {image_path}")
    print(f"Saved: {gray_path}")
    print(f"Saved: {noisy_path}")
    print(f"Saved: {spectrum_path}")


if __name__ == "__main__":
    main()
