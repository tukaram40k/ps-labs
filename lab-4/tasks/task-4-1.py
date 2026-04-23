from pathlib import Path

import numpy as np

from task_common import (
    create_task_4_1_geometric_image,
    fourier_spectrum_image,
    output_dir,
    save_array_as_image,
)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    out_dir = output_dir(script_dir)

    geometric_image = create_task_4_1_geometric_image()
    fourier_shifted = np.fft.fftshift(np.fft.fft2(geometric_image))

    geometric_image_path = out_dir / "task-4-1-geometric-image.png"
    spectrum_path = out_dir / "task-4-1-fourier-spectrum.png"

    save_array_as_image((geometric_image * 255).astype(np.uint8), geometric_image_path)
    save_array_as_image(fourier_spectrum_image(fourier_shifted), spectrum_path)

    print("Generated geometric image (256x256) with centered square.")
    print(f"Saved: {geometric_image_path}")
    print(f"Saved: {spectrum_path}")


if __name__ == "__main__":
    main()
