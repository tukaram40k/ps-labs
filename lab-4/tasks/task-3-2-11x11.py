from pathlib import Path

from task_common import (
    average_kernel,
    clip_to_uint8,
    convolve2d_same,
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
    kernel = average_kernel(11, 11)
    filtered = convolve2d_same(gray.astype(float), kernel)

    save_array_as_image(gray, out_dir / "task-3-2-11x11-gray-input.png")
    save_array_as_image(clip_to_uint8(filtered), out_dir / "task-3-2-11x11-average.png")

    image_type = "color" if is_color(image) else "grayscale"
    print(f"Loaded {image_type} image: {image_path}")
    print(f"Saved: {out_dir / 'task-3-2-11x11-gray-input.png'}")
    print(f"Saved: {out_dir / 'task-3-2-11x11-average.png'}")


if __name__ == "__main__":
    main()
