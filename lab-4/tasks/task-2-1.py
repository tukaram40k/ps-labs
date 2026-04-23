from pathlib import Path

from task_common import (
    is_color,
    load_image_array,
    output_dir,
    resolve_input_path,
    save_array_as_image,
    save_color_histogram,
    save_gray_histogram,
)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    image_path = resolve_input_path(script_dir)
    out_dir = output_dir(script_dir)

    image = load_image_array(image_path)
    save_array_as_image(image, out_dir / "task-2-1-input-image.png")

    if is_color(image):
        save_color_histogram(
            image[..., :3],
            out_dir / "task-2-1-color-histogram.png",
            "Task 2.1 Color Histogram",
        )
        print(f"Loaded color image: {image_path}")
        print(f"Saved: {out_dir / 'task-2-1-input-image.png'}")
        print(f"Saved: {out_dir / 'task-2-1-color-histogram.png'}")
    else:
        save_gray_histogram(
            image,
            out_dir / "task-2-1-gray-histogram.png",
            "Task 2.1 Grayscale Histogram",
        )
        print(f"Loaded grayscale image: {image_path}")
        print(f"Saved: {out_dir / 'task-2-1-input-image.png'}")
        print(f"Saved: {out_dir / 'task-2-1-gray-histogram.png'}")


if __name__ == "__main__":
    main()
