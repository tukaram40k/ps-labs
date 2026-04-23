from pathlib import Path

from task_common import (
    adjust_color_channels,
    equalize_histogram_gray,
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
    save_array_as_image(image, out_dir / "task-2-2-input-image.png")

    if is_color(image):
        adjusted = adjust_color_channels(image)
        save_array_as_image(adjusted, out_dir / "task-2-2-adjusted-color-image.png")
        save_color_histogram(
            image[..., :3],
            out_dir / "task-2-2-color-histogram-before.png",
            "Task 2.2 Color Histogram Before",
        )
        save_color_histogram(
            adjusted[..., :3],
            out_dir / "task-2-2-color-histogram-after.png",
            "Task 2.2 Color Histogram After",
        )

        print(f"Loaded color image: {image_path}")
        print(f"Saved: {out_dir / 'task-2-2-input-image.png'}")
        print(f"Saved: {out_dir / 'task-2-2-adjusted-color-image.png'}")
        print(f"Saved: {out_dir / 'task-2-2-color-histogram-before.png'}")
        print(f"Saved: {out_dir / 'task-2-2-color-histogram-after.png'}")
    else:
        equalized = equalize_histogram_gray(image)
        save_array_as_image(equalized, out_dir / "task-2-2-equalized-gray-image.png")
        save_gray_histogram(
            image,
            out_dir / "task-2-2-gray-histogram-before.png",
            "Task 2.2 Grayscale Histogram Before",
        )
        save_gray_histogram(
            equalized,
            out_dir / "task-2-2-gray-histogram-after.png",
            "Task 2.2 Grayscale Histogram After",
        )

        print(f"Loaded grayscale image: {image_path}")
        print(f"Saved: {out_dir / 'task-2-2-input-image.png'}")
        print(f"Saved: {out_dir / 'task-2-2-equalized-gray-image.png'}")
        print(f"Saved: {out_dir / 'task-2-2-gray-histogram-before.png'}")
        print(f"Saved: {out_dir / 'task-2-2-gray-histogram-after.png'}")


if __name__ == "__main__":
    main()
