from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    input_path = script_dir / "image.png"
    if not input_path.exists():
        input_path = project_root / "image.png"

    if not input_path.exists():
        raise FileNotFoundError(
            "No input image found. Expected tasks/image.png or project-root image.png."
        )

    with Image.open(input_path) as img:
        pixels = np.array(img)

    # MATLAB equivalent: c5 = imadd(immultiply(cc, 0.5), 128)
    result = np.clip(np.rint(pixels.astype(np.float32) * 0.5 + 128.0), 0, 255).astype(
        np.uint8
    )
    output_image = Image.fromarray(result)

    output_dir = script_dir / "img"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "task-1-6-multiply-0.5-add-128.png"
    output_image.save(output_path)

    print(f"Loaded: {input_path}")
    print(f"Result size: {output_image.size}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
