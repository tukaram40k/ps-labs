from pathlib import Path

from PIL import Image

def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    image_path = project_root / "image.png"

    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    with Image.open(image_path) as img:
        width, height = img.size

        left, top = 550, 1
        right, bottom = 1150, 600

        if width < right or height < bottom:
            raise ValueError(
                "image.png must be at least 257x257 to extract a 256x256 region "
                "starting at pixel (1, 1)."
            )

        region = img.crop((left, top, right, bottom))

    output_path = Path(__file__).resolve().parent / "image.png"
    region.save(output_path)

    print(f"Loaded: {image_path}")
    print(f"Region size: {region.size}")
    print(f"Saved region to: {output_path}")

if __name__ == "__main__":
    main()
