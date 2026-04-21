from pathlib import Path

import matplotlib.pyplot as plt


IMG_DIR = Path(__file__).resolve().parent.parent / "img"


def save_figure(filename: str) -> Path:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    output_path = IMG_DIR / filename
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path
