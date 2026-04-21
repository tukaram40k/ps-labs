import numpy as np
import matplotlib.pyplot as plt

from common import save_figure


def main() -> None:
    ts = 0.01
    total_time = 50
    t = np.arange(0, total_time + ts, ts)

    rng = np.random.default_rng(seed=42)
    x1 = rng.random(len(t))

    plt.figure(figsize=(10, 4))
    plt.plot(t, x1, color="tab:blue")
    plt.grid(True)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title("White Noise Process")
    save_figure("task-4-1-white-noise.png")


if __name__ == "__main__":
    main()
