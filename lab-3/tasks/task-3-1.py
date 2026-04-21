import numpy as np
import matplotlib.pyplot as plt

from common import save_figure


def rectpuls(time: np.ndarray, width: float) -> np.ndarray:
    return np.where(np.abs(time) <= width / 2, 1.0, 0.0)


def main() -> None:
    amplitude = 0.75
    width = 50
    ts = 0.01
    total_time = 100

    t = np.arange(0, total_time + ts, ts)
    x = amplitude * rectpuls(t, width)

    plt.figure(figsize=(10, 4))
    markerline, stemlines, baseline = plt.stem(t, x, linefmt="tab:blue", markerfmt=" ", basefmt="k-")
    markerline.set_visible(False)
    plt.grid(True)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title("Rectangular Pulse Signal (A=0.75, w=50)")
    save_figure("task-3-1-rectangular-pulse.png")


if __name__ == "__main__":
    main()
