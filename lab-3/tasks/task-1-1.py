import numpy as np
import matplotlib.pyplot as plt

from common import save_figure


def main() -> None:
    n = 64
    t_step = 1 / 128
    k = np.arange(0, n)
    signal = np.sin(2 * np.pi * 20 * k * t_step)

    plt.figure(figsize=(9, 4))
    plt.plot(k, signal, color="tab:blue")
    plt.grid(True)
    plt.xlabel("Index k")
    plt.ylabel("y(t)")
    plt.title("Original Discrete Signal (20 Hz)")
    save_figure("task-1-1-signal-20hz.png")


if __name__ == "__main__":
    main()
