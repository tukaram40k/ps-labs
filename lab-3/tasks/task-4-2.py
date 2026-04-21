import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter

from common import save_figure


def main() -> None:
    ts = 0.01
    total_time = 50
    t = np.arange(0, total_time + ts, ts)

    rng = np.random.default_rng(seed=42)
    x1 = rng.random(len(t))

    a = np.zeros(3)
    b = np.zeros(1)
    om0 = 2 * np.pi
    dz = 0.05
    gain = 1
    oms = om0 * ts

    a[0] = 1 + 2 * dz * oms + oms**2
    a[1] = -2 * (1 + dz * oms)
    a[2] = 1
    b[0] = gain * 2 * dz * oms**2

    y1 = lfilter(b, a, x1)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    axes[0].plot(t, x1, color="tab:blue")
    axes[0].grid(True)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("White Noise at Filter Input")

    axes[1].plot(t, y1, color="tab:orange")
    axes[1].grid(True)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Amplitude")
    axes[1].set_title("Filtered Noise at Output")

    fig.suptitle("Input vs Output Noise Signals", fontsize=13)
    save_figure("task-4-2-input-output-noise-subplots.png")


if __name__ == "__main__":
    main()
