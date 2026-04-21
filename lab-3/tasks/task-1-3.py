import numpy as np
import matplotlib.pyplot as plt

from common import save_figure


def main() -> None:
    n = 64
    t_step = 1 / 128
    k = np.arange(0, n)
    signal = np.sin(2 * np.pi * 20 * k * t_step)

    spectrum = np.fft.fft(signal)
    magnitude = np.abs(spectrum)
    hertz = k * (1 / (n * t_step))

    half = n // 2
    plt.figure(figsize=(9, 4))
    plt.plot(hertz[:half], magnitude[:half], color="tab:green")
    plt.grid(True)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("|F[k]|")
    plt.title("Half-Spectrum in Hz (20 Hz Signal)")
    save_figure("task-1-3-half-spectrum-20hz.png")


if __name__ == "__main__":
    main()
