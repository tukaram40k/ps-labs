import numpy as np
import matplotlib.pyplot as plt

from common import save_figure


def half_spectrum(freq_hz: float, n: int = 64, t_step: float = 1 / 128) -> tuple[np.ndarray, np.ndarray]:
    k = np.arange(0, n)
    signal = np.sin(2 * np.pi * freq_hz * k * t_step)
    spectrum = np.fft.fft(signal)
    magnitude = np.abs(spectrum)
    hertz = k * (1 / (n * t_step))
    half = n // 2
    return hertz[:half], magnitude[:half]


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

    h20, m20 = half_spectrum(freq_hz=20)
    axes[0].plot(h20, m20, color="tab:green")
    axes[0].grid(True)
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("|F[k]|")
    axes[0].set_title("20 Hz (Bin-Aligned)")

    h19, m19 = half_spectrum(freq_hz=19)
    axes[1].plot(h19, m19, color="tab:red")
    axes[1].grid(True)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_title("19 Hz (Spectral Leakage)")

    fig.suptitle("Half-Spectrum Comparison: 20 Hz vs 19 Hz", fontsize=13)
    save_figure("task-1-4-half-spectrum-comparison-subplots.png")


if __name__ == "__main__":
    main()
