import numpy as np
import matplotlib.pyplot as plt

from common import save_figure


def generate_signal(freq_hz: float, n: int = 64, t_step: float = 1 / 128) -> tuple[np.ndarray, np.ndarray]:
    k = np.arange(0, n)
    signal = np.sin(2 * np.pi * freq_hz * k * t_step)
    return k, signal


def main() -> None:
    # Includes the requested 20 Hz and 108 Hz checks, plus
    # several frequencies below and above the Nyquist limit (64 Hz).
    frequencies_hz = [10, 20, 40, 70, 90, 108]

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, sharey=True)

    for ax, freq_hz in zip(axes.ravel(), frequencies_hz):
        k, signal = generate_signal(freq_hz=freq_hz)
        spectrum = np.fft.fft(signal)

        ax.plot(k, np.abs(spectrum), color="tab:orange")
        ax.grid(True)
        ax.set_title(f"f = {freq_hz:g} Hz")
        ax.set_xlabel("Frequency-bin index k")
        ax.set_ylabel("|F[k]|")

    fig.suptitle("FFT Magnitude for Multiple Signal Frequencies", fontsize=13)
    save_figure("task-1-2-fft-multiple-frequencies-subplots.png")


if __name__ == "__main__":
    main()
