import numpy as np
import matplotlib.pyplot as plt

from common import save_figure


def main() -> None:
    fs = 2000.0
    duration = 1.0
    t = np.arange(0, duration, 1 / fs)

    carrier_freq = 50.0
    modulation_index = 0.8
    modulation_frequencies = [2.0, 8.0, 20.0]

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))

    for row, mod_freq in enumerate(modulation_frequencies):
        wave_ax = axes[row, 0]
        spec_ax = axes[row, 1]

        signal = (1 + modulation_index * np.cos(2 * np.pi * mod_freq * t)) * np.cos(
            2 * np.pi * carrier_freq * t
        )

        spectrum = np.fft.fftshift(np.fft.fft(signal))
        freqs = np.fft.fftshift(np.fft.fftfreq(len(signal), d=1 / fs))
        magnitude = np.abs(spectrum) / len(signal)

        wave_ax.plot(t, signal, color="tab:green")
        wave_ax.set_xlim(0, duration)
        wave_ax.set_ylabel("Amplitude")
        wave_ax.grid(True)
        wave_ax.set_title(f"Waveform (fm = {mod_freq:g} Hz)")

        spec_ax.plot(freqs, magnitude, color="tab:blue")
        spec_ax.set_xlim(0, 120)
        spec_ax.set_ylabel("|F(f)|")
        spec_ax.grid(True)
        spec_ax.set_title(f"Magnitude Spectrum (fm = {mod_freq:g} Hz)")

    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Frequency (Hz)")
    fig.suptitle("Modulated Waveforms and Their Fourier Magnitudes", fontsize=14)

    save_figure("task-5-modulation-frequency-vs-fourier-magnitude.png")


if __name__ == "__main__":
    main()
