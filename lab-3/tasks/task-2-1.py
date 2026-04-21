import numpy as np
import matplotlib.pyplot as plt

from common import save_figure


def analyze_two_tones(freq1: float, freq2: float, fs: float = 99.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.linspace(0, 1, 100, endpoint=True)
    x = np.sin(2 * np.pi * freq1 * t) + np.sin(2 * np.pi * freq2 * t)

    y = np.fft.fft(x)
    magnitude = np.abs(y)
    phase_deg = np.unwrap(np.angle(y)) * 180 / np.pi

    f = np.arange(0, len(y)) * fs / len(y)
    return f, magnitude, phase_deg


def main() -> None:
    frequency_pairs = [
        (15, 40),
        (10, 25),
        (20, 35),
        (12, 45),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    all_ticks: set[int] = set()

    for f1, f2 in frequency_pairs:
        f, magnitude, phase_deg = analyze_two_tones(f1, f2)
        label = f"{f1:g} Hz + {f2:g} Hz"

        axes[0].plot(f, magnitude, label=label)
        axes[1].plot(f, phase_deg, label=label)

        all_ticks.update({int(f1), int(f2), int(99 - f2), int(99 - f1)})

    axes[0].grid(True)
    axes[0].set_ylabel("Magnitude")
    axes[0].set_title("Magnitude Spectra")
    axes[0].legend()

    axes[1].grid(True)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Phase (degrees)")
    axes[1].set_title("Phase Spectra")
    axes[1].legend()
    axes[1].set_xticks(sorted(all_ticks))

    fig.suptitle("DFT Magnitude and Phase for Two-Tone Signals", fontsize=13)
    save_figure("task-2-1-magnitude-phase-subplots.png")


if __name__ == "__main__":
    main()
