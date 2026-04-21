import numpy as np
import matplotlib.pyplot as plt

from common import save_figure


def rectpuls(time: np.ndarray, width: float) -> np.ndarray:
    return np.where(np.abs(time) <= width / 2, 1.0, 0.0)


def spectrum_for_width(width: float) -> tuple[np.ndarray, np.ndarray]:
    amplitude = 0.75
    ts = 0.01
    total_time = 100

    t = np.arange(0, total_time + ts, ts)
    x = amplitude * rectpuls(t, width)
    y = np.fft.fft(x)

    f_max = 1 / ts
    f = np.linspace(0, f_max, len(y))
    return f, np.abs(y)



def main() -> None:
    widths = [50, 5, 0.5]
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    for ax, width in zip(axes, widths):
        f, magnitude = spectrum_for_width(width)
        markerline, stemlines, baseline = ax.stem(
            f,
            magnitude,
            linefmt="tab:orange",
            markerfmt=" ",
            basefmt="k-",
        )
        markerline.set_visible(False)
        ax.grid(True)
        ax.set_ylabel("|Y(f)|")
        ax.set_title(f"FFT Magnitude of Rectangular Pulse (w={width:g})")

    axes[-1].set_xlabel("Frequency (Hz)")
    fig.suptitle("Rectangular Pulse Spectra for Different Widths", fontsize=13)
    save_figure("task-3-2-spectra-multiple-widths-subplots.png")


if __name__ == "__main__":
    main()
