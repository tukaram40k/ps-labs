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

    df = 1 / total_time
    f_max = 1 / ts
    f = np.arange(-f_max / 2, f_max / 2 + df, df)

    fu1 = np.fft.fft(x1)
    fu2 = np.fft.fft(y1)
    fu1_shifted = np.fft.fftshift(fu1)
    fu2_shifted = np.fft.fftshift(fu2)

    m_input = np.abs(fu1_shifted)
    m_output = np.abs(fu2_shifted)

    if len(f) != len(m_input):
        f = np.linspace(-f_max / 2, f_max / 2, len(m_input))

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    markerline, stemlines, baseline = axes[0].stem(
        f,
        m_input,
        linefmt="tab:blue",
        markerfmt=" ",
        basefmt="k-",
    )
    markerline.set_visible(False)
    axes[0].grid(True)
    axes[0].set_ylabel("Magnitude")
    axes[0].set_title("FFT Magnitude at Filter Input")

    markerline, stemlines, baseline = axes[1].stem(
        f,
        m_output,
        linefmt="tab:orange",
        markerfmt=" ",
        basefmt="k-",
    )
    markerline.set_visible(False)
    axes[1].grid(True)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Magnitude")
    axes[1].set_title("FFT Magnitude at Filter Output")

    fig.suptitle("White Noise Spectrum Before and After Filtering", fontsize=13)
    save_figure("task-4-3-input-output-spectra-subplots.png")


if __name__ == "__main__":
    main()
