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

    y = np.fft.fft(x)
    yp = np.fft.fftshift(y)

    df = 1 / total_time
    f_max = 1 / ts
    f1 = np.arange(-f_max / 2, f_max / 2 + df, df)
    if len(f1) != len(yp):
        f1 = np.linspace(-f_max / 2, f_max / 2, len(yp))

    plt.figure(figsize=(10, 4))
    plt.plot(f1, np.real(yp), label="Real part", color="tab:blue")
    plt.plot(f1, np.imag(yp), label="Imaginary part", color="tab:red")
    plt.grid(True)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Amplitude")
    plt.title("Real and Imaginary Parts of Shifted FFT")
    plt.legend()
    save_figure("task-3-4-real-imag-shifted-fft.png")


if __name__ == "__main__":
    main()
