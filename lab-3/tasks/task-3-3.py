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

    omega = np.linspace(-np.pi, np.pi, len(yp))

    plt.figure(figsize=(10, 4))
    plt.plot(omega, np.abs(yp), color="tab:green")
    plt.grid(True)
    plt.xlim(-np.pi, np.pi)
    plt.xlabel("Normalized Frequency (rad/sample)")
    plt.ylabel("|Y_shifted|")
    plt.title("Shifted FFT Magnitude on Interval [-pi, pi]")
    save_figure("task-3-3-shifted-spectrum-pi-interval.png")


if __name__ == "__main__":
    main()
