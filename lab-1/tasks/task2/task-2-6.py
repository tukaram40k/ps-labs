import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import os

R = 50
m = np.arange(0, R)
s = 2 * m * (0.9 ** m)

d = np.random.rand(len(m)) - 0.5
x = s + d

M_values = [5, 10]

# output dir
output_dir = os.path.join(os.path.dirname(
    __file__), '..', '..', '.latex', 'images')
os.makedirs(output_dir, exist_ok=True)

plt.figure(figsize=(12, 8))
plt.plot(m, s, 'b-', linewidth=2, label='Original signal s(n)')
plt.plot(m, x, 'k--', linewidth=1, label='Noisy signal x(n)', alpha=0.5)

colors = ['r-', 'g-']
for i, M in enumerate(M_values):
    b = np.ones(M) / M
    a = 1
    y = signal.lfilter(b, a, x)
    plt.plot(m, y, colors[i], linewidth=2,
             label=f'Filtered signal y(n) (M={M})')

plt.grid(True)
plt.title('MAAF Filter Comparison (M=5 vs M=10)')
plt.xlabel('Time index n')
plt.ylabel('Amplitude')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(
    output_dir, 'task-2-6-filtered-comparison-M5-M10.png'), dpi=150)
plt.show()

for M in M_values:
    b = np.ones(M) / M
    a = 1
    y = signal.lfilter(b, a, x)

    plt.figure(figsize=(10, 6))
    plt.plot(m, s, 'b-', label='Original signal s(n)')
    plt.plot(m, x, 'r-', label='Noisy signal x(n)')
    plt.plot(m, y, 'g-', label=f'Filtered signal y(n) (M={M})')
    plt.grid(True)
    plt.title(f'MAF Filtered Signal (M={M})')
    plt.xlabel('Time index n')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(
        output_dir, f'task-2-6-filtered-M{M}.png'), dpi=150)
    plt.show()
