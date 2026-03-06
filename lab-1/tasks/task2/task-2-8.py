import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import os

R = 1
m = np.arange(0, R, 0.001)
s = 2 * signal.sawtooth(3 * np.pi * m + np.pi / 6)

d = np.random.rand(len(m)) - 0.5
x = s + d

M_values = [50, 100]

# output dir
output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '.latex', 'images')
os.makedirs(output_dir, exist_ok=True)

plt.figure(figsize=(12, 8))
plt.plot(m, s, 'b-', linewidth=2, label='Original signal s(n)')
plt.plot(m, x, 'k--', linewidth=1, label='Noisy signal x(n)', alpha=0.5)

colors = ['r-', 'g-']
for i, M in enumerate(M_values):
    b = np.ones(M) / M
    a = 1
    y = signal.lfilter(b, a, x)
    plt.plot(m, y, colors[i], linewidth=2, label=f'Filtered signal y(n) (M={M})')

plt.grid(True)
plt.title('MAF Filter Comparison for Sawtooth Signal (M=50 vs M=100)')
plt.xlabel('Time index n')
plt.ylabel('Amplitude')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'task-2-8-filtered-comparison-M50-M100.png'), dpi=150)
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
    plt.title(f'MAF Filtered Sawtooth Signal (M={M})')
    plt.xlabel('Time index n')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'task-2-8-filtered-sawtooth-M{M}.png'), dpi=150)
    plt.show()
