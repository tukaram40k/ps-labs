import numpy as np
import matplotlib.pyplot as plt
import os

R = 50
m = np.arange(0, R)
s = 2 * m * (0.9 ** m)

d = np.random.rand(len(m)) - 0.5
x = s + d

# output dir
output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '.latex', 'images')
os.makedirs(output_dir, exist_ok=True)

plt.figure(figsize=(10, 6))
plt.stem(m, x, linefmt='r-', markerfmt='ro', basefmt='k-')
plt.grid(True)
plt.title('Signal with Added Noise (x = s + d)')
plt.xlabel('Time index n')
plt.ylabel('Amplitude')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'task-2-2-noisy-signal.png'), dpi=150)
plt.show()
