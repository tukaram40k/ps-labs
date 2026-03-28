import numpy as np
import matplotlib.pyplot as plt
import os

R = 50
m = np.arange(0, R)
s = 2 * m * (0.9 ** m)

d = np.random.rand(len(m)) - 0.5

# output dir
output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '.latex', 'images')
os.makedirs(output_dir, exist_ok=True)

plt.figure(figsize=(10, 6))
plt.plot(m, s, 'b-', label='Original signal s(n)')
plt.plot(m, d, 'r-', label='Noise d(n)')
plt.grid(True)
plt.title('Original Signal and Noise (Continuous)')
plt.xlabel('Time index n')
plt.ylabel('Amplitude')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'task-2-3-signal-and-noise.png'), dpi=150)
plt.show()
