import numpy as np
import matplotlib.pyplot as plt
import os

Ts = 0.001
t = np.arange(0, 1 + Ts, Ts)
x2 = np.random.rand(len(t))

# output dir
output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '.latex', 'images')
os.makedirs(output_dir, exist_ok=True)

plt.figure(figsize=(10, 6))
plt.hist(x2, bins=20, edgecolor='black', alpha=0.7)
plt.grid(True, alpha=0.3)
plt.title('Histogram of generated noise x2 (Ts=0.001, t=1s)')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'task-1-4-histogram-x2.png'), dpi=150)
plt.show()
