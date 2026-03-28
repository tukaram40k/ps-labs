import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import os

Ts = 0.001
om0 = 2 * np.pi
dz = 0.005
A = 1

oms = om0 * Ts
a = np.zeros(3)
b = np.zeros(3)

a[0] = 1 + 2 * dz * oms + oms**2
a[1] = -2 * (1 + dz * oms)
a[2] = 1
b[0] = A * 2 * oms**2

t = np.arange(0, 50 + Ts, Ts)
x2 = np.random.rand(len(t))

y2 = signal.lfilter(b, a, x2)

# output dir
output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '.latex', 'images')
os.makedirs(output_dir, exist_ok=True)

plt.figure(figsize=(10, 6))
plt.plot(t, y2)
plt.grid(True)
plt.title('Noise filtering with a second-order filter (Ts=0.001)')
plt.xlabel('Time (s)')
plt.ylabel('Function y(t)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'task-1-6-filtered-y2.png'), dpi=150)
plt.show()
