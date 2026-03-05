import numpy as np
import matplotlib.pyplot as plt
import os

Ts = 0.01
t = np.arange(0, 5 + Ts, Ts)
x1 = np.random.rand(len(t))

# output dir
output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '.latex', 'images')
os.makedirs(output_dir, exist_ok=True)

plt.figure(figsize=(10, 6))
plt.plot(t, x1)
plt.grid(True)
plt.title('Example of using the rand procedure')
plt.xlabel('Time (s)')
plt.ylabel('Function y(t)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'task-1-1-output.png'), dpi=150)
plt.show()
