import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate
import os

# Generate a random noisy signal
np.random.seed(42)
n_samples = 100
n = np.arange(n_samples)

# Original signal (combination of sine waves)
original = np.sin(2 * np.pi * 0.1 * n) + 0.5 * np.sin(2 * np.pi * 0.05 * n)

# Add random noise
noise = np.random.randn(n_samples) * 0.3
noisy_signal = original + noise

# Create finer grid for spline interpolation
n_fine = np.arange(0, n_samples, 0.1)

# Apply different spline smoothing factors
smoothing_factors = [0.5, 5, 20, 50]

# output dir
output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '.latex', 'images')
os.makedirs(output_dir, exist_ok=True)

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for i, s in enumerate(smoothing_factors):
    # Create smoothing spline
    spline = interpolate.UnivariateSpline(n, noisy_signal, s=s)
    smoothed = spline(n_fine)
    
    # Plot
    axes[i].plot(n, noisy_signal, 'r-', linewidth=1.5, label='Noisy signal', alpha=0.7)
    axes[i].plot(n_fine, smoothed, 'b-', linewidth=2, label=f'Spline (s={s})')
    axes[i].plot(n_fine, np.sin(2 * np.pi * 0.1 * n_fine) + 0.5 * np.sin(2 * np.pi * 0.05 * n_fine), 
                 'g--', linewidth=1, alpha=0.5, label='Original (reference)')
    axes[i].set_title(f'Smoothing Spline (smoothing factor s={s})')
    axes[i].set_xlabel('Sample n')
    axes[i].set_ylabel('Amplitude')
    axes[i].grid(True, alpha=0.3)
    axes[i].legend()

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'spline-smoothing-experiment.png'), dpi=150)
plt.show()

# Also create a single comparison plot
plt.figure(figsize=(12, 6))
plt.plot(n, noisy_signal, 'r-', linewidth=1.5, label='Noisy signal', alpha=0.7)

colors = ['b-', 'g-', 'm-', 'c-']
for i, s in enumerate(smoothing_factors):
    spline = interpolate.UnivariateSpline(n, noisy_signal, s=s)
    smoothed = spline(n_fine)
    plt.plot(n_fine, smoothed, colors[i], linewidth=2, label=f's={s}', alpha=0.7)

plt.plot(n_fine, np.sin(2 * np.pi * 0.1 * n_fine) + 0.5 * np.sin(2 * np.pi * 0.05 * n_fine), 
         'k--', linewidth=2, label='Original (reference)')
plt.title('Spline Smoothing Comparison - Different Smoothing Factors')
plt.xlabel('Sample n')
plt.ylabel('Amplitude')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'spline-smoothing-comparison.png'), dpi=150)
plt.show()

print("Spline smoothing experiment completed!")
print(f"Smoothing factors tested: {smoothing_factors}")
print("Higher s = smoother result (more regularization)")
print("Lower s = closer to data points (less smoothing)")
