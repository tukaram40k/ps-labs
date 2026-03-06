import numpy as np
import matplotlib.pyplot as plt
import os

def rls_noise_canceller(primary_input, reference_input, num_taps=32, lambda_factor=0.99, delta=0.001):
    n_samples = len(primary_input)
    weights = np.zeros(num_taps)
    output = np.zeros(n_samples)
    weights_history = []
    
    P = (1 / delta) * np.eye(num_taps)
    
    for n in range(num_taps, n_samples):
        x = reference_input[n-num_taps:n][::-1]
        k = P @ x
        alpha = 1 / (lambda_factor + x @ k)
        gain = k * alpha
        
        y = np.dot(weights, x)
        e = primary_input[n] - y
        output[n] = e
        
        weights = weights + gain * e
        P = (P - np.outer(gain, x @ P)) / lambda_factor
        weights_history.append(weights.copy())
    
    return output, np.array(weights_history)

np.random.seed(42)
n_samples = 1000
n = np.arange(n_samples)
s = np.sin(2 * np.pi * 0.05 * n)

noise_source = np.random.randn(n_samples) * 0.5
reference_noise = np.convolve(noise_source, np.ones(10)/10, mode='same')
primary_noise = np.convolve(noise_source, np.ones(5)/5, mode='same') * 0.3
d = s + primary_noise
x = reference_noise

lambda_factor = 0.99
delta = 0.001
num_taps = 32
output, weights_history = rls_noise_canceller(d, x, num_taps, lambda_factor, delta)

# output dir
output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '.latex', 'images')
os.makedirs(output_dir, exist_ok=True)

fig, axes = plt.subplots(4, 1, figsize=(12, 10))

axes[0].plot(n, s, 'b-', linewidth=1.5, label='Original signal s(n)')
axes[0].set_title('Original Signal')
axes[0].set_xlabel('Sample n')
axes[0].set_ylabel('Amplitude')
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].plot(n, d, 'r-', linewidth=1, label='Noisy signal d(n) = s(n) + noise')
axes[1].set_title('Noisy Signal (Primary Input)')
axes[1].set_xlabel('Sample n')
axes[1].set_ylabel('Amplitude')
axes[1].grid(True, alpha=0.3)
axes[1].legend()

axes[2].plot(n, output, 'g-', linewidth=1.5, label='RLS filtered output')
axes[2].plot(n, s, 'b--', linewidth=1, alpha=0.5, label='Original signal')
axes[2].set_title('RLS Adaptive Filter Output (Noise Cancelled)')
axes[2].set_xlabel('Sample n')
axes[2].set_ylabel('Amplitude')
axes[2].grid(True, alpha=0.3)
axes[2].legend()

error = output - s
axes[3].plot(n, error, 'm-', linewidth=1, label='Error (output - original)')
axes[3].set_title('Error Signal')
axes[3].set_xlabel('Sample n')
axes[3].set_ylabel('Amplitude')
axes[3].grid(True, alpha=0.3)
axes[3].legend()

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'task-3-rls-noise-canceller.png'), dpi=150)
plt.show()

print("RLS Noise Canceller Results:")
print(f"Number of samples: {n_samples}")
print(f"Filter taps: {num_taps}")
print(f"Forgetting factor (lambda): {lambda_factor}")
print(f"Final SNR improvement: {10*np.log10(np.var(s)/np.var(error[:100])):.2f} dB")
