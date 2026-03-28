from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


def _images_dir() -> str:
	return os.path.join(os.path.dirname(__file__), "..", ".latex", "images")


def _savefig(name: str) -> str:
	out_dir = _images_dir()
	os.makedirs(out_dir, exist_ok=True)
	path = os.path.join(out_dir, name)
	plt.tight_layout()
	plt.savefig(path, dpi=150)
	return path


def stem(ax: plt.Axes, x: np.ndarray, y: np.ndarray, title: str, xlabel: str = "n") -> None:
	"""Matlab-like discrete plot."""
	# `use_line_collection` was removed/changed across matplotlib versions.
	# Avoid passing it to stay compatible.
	ax.stem(x, y, basefmt=" ")
	ax.set_title(title)
	ax.set_xlabel(xlabel)
	ax.grid(True, alpha=0.3)


def convolution_direct(a: np.ndarray, b: np.ndarray) -> np.ndarray:
	return np.convolve(a, b)


def convolution_via_fft(a: np.ndarray, b: np.ndarray, m: int) -> np.ndarray:
	"""Compute linear convolution using FFT of length m (zero padding)."""
	A = np.fft.fft(a, n=m)
	B = np.fft.fft(b, n=m)
	p = A * B
	y = np.fft.ifft(p)
	# If inputs are real, imaginary parts should be near numerical noise.
	return np.real_if_close(y, tol=1e4)


@dataclass(frozen=True)
class BenchmarkResult:
	n_a: int
	n_b: int
	m: int
	direct_s: float
	fft_s: float


def _next_pow2(n: int) -> int:
	return 1 if n <= 1 else 2 ** int(np.ceil(np.log2(n)))


def benchmark(a: np.ndarray, b: np.ndarray, prefer_pow2_fft: bool = True) -> BenchmarkResult:
	m_lin = len(a) + len(b) - 1
	m = _next_pow2(m_lin) if prefer_pow2_fft else m_lin

	t0 = time.perf_counter()
	_ = convolution_direct(a, b)
	t1 = time.perf_counter()

	_ = convolution_via_fft(a, b, m=m)
	t2 = time.perf_counter()

	return BenchmarkResult(
		n_a=len(a),
		n_b=len(b),
		m=m,
		direct_s=t1 - t0,
		fft_s=t2 - t1,
	)


def task_small_sequences() -> None:
	# 1) Generate two finite sequences (length 5 and 4).
	a = np.array([-2, 0, 1, -1, 3], dtype=float)
	b = np.array([1, 2, 0, -1], dtype=float)

	n_a = np.arange(1, len(a) + 1)
	n_b = np.arange(1, len(b) + 1)

	fig, axes = plt.subplots(2, 1, figsize=(10, 6))
	stem(axes[0], n_a, a, "Sequence a(n)")
	stem(axes[1], n_b, b, "Sequence b(n)")
	_savefig("lab2-task1-1-sequences.png")
	plt.close(fig)

	# 2) Direct convolution.
	c = convolution_direct(a, b)
	k = np.arange(1, len(c) + 1)

	fig, ax = plt.subplots(1, 1, figsize=(10, 4))
	stem(ax, k, c, "Direct convolution c = conv(a, b)")
	_savefig("lab2-task1-2-direct-conv.png")
	plt.close(fig)

	# 3) Fourier transforms (length m = 8 = 5+4-1), and their product.
	m = len(c)
	AE = np.fft.fft(a, n=m)
	BE = np.fft.fft(b, n=m)
	p = AE * BE

	fig, axes = plt.subplots(2, 1, figsize=(10, 6))
	stem(axes[0], k, np.abs(p), "|FFT(a) * FFT(b)| (m=8)", xlabel="k")
	stem(axes[1], k, np.angle(p), "angle(FFT(a) * FFT(b)) (m=8)", xlabel="k")
	_savefig("lab2-task1-3-fft-product.png")
	plt.close(fig)

	# 4) Inverse Fourier transform of the product.
	y1 = np.fft.ifft(p)
	y1r = np.real_if_close(y1, tol=1e4)

	fig, ax = plt.subplots(1, 1, figsize=(10, 4))
	stem(ax, k, np.real(y1r), "IFFT(FFT(a) * FFT(b))", xlabel="k")
	_savefig("lab2-task1-4-ifft.png")
	plt.close(fig)

	# 5) Compare results and show error.
	error = c - np.real(y1r)
	fig, axes = plt.subplots(3, 1, figsize=(10, 8))
	stem(axes[0], k, c, "Direct convolution c", xlabel="k")
	stem(axes[1], k, np.real(y1r), "IFFT result y1", xlabel="k")
	stem(axes[2], k, error, "Error: c - y1", xlabel="k")
	_savefig("lab2-task1-5-compare.png")
	plt.close(fig)

	print("Small sequences")
	print("a:", a)
	print("b:", b)
	print("c=conv(a,b):", c)
	print("y1=ifft(fft(a)*fft(b)):", np.real(y1r))
	print("max|error|:", float(np.max(np.abs(error))))


def _make_long_signals(n: int) -> tuple[np.ndarray, np.ndarray]:
	# Use simple waveforms similar to lab-1 suggestions.
	# We avoid scipy dependencies by using sign(sin) for square and sawtooth via modulo.
	t = np.arange(0, n, dtype=float)
	w = 2 * np.pi * 20.0 / n
	square = 2.0 * np.sign(np.sin(w * t + 1.0))
	saw = 3.0 * (2.0 * ((t / n) % 1.0) - 1.0)
	return square, saw


def task_benchmarks(lengths: Iterable[int] = (2**12, 2**13, 2**14)) -> None:
	results: list[BenchmarkResult] = []
	for n in lengths:
		a, b = _make_long_signals(n)
		results.append(benchmark(a, b, prefer_pow2_fft=True))

	# plot timings
	xs = np.array([r.n_a for r in results])
	direct = np.array([r.direct_s for r in results])
	fft = np.array([r.fft_s for r in results])

	fig, ax = plt.subplots(1, 1, figsize=(10, 5))
	ax.plot(xs, direct, marker="o", label="Direct conv (numpy.convolve)")
	ax.plot(xs, fft, marker="o", label="FFT method (fft/ifft)")
	ax.set_xlabel("Signal length (N)")
	ax.set_ylabel("Time (s)")
	ax.set_title("Convolution runtime: direct vs FFT")
	ax.grid(True, alpha=0.3)
	ax.legend()
	_savefig("lab2-task1-6-benchmark.png")
	plt.close(fig)

	print("\nBenchmarks")
	for r in results:
		print(
			f"N={r.n_a:>7} (m={r.m:>7}) | direct={r.direct_s:.6f}s | fft={r.fft_s:.6f}s"
		)


# =============================================================================
# Task 7: Repeat benchmarks for even larger sequence lengths
# =============================================================================

def task_benchmarks_very_large(lengths: Iterable[int] = (2**17, 2**18, 2**19)) -> None:
	"""Task 7: Benchmark for very large sequences (131072, 262144, 524288)."""
	results: list[BenchmarkResult] = []
	for n in lengths:
		a, b = _make_long_signals(n)
		results.append(benchmark(a, b, prefer_pow2_fft=True))

	# plot timings
	xs = np.array([r.n_a for r in results])
	direct = np.array([r.direct_s for r in results])
	fft = np.array([r.fft_s for r in results])

	fig, ax = plt.subplots(1, 1, figsize=(10, 5))
	ax.plot(xs, direct, marker="o", label="Direct conv (numpy.convolve)")
	ax.plot(xs, fft, marker="o", label="FFT method (fft/ifft)")
	ax.set_xlabel("Signal length (N)")
	ax.set_ylabel("Time (s)")
	ax.set_title("Convolution runtime: direct vs FFT (Very Large Sequences)")
	ax.grid(True, alpha=0.3)
	ax.legend()
	_savefig("lab2-task1-7-benchmark-very-large.png")
	plt.close(fig)

	print("\nVery Large Benchmarks")
	for r in results:
		print(
			f"N={r.n_a:>7} (m={r.m:>7}) | direct={r.direct_s:.6f}s | fft={r.fft_s:.6f}s"
		)


# =============================================================================
# Tasks 8-10: Block Convolution (Overlap-Add Method)
# =============================================================================

def block_convolution_overlap_add(
	x: np.ndarray, h: np.ndarray, block_size: int
) -> np.ndarray:
	"""
	Perform block convolution using the overlap-add method.

	The input signal x is divided into overlapping blocks of size block_size.
	Each block is convolved with h, and the results are added with proper overlap.

	Parameters
	----------
	x : np.ndarray
		Input signal
	h : np.ndarray
		Impulse response
	block_size : int
		Size of each block (number of input samples per block)

	Returns
	-------
	y : np.ndarray
		Output signal (full linear convolution result)
	"""
	L = len(h)
	M = block_size
	P = M + L - 1  # Output block size after convolution

	# Number of blocks needed
	num_blocks = int(np.ceil(len(x) / M))

	# Initialize output
	y = np.zeros(len(x) + len(h) - 1)

	for i in range(num_blocks):
		# Extract block (zero-pad if necessary)
		start_idx = i * M
		end_idx = min(start_idx + M, len(x))
		block = np.zeros(M)
		block[: end_idx - start_idx] = x[start_idx:end_idx]

		# Convolve block with h
		block_output = np.convolve(block, h)

		# Add to output with proper overlap
		output_start = i * M
		output_end = output_start + len(block_output)
		y[output_start:output_end] += block_output

	return y


def task_block_convolution() -> None:
	"""
	Tasks 8-10: Block convolution demonstration.

	Task 8:  Given two signals a and b, compute direct convolution.
	Task 9:  Split input signal into blocks and convolve separately.
	Task 10: Combine block results using overlap-add method.
	"""
	# Task 8: Given signals
	a = np.array([1, 4, 2], dtype=float)  # Input signal
	b = np.array([1, 2, 3, 4, 5, 4, 3, 3, 2, 2, 1, 1], dtype=float)  # Impulse response

	# Direct convolution (length = 3 + 12 - 1 = 14)
	c_direct = np.convolve(a, b)
	k_direct = np.arange(1, len(c_direct) + 1)

	fig, ax = plt.subplots(1, 1, figsize=(10, 4))
	stem(ax, k_direct, c_direct, "Direct convolution (length=14)")
	_savefig("lab2-task1-8-direct-conv.png")
	plt.close(fig)

	print("\nTask 8: Direct convolution")
	print(f"a = {a}")
	print(f"b = {b}")
	print(f"c_direct = {c_direct}")
	print(f"Length: {len(c_direct)}")

	# Task 9: Split *input signal* into two blocks of 6 samples each.
	# The document uses `a1 = a(1:6)` and `a2 = a(7:end)`.
	# With the given a=[1,4,2] we can't form 6-sample blocks, so we must pad
	# the input with zeros to length 12 to demonstrate the block method.
	# This keeps the math consistent with the document's overlap-add formula.
	block_len = 6
	a_padded = np.pad(a, (0, 2 * block_len - len(a)))  # -> length 12
	a1 = a_padded[:block_len]
	a2 = a_padded[block_len:]

	print("\nTask 9: Splitting signal into 2 blocks (6 samples each)")
	print(f"a padded to 12 samples: {a_padded}")
	print(f"a1 = {a1} (length={len(a1)})")
	print(f"a2 = {a2} (length={len(a2)})")

	# Convolve each block with the impulse response b
	c1 = np.convolve(a1, b)  # Length = 6 + 12 - 1 = 17
	c2 = np.convolve(a2, b)  # Length = 6 + 12 - 1 = 17

	k_block = np.arange(1, len(c1) + 1)

	fig, axes = plt.subplots(2, 1, figsize=(10, 6))
	stem(axes[0], k_block, c1, "Block 1 convolution c1 = conv(a1, b)")
	stem(axes[1], k_block, c2, "Block 2 convolution c2 = conv(a2, b)")
	_savefig("lab2-task1-9-block-convolutions.png")
	plt.close(fig)

	print(f"\nc1 = {c1} (length={len(c1)})")
	print(f"c2 = {c2} (length={len(c2)})")

	# Task 10: Combine block results.
	# The document gives the (1-based) vector concat formula:
	#   c_add = [c1(1:6) c1(7:8)+c2(1:2) c2(3:end)]
	# That specific indexing assumes len(b)=3 and block_len=6 (so each block conv has
	# length 8). Here len(b)=12, so the general overlap-add is the correct equivalent.
	# We still respect the *concept*: output of block 2 is shifted by block_len samples.
	c_add = np.zeros(len(a_padded) + len(b) - 1)
	c_add[0 : len(c1)] += c1
	c_add[block_len : block_len + len(c2)] += c2

	k_add = np.arange(1, len(c_add) + 1)

	fig, ax = plt.subplots(1, 1, figsize=(10, 4))
	stem(ax, k_add, c_add, "Final convolution via overlap-add")
	_savefig("lab2-task1-10-overlap-add-result.png")
	plt.close(fig)

	print("\nTask 10: Combined result")
	print(f"c_add = {c_add}")
	print(f"Length: {len(c_add)}")

	# Verify correctness against direct convolution of the padded signal.
	c_direct_padded = np.convolve(a_padded, b)
	error = c_direct_padded - c_add
	print(f"\nVerification: max|error| = {np.max(np.abs(error))}")

	# Compare direct vs block convolution
	k_direct_padded = np.arange(1, len(c_direct_padded) + 1)
	fig, axes = plt.subplots(2, 1, figsize=(10, 6))
	stem(axes[0], k_direct_padded, c_direct_padded, "Direct convolution (a padded)")
	stem(axes[1], k_add, c_add, "Block convolution (overlap-add)")
	_savefig("lab2-task1-8-10-comparison.png")
	plt.close(fig)


# =============================================================================
# Task 11-12: Simulink-style Block Diagram Simulation
# =============================================================================

def simulink_style_convolution(a: np.ndarray, b: np.ndarray) -> np.ndarray:
	"""
	Simulate a Simulink-style block diagram for convolution.

	This mimics the DSP block diagram where:
	- Two DSP Constant blocks provide input signals
	- A Convolution block computes the result
	- FFT-based processing is used internally
	"""
	m = len(a) + len(b) - 1
	m_fft = _next_pow2(m)  # FFT requires power of 2 length

	# FFT-based convolution (as in Simulink DSP blocks)
	A = np.fft.fft(a, n=m_fft)
	B = np.fft.fft(b, n=m_fft)
	p = A * B
	y = np.fft.ifft(p)

	return np.real_if_close(y[:m], tol=1e4)


def task_simulink_block_diagram() -> None:
	"""
	Task 11: Simulate Simulink block diagram for convolution.
	Task 12: Repeat benchmark with zero-padding to 2^n.
	"""
	# Task 11: Use the same signals as in block convolution
	a = np.array([1, 4, 2], dtype=float)
	b = np.array([1, 2, 3, 4, 5, 4, 3, 3, 2, 2, 1, 1], dtype=float)

	# Simulink-style convolution
	c_simulink = simulink_style_convolution(a, b)
	k = np.arange(1, len(c_simulink) + 1)

	fig, ax = plt.subplots(1, 1, figsize=(10, 4))
	stem(ax, k, c_simulink, "Simulink-style convolution (FFT-based)")
	_savefig("lab2-task1-11-simulink-conv.png")
	plt.close(fig)

	print("\nTask 11: Simulink-style block diagram")
	print(f"a = {a}")
	print(f"b = {b}")
	print(f"c_simulink = {c_simulink}")

	# Verify against direct convolution
	c_direct = np.convolve(a, b)
	error = c_direct - c_simulink
	print(f"Verification: max|error| = {np.max(np.abs(error))}")

	# Task 12: Benchmark with zero-padding to 2^n
	# Use longer signals with zero-padding
	lengths = [2**10, 2**11, 2**12]

	results_simulink: list[BenchmarkResult] = []
	for n in lengths:
		a_long, b_long = _make_long_signals(n)
		results_simulink.append(benchmark(a_long, b_long, prefer_pow2_fft=True))

	# plot timings
	xs = np.array([r.n_a for r in results_simulink])
	direct = np.array([r.direct_s for r in results_simulink])
	fft = np.array([r.fft_s for r in results_simulink])

	fig, ax = plt.subplots(1, 1, figsize=(10, 5))
	ax.plot(xs, direct, marker="o", label="Direct conv")
	ax.plot(xs, fft, marker="o", label="FFT method (Simulink-style, 2^n padding)")
	ax.set_xlabel("Signal length (N)")
	ax.set_ylabel("Time (s)")
	ax.set_title("Simulink-style convolution benchmark (Task 12)")
	ax.grid(True, alpha=0.3)
	ax.legend()
	_savefig("lab2-task1-12-simulink-benchmark.png")
	plt.close(fig)

	print("\nTask 12: Simulink-style benchmark (with 2^n zero-padding)")
	for r in results_simulink:
		print(
			f"N={r.n_a:>7} (m={r.m:>7}) | direct={r.direct_s:.6f}s | fft={r.fft_s:.6f}s"
		)


def main() -> None:
	task_small_sequences()
	task_benchmarks()
	task_benchmarks_very_large()
	task_block_convolution()
	task_simulink_block_diagram()


if __name__ == "__main__":
	main()
