"""
Profiling Inference Latency on Inferentia
=========================================

Visualizing token-per-second generation latency is critical for optimizing
Generative AI workloads. This script simulates a benchmark run.
"""
from neuron_core import NeuronRuntime
import matplotlib.pyplot as plt
import numpy as np

runtime = NeuronRuntime()

# 1. Run Benchmark
# Simulating a batch size of 4 with sequence length 128
print("Running warm-up...")
runtime.benchmark_inference((4, 128), iterations=10)

print("Running benchmark...")
latencies = runtime.benchmark_inference((4, 128), iterations=200)

# 2. Calculate Metrics
p99 = np.percentile(latencies, 99)
avg = np.mean(latencies)

print(f"Average Latency: {avg:.2f} ms")
print(f"P99 Latency:     {p99:.2f} ms")

# 3. Visualization
plt.figure(figsize=(10, 6))
# AWS Orange color hex
plt.hist(latencies, bins=30, color='#FF9900', alpha=0.7, edgecolor='black')
plt.axvline(avg, color='k', linestyle='dashed', linewidth=1, label=f'Avg: {avg:.2f}ms')
plt.title("Inference Latency Distribution (Inf2)")
plt.xlabel("Latency (ms)")
plt.ylabel("Frequency")
plt.legend()
# Note: Sphinx-Gallery handles plt.show() automatically
