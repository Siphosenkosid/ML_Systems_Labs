from pathlib import Path
import time
import random
import os
import csv
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

# Benchmark configuration
SEED = 42
WARMUP = 10
REPETITIONS = 100
BATCH_SIZE = 1

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# CPU configuration
max_threads = os.cpu_count() or 1
thread_counts = sorted(set([1, 2, 4, 8, max_threads]))

# Directories
lab_dir = Path(__file__).resolve().parents[1]
results_dir = lab_dir / "results"
plots_dir = results_dir / "plots"
models_dir = results_dir / "models"
data_dir = lab_dir.parent / "data"

plots_dir.mkdir(parents=True, exist_ok=True)

# CNN architecture
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10)
        )

    def forward(self, x):
        return self.network(x)


# Load saved model
model = CNN()

model.load_state_dict(
    torch.load(
        models_dir / "benchmark_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Load Fashion-MNIST
dataset = datasets.FashionMNIST(
    root=str(data_dir),
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

image, label = dataset[0]
sample = image.unsqueeze(0)

results = []

print("\nLAB 09 - TASK 4: CPU THREAD SCALING")
print("-" * 75)

print(f"Logical CPU cores: {max_threads}")
print(f"Thread counts: {thread_counts}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Warm-up iterations: {WARMUP}")
print(f"Repetitions: {REPETITIONS}\n")

print(
    f"{'Threads':<10}"
    f"{'Latency (ms)':<18}"
    f"{'Speedup':<15}"
    f"{'Ideal':<12}"
    f"{'Efficiency':<12}"
)

with torch.inference_mode():

    for threads in thread_counts:

        torch.set_num_threads(threads)

        # Warm-up
        for _ in range(WARMUP):
            model(sample)

        times = []

        # Measure inference
        for _ in range(REPETITIONS):

            start = time.perf_counter()
            model(sample)
            end = time.perf_counter()

            times.append(end - start)

        mean_latency = np.mean(times) * 1000
        std_latency = np.std(times) * 1000

        # Single-thread baseline
        if threads == 1:
            baseline_latency = mean_latency

        # Calculate speedup and efficiency
        speedup = baseline_latency / mean_latency
        ideal_speedup = threads
        efficiency = (speedup / threads) * 100

        results.append({
            "threads": threads,
            "latency_ms": mean_latency,
            "std_ms": std_latency,
            "speedup": speedup,
            "ideal_speedup": ideal_speedup,
            "efficiency_percent": efficiency
        })

        print(
            f"{threads:<10}"
            f"{mean_latency:<18.4f}"
            f"{speedup:<15.2f}"
            f"{ideal_speedup:<12}"
            f"{efficiency:<11.2f}%"
        )

# Identify best thread count
best = min(
    results,
    key=lambda row: row["latency_ms"]
)

# Summary
report = f"""
TASK 4 SUMMARY
--------------------------------------------------

Logical CPU cores: {max_threads}
Best thread count: {best['threads']}
Minimum mean latency: {best['latency_ms']:.4f} ms
Maximum measured speedup: {best['speedup']:.2f}x
Parallel efficiency: {best['efficiency_percent']:.2f}%

OBSERVATIONS
Ideal linear speedup assumes that all operations
can be perfectly parallelized without overhead.

Actual speedup may be lower because of:
- Thread management overhead
- Sequential operations
- Memory bandwidth limitations
- CPU resource contention

LIMITATIONS
The experiment uses single-sample inference.
Thread counts above the number of logical CPU
cores may cause oversubscription.
Results are based on one benchmark run per
thread configuration.
"""

print(report)

# Save CSV
with open(
    results_dir / "task4_threads.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

# Save text results
report_lines = [
    "LAB 09 - TASK 4: CPU THREAD SCALING",
    "-" * 75
]

for row in results:

    report_lines.append(
        f"Threads: {row['threads']} | "
        f"Latency: {row['latency_ms']:.4f} ms | "
        f"Speedup: {row['speedup']:.2f}x | "
        f"Ideal: {row['ideal_speedup']}x | "
        f"Efficiency: {row['efficiency_percent']:.2f}%"
    )

report_lines.append(report)

(results_dir / "task4_results.txt").write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

# Plot measured vs ideal speedup
plt.figure(figsize=(10, 6))

plt.plot(
    thread_counts,
    [row["speedup"] for row in results],
    marker="o",
    linewidth=2,
    label="Measured speedup"
)

plt.plot(
    thread_counts,
    thread_counts,
    linestyle="--",
    marker="s",
    label="Ideal linear speedup"
)

plt.title("CPU Thread Count vs Speedup")
plt.xlabel("Number of CPU Threads")
plt.ylabel("Speedup")
plt.xticks(thread_counts)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    plots_dir / "task4_speedup.png",
    dpi=300
)

plt.close()

# Plot latency
plt.figure(figsize=(10, 6))

plt.plot(
    thread_counts,
    [row["latency_ms"] for row in results],
    marker="o",
    linewidth=2
)

plt.title("CPU Thread Count vs Inference Latency")
plt.xlabel("Number of CPU Threads")
plt.ylabel("Mean Latency (ms)")
plt.xticks(thread_counts)
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    plots_dir / "task4_latency.png",
    dpi=300
)

plt.close()

print("All Task 4 results saved successfully.")