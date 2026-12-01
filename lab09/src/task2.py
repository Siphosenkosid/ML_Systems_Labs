from pathlib import Path
import time
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

# Benchmark configuration
SEED = 42
WARMUP = 10
REPETITIONS = 100

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

# Directories
lab_dir = Path(__file__).resolve().parents[1]
results_dir = lab_dir / "results"
plots_dir = results_dir / "plots"
models_dir = results_dir / "models"
data_dir = lab_dir.parent / "data"

plots_dir.mkdir(parents=True, exist_ok=True)
models_dir.mkdir(parents=True, exist_ok=True)

# CNN model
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


# Load Fashion-MNIST
dataset = datasets.FashionMNIST(
    root=str(data_dir),
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

image, label = dataset[0]
sample = image.unsqueeze(0)

# Initialize model
model = CNN()
model.eval()

# Save model for later tasks
torch.save(
    model.state_dict(),
    models_dir / "benchmark_cnn.pth"
)

# Store latency measurements
latencies = []

with torch.inference_mode():

    # Cold-start measurement
    start = time.perf_counter()
    model(sample)
    end = time.perf_counter()

    cold_start = (end - start) * 1000

    # Warm-up
    for _ in range(WARMUP):
        model(sample)

    # Benchmark repetitions
    for _ in range(REPETITIONS):
        start = time.perf_counter()
        model(sample)
        end = time.perf_counter()

        latency = (end - start) * 1000
        latencies.append(latency)

# Calculate statistics
latencies = np.array(latencies)

p50 = np.percentile(latencies, 50)
p95 = np.percentile(latencies, 95)
p99 = np.percentile(latencies, 99)

mean_latency = np.mean(latencies)
std_latency = np.std(latencies)

throughput = REPETITIONS / (np.sum(latencies) / 1000)

cold_start_ratio = cold_start / p50

if cold_start_ratio > 1:
    observation = (
        "First inference was slower than median "
        "warmed-up inference."
    )
else:
    observation = (
        "No clear cold-start slowdown was observed."
    )

# Generate results
report = f"""
LAB 09 - TASK 2: SINGLE-SAMPLE LATENCY
--------------------------------------------------

BENCHMARK CONFIGURATION
Device: CPU
CPU threads: {torch.get_num_threads()}
Batch size: 1
Random seed: {SEED}
Warm-up iterations: {WARMUP}
Repetitions: {REPETITIONS}
Input shape: {tuple(sample.shape)}

LATENCY RESULTS
Cold-start latency: {cold_start:.4f} ms
Mean latency: {mean_latency:.4f} ms
Standard deviation: {std_latency:.4f} ms

p50 latency: {p50:.4f} ms
p95 latency: {p95:.4f} ms
p99 latency: {p99:.4f} ms

Minimum latency: {np.min(latencies):.4f} ms
Maximum latency: {np.max(latencies):.4f} ms

THROUGHPUT
Throughput: {throughput:.2f} samples/second

COLD-START ANALYSIS
Cold-start to median ratio: {cold_start_ratio:.2f}x
Observation: {observation}

LIMITATIONS
Only one cold-start measurement was collected.
The model uses randomly initialized weights.
The benchmark measures model inference only,
excluding dataset loading and preprocessing.
"""

print(report)

# Save report
(results_dir / "task2_results.txt").write_text(
    report,
    encoding="utf-8"
)

# Save raw measurements
np.savetxt(
    results_dir / "task2_latencies.csv",
    latencies,
    delimiter=",",
    header="latency_ms",
    comments=""
)

# Plot latency histogram
plt.figure(figsize=(10, 6))

plt.hist(
    latencies,
    bins=20,
    color="steelblue",
    edgecolor="black",
    alpha=0.8
)

plt.axvline(
    p50, color="green",
    linestyle="--", label=f"p50: {p50:.3f} ms"
)

plt.axvline(
    p95, color="orange",
    linestyle="--", label=f"p95: {p95:.3f} ms"
)

plt.axvline(
    p99, color="red",
    linestyle="--", label=f"p99: {p99:.3f} ms"
)

plt.title("Single-Sample Inference Latency")
plt.xlabel("Latency (ms)")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()

plt.savefig(
    plots_dir / "task2_latency_histogram.png",
    dpi=300
)

plt.close()

print("All Task 2 results saved successfully.")