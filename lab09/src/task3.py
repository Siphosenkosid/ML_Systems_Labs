from pathlib import Path
import time
import random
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

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]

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

# CNN architecture from Task 2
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


# Load saved model from Task 2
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

# Prepare images outside the timed section
images = torch.stack([
    dataset[i][0] for i in range(max(BATCH_SIZES))
])

results = []

print("\nLAB 09 - TASK 3: THROUGHPUT SCALING")
print("-" * 65)

print(
    f"{'Batch size':<12}"
    f"{'Latency (ms)':<18}"
    f"{'Samples/sec':<18}"
    f"{'Speedup':<10}"
)

with torch.inference_mode():

    for batch_size in BATCH_SIZES:

        batch = images[:batch_size].contiguous()

        # Warm-up
        for _ in range(WARMUP):
            model(batch)

        times = []

        # Measure inference
        for _ in range(REPETITIONS):

            start = time.perf_counter()
            model(batch)
            end = time.perf_counter()

            times.append(end - start)

        mean_latency = np.mean(times) * 1000

        total_samples = batch_size * REPETITIONS
        total_time = sum(times)

        throughput = total_samples / total_time

        if batch_size == 1:
            baseline = throughput

        speedup = throughput / baseline

        results.append({
            "batch_size": batch_size,
            "latency_ms": mean_latency,
            "throughput": throughput,
            "speedup": speedup
        })

        print(
            f"{batch_size:<12}"
            f"{mean_latency:<18.4f}"
            f"{throughput:<18.2f}"
            f"{speedup:<10.2f}"
        )

# Identify best batch size
best = max(
    results,
    key=lambda row: row["throughput"]
)

# Identify diminishing returns
plateau = None

for i in range(1, len(results)):

    previous = results[i - 1]["throughput"]
    current = results[i]["throughput"]

    improvement = (
        (current - previous) / previous
    ) * 100

    if improvement < 5:
        plateau = results[i]["batch_size"]
        break

if plateau is None:
    plateau_message = (
        "No plateau detected using the 5% threshold."
    )
else:
    plateau_message = (
        f"First improvement below 5% occurs "
        f"at batch size {plateau}."
    )

# Generate summary
report = f"""
TASK 3 SUMMARY
--------------------------------------------------
Best batch size: {best['batch_size']}
Maximum throughput: {best['throughput']:.2f} samples/sec
Maximum throughput speedup: {best['speedup']:.2f}x

DIMINISHING RETURNS
{plateau_message}

LIMITATIONS
Measurements were collected on a CPU using 4 threads.
The 5% threshold is a practical heuristic.
Independent repeated benchmark runs are needed
to confirm a stable throughput plateau.
"""

print(report)

# Save CSV
with open(
    results_dir / "task3_throughput.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "batch_size",
            "latency_ms",
            "throughput",
            "speedup"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

# Save text report
report_lines = [
    "LAB 09 - TASK 3: THROUGHPUT SCALING",
    "-" * 65
]

for row in results:

    report_lines.append(
        f"Batch {row['batch_size']}: "
        f"Latency = {row['latency_ms']:.4f} ms, "
        f"Throughput = {row['throughput']:.2f} samples/sec, "
        f"Speedup = {row['speedup']:.2f}x"
    )

report_lines.append(report)

(results_dir / "task3_results.txt").write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

# Plot throughput against batch size
plt.figure(figsize=(10, 6))

plt.plot(
    BATCH_SIZES,
    [row["throughput"] for row in results],
    marker="o",
    linewidth=2,
    label="Measured throughput"
)

plt.scatter(
    best["batch_size"],
    best["throughput"],
    color="red",
    s=100,
    label="Maximum throughput"
)

plt.xscale("log", base=2)
plt.xticks(BATCH_SIZES, BATCH_SIZES)

plt.title("Throughput vs Batch Size")
plt.xlabel("Batch Size")
plt.ylabel("Throughput (samples/second)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    plots_dir / "task3_throughput.png",
    dpi=300
)

plt.close()

print("All Task 3 results saved successfully.")