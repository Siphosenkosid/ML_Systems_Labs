from pathlib import Path
import time
import random
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt

# Benchmark configuration
SEED = 42
WARMUP = 10
REPETITIONS = 100
THREADS = 4

MATRIX_SIZES = [128, 256, 512, 1024, 2048]
VECTOR_SIZE = 10_000_000

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(THREADS)

# CPU specifications
CPU_NAME = "Intel Core i7-8650U"
PHYSICAL_CORES = 4
BASE_FREQUENCY = 1.90
TURBO_FREQUENCY = 4.20
FLOPS_PER_CYCLE = 32

PEAK_GFLOPS = (
    PHYSICAL_CORES
    * BASE_FREQUENCY
    * FLOPS_PER_CYCLE
)

PEAK_BANDWIDTH = 37.5

RIDGE_POINT = PEAK_GFLOPS / PEAK_BANDWIDTH

SOURCE = (
    "https://www.intel.com/content/www/us/en/products/"
    "sku/124968/intel-core-i78650u-processor-8m-cache-"
    "up-to-4-20-ghz/specifications.html"
)

# Directories
lab_dir = Path(__file__).resolve().parents[1]
results_dir = lab_dir / "results"
plots_dir = results_dir / "plots"

plots_dir.mkdir(parents=True, exist_ok=True)

results = []

# Benchmark helper
def benchmark(operation):

    with torch.inference_mode():

        # Warm-up
        for _ in range(WARMUP):
            operation()

        times = []

        # Measurements
        for _ in range(REPETITIONS):

            start = time.perf_counter()
            operation()
            end = time.perf_counter()

            times.append(end - start)

    return np.mean(times), np.std(times)


# Roofline classification
def classify_workload(intensity):

    if intensity < RIDGE_POINT:
        return "Memory-bound"

    return "Compute-bound"


print("\nLAB 09 - TASK 5: ROOFLINE EXPERIMENT")
print("-" * 75)

print(f"CPU: {CPU_NAME}")
print(f"Physical cores: {PHYSICAL_CORES}")
print(f"CPU threads used: {THREADS}")
print(f"Data type: Float32")
print(f"Warm-up iterations: {WARMUP}")
print(f"Repetitions: {REPETITIONS}")

print("\nHARDWARE REFERENCE")
print("-" * 75)

print(f"Base frequency: {BASE_FREQUENCY} GHz")
print(f"Maximum turbo: {TURBO_FREQUENCY} GHz")
print(f"Estimated base-clock peak: {PEAK_GFLOPS:.2f} GFLOP/s")
print(f"Published peak bandwidth: {PEAK_BANDWIDTH:.2f} GB/s")
print(f"Ridge point: {RIDGE_POINT:.2f} FLOP/byte")

# Part A: Matrix multiplication
print("\nPART A: MATRIX MULTIPLICATION")
print("-" * 75)

print(
    f"{'Size':<10}"
    f"{'Time (ms)':<15}"
    f"{'GFLOP/s':<15}"
    f"{'Intensity':<15}"
    f"{'Classification':<18}"
)

for n in MATRIX_SIZES:

    # Create input matrices
    a = torch.randn(n, n, dtype=torch.float32)
    b = torch.randn(n, n, dtype=torch.float32)

    # Preallocate output
    c = torch.empty(n, n, dtype=torch.float32)

    # Benchmark matrix multiplication
    mean_time, std_time = benchmark(
        lambda: torch.mm(a, b, out=c)
    )

    # Calculate floating-point operations
    flops = 2 * n ** 3

    achieved_gflops = flops / mean_time / 1e9

    # Minimum estimated memory traffic
    bytes_accessed = 3 * n ** 2 * 4

    intensity = flops / bytes_accessed

    classification = classify_workload(intensity)

    results.append({
        "workload": f"MatMul {n}x{n}",
        "size": n,
        "time_ms": mean_time * 1000,
        "std_ms": std_time * 1000,
        "gflops": achieved_gflops,
        "bandwidth_gbs": "",
        "intensity": intensity,
        "classification": classification
    })

    print(
        f"{n:<10}"
        f"{mean_time * 1000:<15.4f}"
        f"{achieved_gflops:<15.2f}"
        f"{intensity:<15.2f}"
        f"{classification:<18}"
    )


# Part B: Element-wise addition
print("\nPART B: ELEMENT-WISE ADDITION")
print("-" * 75)

a = torch.randn(VECTOR_SIZE, dtype=torch.float32)
b = torch.randn(VECTOR_SIZE, dtype=torch.float32)
c = torch.empty(VECTOR_SIZE, dtype=torch.float32)

mean_time, std_time = benchmark(
    lambda: torch.add(a, b, out=c)
)

# One addition per element
flops = VECTOR_SIZE

# Two inputs and one output
bytes_accessed = 3 * 4 * VECTOR_SIZE

achieved_bandwidth = bytes_accessed / mean_time / 1e9
achieved_gflops = flops / mean_time / 1e9

intensity = flops / bytes_accessed

classification = classify_workload(intensity)

results.append({
    "workload": "Element-wise addition",
    "size": VECTOR_SIZE,
    "time_ms": mean_time * 1000,
    "std_ms": std_time * 1000,
    "gflops": achieved_gflops,
    "bandwidth_gbs": achieved_bandwidth,
    "intensity": intensity,
    "classification": classification
})

print(f"Vector size: {VECTOR_SIZE:,}")
print(f"Mean execution time: {mean_time * 1000:.4f} ms")
print(f"Memory traffic: {bytes_accessed / 1e6:.2f} MB")
print(f"Achieved bandwidth: {achieved_bandwidth:.2f} GB/s")
print(f"Achieved performance: {achieved_gflops:.4f} GFLOP/s")
print(f"Arithmetic intensity: {intensity:.4f} FLOP/byte")
print(f"Classification: {classification}")

# Performance analysis
matrix_results = results[:-1]

best_matrix = max(
    matrix_results,
    key=lambda row: row["gflops"]
)

compute_efficiency = (
    best_matrix["gflops"] / PEAK_GFLOPS
) * 100

memory_efficiency = (
    achieved_bandwidth / PEAK_BANDWIDTH
) * 100

summary = f"""
TASK 5 SUMMARY
--------------------------------------------------

Best matrix size: {best_matrix['size']}
Maximum matrix performance: {best_matrix['gflops']:.2f} GFLOP/s

Estimated base-clock peak: {PEAK_GFLOPS:.2f} GFLOP/s
Percentage of base-clock reference: {compute_efficiency:.2f}%

Measured memory bandwidth: {achieved_bandwidth:.2f} GB/s
Published peak bandwidth: {PEAK_BANDWIDTH:.2f} GB/s
Percentage of published bandwidth: {memory_efficiency:.2f}%

ROOFLINE ANALYSIS
Ridge point: {RIDGE_POINT:.2f} FLOP/byte

Matrix multiplication has relatively high arithmetic
intensity because matrix elements can be reused.

Element-wise addition has low arithmetic intensity
because each element requires memory access but
only one floating-point operation.

LIMITATIONS
- CPU compute peak is estimated at base frequency.
- Actual CPU frequency can change during execution.
- Memory bandwidth depends on RAM configuration.
- Matrix memory traffic is a theoretical minimum.
- Cache effects and execution overhead affect results.
- Classifications are roofline predictions, not
  direct measurements of hardware bottlenecks.
- Percentages above 100 may occur when turbo
  frequency or cache effects exceed the reference.

SOURCE
{SOURCE}
"""

print(summary)

# Save CSV
with open(
    results_dir / "task5_roofline.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

# Save text report
report_lines = [
    "LAB 09 - TASK 5: ROOFLINE EXPERIMENT",
    "-" * 75,
    f"CPU: {CPU_NAME}",
    f"CPU threads: {THREADS}",
    f"Warm-up: {WARMUP}",
    f"Repetitions: {REPETITIONS}"
]

for row in results:

    report_lines.append(
        f"\nWorkload: {row['workload']}\n"
        f"Time: {row['time_ms']:.4f} ms\n"
        f"Performance: {row['gflops']:.4f} GFLOP/s\n"
        f"Arithmetic intensity: {row['intensity']:.4f}\n"
        f"Classification: {row['classification']}"
    )

report_lines.append(summary)

(results_dir / "task5_results.txt").write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

# Plot 1: Matrix multiplication performance
plt.figure(figsize=(10, 6))

plt.plot(
    MATRIX_SIZES,
    [row["gflops"] for row in matrix_results],
    marker="o",
    linewidth=2,
    label="Measured performance"
)

plt.axhline(
    PEAK_GFLOPS,
    color="red",
    linestyle="--",
    label="Estimated base-clock peak"
)

plt.xscale("log", base=2)
plt.xticks(MATRIX_SIZES, MATRIX_SIZES)

plt.title("Matrix Multiplication Performance")
plt.xlabel("Matrix Size")
plt.ylabel("Performance (GFLOP/s)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    plots_dir / "task5_matmul_performance.png",
    dpi=300
)

plt.close()

# Plot 2: Memory bandwidth
plt.figure(figsize=(8, 6))

plt.bar(
    ["Measured bandwidth", "Published peak"],
    [achieved_bandwidth, PEAK_BANDWIDTH],
    color=["steelblue", "orange"]
)

plt.title("Memory Bandwidth Comparison")
plt.ylabel("Bandwidth (GB/s)")
plt.tight_layout()

plt.savefig(
    plots_dir / "task5_memory_bandwidth.png",
    dpi=300
)

plt.close()

# Plot 3: Roofline model
intensities = np.logspace(-2, 3, 500)

roofline = np.minimum(
    PEAK_GFLOPS,
    PEAK_BANDWIDTH * intensities
)

plt.figure(figsize=(11, 7))

plt.loglog(
    intensities,
    roofline,
    color="black",
    linewidth=2,
    label="Reference roofline"
)

plt.axvline(
    RIDGE_POINT,
    color="red",
    linestyle="--",
    label=f"Ridge point: {RIDGE_POINT:.2f}"
)

for row in results:

    plt.scatter(
        row["intensity"],
        row["gflops"],
        s=65,
        label=row["workload"]
    )

plt.title("Roofline Performance Model")
plt.xlabel("Arithmetic Intensity (FLOP/byte)")
plt.ylabel("Performance (GFLOP/s)")

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    plots_dir / "task5_roofline.png",
    dpi=300
)

plt.close()

print("All Task 5 results saved successfully.")