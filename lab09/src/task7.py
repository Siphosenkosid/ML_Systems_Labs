from pathlib import Path
import time
import random
import csv
import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
import matplotlib.pyplot as plt

from torchvision import datasets, transforms

# Benchmark configuration
SEED = 42
THREADS = 4
WARMUP = 10
REPETITIONS = 100
ROUNDS = 5

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(THREADS)
torch.set_num_interop_threads(1)

# Directories
lab_dir = Path(__file__).resolve().parents[1]
results_dir = lab_dir / "results"
plots_dir = results_dir / "plots"
models_dir = results_dir / "models"
data_dir = lab_dir.parent / "data"

plots_dir.mkdir(parents=True, exist_ok=True)
models_dir.mkdir(parents=True, exist_ok=True)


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


# Load original benchmark model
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
sample_numpy = sample.numpy()

print("\nLAB 09 - TASK 7: PYTORCH VS ONNX RUNTIME")
print("-" * 75)

print(f"PyTorch version: {torch.__version__}")
print(f"ONNX version: {onnx.__version__}")
print(f"ONNX Runtime version: {ort.__version__}")
print(f"Device: CPU")
print(f"CPU threads: {THREADS}")
print(f"Warm-up iterations: {WARMUP}")
print(f"Repetitions per round: {REPETITIONS}")
print(f"Benchmark rounds: {ROUNDS}")

# Export PyTorch model to ONNX
onnx_path = models_dir / "benchmark_cnn.onnx"

torch.onnx.export(
    model,
    sample,
    str(onnx_path),
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["output"]
)

# Validate ONNX model
onnx_model = onnx.load(str(onnx_path))
onnx.checker.check_model(onnx_model)

print("\nONNX model exported and validated.")

# Configure ONNX Runtime
session_options = ort.SessionOptions()

session_options.intra_op_num_threads = THREADS
session_options.inter_op_num_threads = 1

session_options.execution_mode = (
    ort.ExecutionMode.ORT_SEQUENTIAL
)

session_options.graph_optimization_level = (
    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
)

session = ort.InferenceSession(
    str(onnx_path),
    sess_options=session_options,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

onnx_inputs = {
    input_name: sample_numpy
}

# Check numerical equivalence
with torch.inference_mode():

    pytorch_output = model(sample).numpy()

onnx_output = session.run(
    None,
    onnx_inputs
)[0]

max_difference = np.max(
    np.abs(pytorch_output - onnx_output)
)

outputs_match = np.allclose(
    pytorch_output,
    onnx_output,
    rtol=1e-4,
    atol=1e-5
)

print("\nOUTPUT VALIDATION")
print("-" * 75)

print(f"Maximum absolute difference: {max_difference:.10f}")
print(f"Outputs match: {outputs_match}")

print(
    f"PyTorch prediction: "
    f"{pytorch_output.argmax(axis=1)[0]}"
)

print(
    f"ONNX prediction: "
    f"{onnx_output.argmax(axis=1)[0]}"
)

if not outputs_match:

    raise RuntimeError(
        "PyTorch and ONNX outputs do not match."
    )


# Benchmark functions
def pytorch_inference():

    return model(sample)


def onnx_inference():

    return session.run(None, onnx_inputs)


def benchmark(operation):

    # Warm-up
    for _ in range(WARMUP):

        operation()

    times = []

    # Timed inference
    for _ in range(REPETITIONS):

        start = time.perf_counter()

        operation()

        end = time.perf_counter()

        times.append((end - start) * 1000)

    return np.array(times)


# Store results
pytorch_rounds = []
onnx_rounds = []

pytorch_latencies = []
onnx_latencies = []

round_results = []
raw_results = []

print("\nBENCHMARK RESULTS")
print("-" * 75)

print(
    f"{'Round':<10}"
    f"{'PyTorch (ms)':<20}"
    f"{'ONNX (ms)':<20}"
    f"{'ONNX speedup':<15}"
)

with torch.inference_mode():

    for round_number in range(1, ROUNDS + 1):

        # Alternate order to reduce ordering bias
        if round_number % 2 == 1:

            pt_times = benchmark(pytorch_inference)
            ort_times = benchmark(onnx_inference)

            order = "PyTorch first"

        else:

            ort_times = benchmark(onnx_inference)
            pt_times = benchmark(pytorch_inference)

            order = "ONNX first"

        pt_mean = np.mean(pt_times)
        ort_mean = np.mean(ort_times)

        pytorch_rounds.append(pt_mean)
        onnx_rounds.append(ort_mean)

        pytorch_latencies.extend(pt_times)
        onnx_latencies.extend(ort_times)

        speedup = pt_mean / ort_mean

        round_results.append({
            "round": round_number,
            "execution_order": order,
            "pytorch_mean_ms": pt_mean,
            "onnx_mean_ms": ort_mean,
            "onnx_speedup": speedup
        })

        for framework, times in [
            ("PyTorch", pt_times),
            ("ONNX Runtime", ort_times)
        ]:

            for index, latency in enumerate(times, 1):

                raw_results.append({
                    "framework": framework,
                    "round": round_number,
                    "iteration": index,
                    "latency_ms": latency
                })

        print(
            f"{round_number:<10}"
            f"{pt_mean:<20.4f}"
            f"{ort_mean:<20.4f}"
            f"{speedup:<15.2f}"
        )


# Calculate summary statistics
def calculate_statistics(rounds, latencies):

    return {
        "mean_ms": np.mean(rounds),
        "round_std_ms": np.std(rounds, ddof=1),
        "p50_ms": np.percentile(latencies, 50),
        "p95_ms": np.percentile(latencies, 95),
        "p99_ms": np.percentile(latencies, 99),
        "throughput": 1000 / np.mean(latencies)
    }


pt_stats = calculate_statistics(
    pytorch_rounds,
    pytorch_latencies
)

ort_stats = calculate_statistics(
    onnx_rounds,
    onnx_latencies
)

overall_speedup = (
    pt_stats["mean_ms"] /
    ort_stats["mean_ms"]
)

latency_reduction = (
    1 - ort_stats["mean_ms"] /
    pt_stats["mean_ms"]
) * 100

# Paired run-to-run comparison
differences = (
    np.array(pytorch_rounds) -
    np.array(onnx_rounds)
)

mean_difference = np.mean(differences)

difference_std = np.std(
    differences,
    ddof=1
)

# 95% paired t-confidence interval
# t critical value for 4 degrees of freedom
t_critical = 2.776445

margin = (
    t_critical *
    difference_std /
    np.sqrt(ROUNDS)
)

ci_lower = mean_difference - margin
ci_upper = mean_difference + margin

# Compare difference with observed variation
if abs(mean_difference) > difference_std:

    variation_result = (
        "Mean difference exceeds the observed "
        "standard deviation of paired differences."
    )

else:

    variation_result = (
        "Mean difference does not exceed the observed "
        "standard deviation of paired differences."
    )

# Statistical interpretation
if ci_lower > 0:

    conclusion = (
        "ONNX Runtime was faster in this experiment. "
        "The approximate 95% paired confidence "
        "interval excludes zero."
    )

elif ci_upper < 0:

    conclusion = (
        "PyTorch was faster in this experiment. "
        "The approximate 95% paired confidence "
        "interval excludes zero."
    )

else:

    conclusion = (
        "The confidence interval includes zero. "
        "There is insufficient evidence to establish "
        "a consistent performance advantage."
    )


# Final report
report = f"""
LAB 09 - TASK 7: PYTORCH VS ONNX RUNTIME
--------------------------------------------------

CONFIGURATION
Device: CPU
Threads: {THREADS}
Batch size: 1
Warm-up: {WARMUP}
Repetitions per round: {REPETITIONS}
Benchmark rounds: {ROUNDS}
Random seed: {SEED}

OUTPUT VALIDATION
Outputs match: {outputs_match}
Maximum absolute difference: {max_difference:.10f}

PYTORCH RESULTS
Mean latency: {pt_stats['mean_ms']:.4f} ms
Run-to-run standard deviation: {pt_stats['round_std_ms']:.4f} ms
P50: {pt_stats['p50_ms']:.4f} ms
P95: {pt_stats['p95_ms']:.4f} ms
P99: {pt_stats['p99_ms']:.4f} ms
Throughput: {pt_stats['throughput']:.2f} samples/sec

ONNX RUNTIME RESULTS
Mean latency: {ort_stats['mean_ms']:.4f} ms
Run-to-run standard deviation: {ort_stats['round_std_ms']:.4f} ms
P50: {ort_stats['p50_ms']:.4f} ms
P95: {ort_stats['p95_ms']:.4f} ms
P99: {ort_stats['p99_ms']:.4f} ms
Throughput: {ort_stats['throughput']:.2f} samples/sec

PERFORMANCE COMPARISON
ONNX speedup: {overall_speedup:.2f}x
ONNX latency reduction: {latency_reduction:.2f}%

PAIRED RUN-TO-RUN ANALYSIS
Mean latency difference: {mean_difference:.6f} ms
Standard deviation of differences: {difference_std:.6f} ms
Approximate 95% confidence interval:
[{ci_lower:.6f}, {ci_upper:.6f}] ms

{variation_result}

CONCLUSION
{conclusion}

LIMITATIONS
- Only five paired benchmark rounds were performed.
- All measurements were collected in one process.
- Successive rounds may not be fully independent.
- Confidence intervals assume approximately
  independent and normally distributed differences.
- CPU temperature and frequency may vary.
- Model loading and ONNX export are excluded.
- Input preprocessing is excluded.
- Results apply to this model and hardware.
"""

print(report)

# Save text report
(results_dir / "task7_results.txt").write_text(
    report,
    encoding="utf-8"
)

# Save CSV helper
def save_csv(filename, rows):

    with open(
        results_dir / filename,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv(
    "task7_rounds.csv",
    round_results
)

save_csv(
    "task7_latencies.csv",
    raw_results
)

save_csv(
    "task7_comparison.csv",
    [
        {"framework": "PyTorch", **pt_stats},
        {"framework": "ONNX Runtime", **ort_stats}
    ]
)

# Plot 1: Mean latency and run-to-run variation
plt.figure(figsize=(8, 6))

plt.bar(
    ["PyTorch", "ONNX Runtime"],
    [pt_stats["mean_ms"], ort_stats["mean_ms"]],
    yerr=[
        pt_stats["round_std_ms"],
        ort_stats["round_std_ms"]
    ],
    capsize=8,
    color=["steelblue", "orange"]
)

plt.title("PyTorch vs ONNX Runtime Mean Latency")
plt.ylabel("Latency (ms)")
plt.tight_layout()

plt.savefig(
    plots_dir / "task7_latency_comparison.png",
    dpi=300
)

plt.close()

# Plot 2: Run-to-run variation
plt.figure(figsize=(10, 6))

round_numbers = range(1, ROUNDS + 1)

plt.plot(
    round_numbers,
    pytorch_rounds,
    marker="o",
    label="PyTorch"
)

plt.plot(
    round_numbers,
    onnx_rounds,
    marker="s",
    label="ONNX Runtime"
)

plt.title("Run-to-Run Latency Variation")
plt.xlabel("Benchmark round")
plt.ylabel("Mean latency (ms)")
plt.xticks(list(round_numbers))
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    plots_dir / "task7_run_variation.png",
    dpi=300
)

plt.close()

# Plot 3: Throughput comparison
plt.figure(figsize=(8, 6))

plt.bar(
    ["PyTorch", "ONNX Runtime"],
    [
        pt_stats["throughput"],
        ort_stats["throughput"]
    ],
    color=["steelblue", "orange"]
)

plt.title("PyTorch vs ONNX Runtime Throughput")
plt.ylabel("Samples per second")
plt.tight_layout()

plt.savefig(
    plots_dir / "task7_throughput.png",
    dpi=300
)

plt.close()

print("All Task 7 results saved successfully.")