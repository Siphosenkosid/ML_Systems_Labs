from pathlib import Path
import platform
import torch
import random
import numpy as np

# Set random seed
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Results directory
results_dir = Path(__file__).resolve().parents[1] / "results"
results_dir.mkdir(parents=True, exist_ok=True)

# Benchmark protocol
protocol = f"""
LAB 09 - TASK 1: BENCHMARK PROTOCOL
--------------------------------------------------

1. OBJECTIVE
Measure the inference performance of a CNN model
using the Fashion-MNIST dataset.

2. WORKLOAD
Dataset: Fashion-MNIST
Model: Convolutional Neural Network (CNN)
Operation: Single-sample inference
Batch size: 1
Input shape: (1, 1, 28, 28)
Data type: Float32

3. SYSTEM CONFIGURATION
Operating system: {platform.system()}
Processor: {platform.processor()}
Python version: {platform.python_version()}
PyTorch version: {torch.__version__}
Device: CPU
CPU threads: {torch.get_num_threads()}

4. BENCHMARK SETTINGS
Random seed: {SEED}
Warm-up iterations: 10
Measurement repetitions: 100

5. PERFORMANCE METRICS
- Median latency (p50)
- 95th percentile latency (p95)
- 99th percentile latency (p99)
- Throughput (samples per second)

6. CONTROLLED CONDITIONS
- Close unnecessary background applications.
- Keep the laptop connected to a power supply.
- Use the same model and input data.
- Keep CPU thread count consistent.
- Use evaluation mode.
- Disable gradient calculations during inference.

7. MEASUREMENT PROCEDURE
- Initialize the model and input.
- Record the first inference separately.
- Perform 10 warm-up iterations.
- Measure 100 inference repetitions.
- Calculate latency percentiles and throughput.
- Save results and generate plots.

8. LIMITATIONS
Performance may be affected by CPU temperature,
background processes, operating system scheduling
and hardware limitations.

9. REPRODUCIBILITY
Use the same random seed, model configuration,
software environment and measurement procedure
for comparable experiments.
"""

# Save protocol
output_file = results_dir / "task1_benchmark_protocol.txt"

output_file.write_text(protocol, encoding="utf-8")

print(protocol)
print(f"Protocol saved to: {output_file}")