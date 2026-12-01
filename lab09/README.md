# Lab 09 – Benchmarking and Acceleration Concepts

## Overview

In this lab, I explored how machine learning performance can be measured and improved. I investigated inference latency, batch size, CPU thread scaling, computational performance, memory bandwidth, energy consumption and framework optimisation.

All experiments were performed using PyTorch and a CNN with the Fashion-MNIST dataset.

## Environment

- Operating system: Windows
- Processor: Intel Core i7-8650U
- Physical cores: 4
- Logical processors: 8
- Python: 3.11.8
- PyTorch: 2.3.1+cpu
- ONNX: 1.16.1
- ONNX Runtime: 1.18.0
- CodeCarbon: 2.4.2
- Device: CPU

## Task 1 – Benchmark Protocol

I created a benchmark protocol before performing the experiments to ensure consistent and reproducible measurements.

The protocol included:

- Random seed: 42
- Warm-up iterations: 10
- Repetitions: 100
- Default CPU threads: 4
- Single-sample inference
- Latency and throughput measurements
- CPU execution with Float32 precision

Warm-up iterations were used to reduce the influence of initialisation overhead.

## Task 2 – Single-Sample Latency

I measured the inference latency of the CNN using one Fashion-MNIST image.

| Metric | Result |
|---|---:|
| Cold-start latency | 388.0724 ms |
| Mean latency | 0.3901 ms |
| Standard deviation | 0.0254 ms |
| P50 | 0.3871 ms |
| P95 | 0.4195 ms |
| P99 | 0.4950 ms |
| Throughput | 2563.68 samples/sec |

The first inference was significantly slower than the warmed-up measurements. This demonstrates the importance of warm-up iterations when benchmarking machine learning models.

## Task 3 – Throughput Scaling

I tested different batch sizes to investigate their effect on inference throughput.

| Batch size | Latency (ms) | Samples/sec |
|---:|---:|---:|
| 1 | 0.5006 | 1997.50 |
| 2 | 1.0758 | 1859.10 |
| 4 | 1.3615 | 2938.04 |
| 8 | 1.5332 | 5218.00 |
| 16 | 2.7020 | 5921.58 |
| 32 | 5.3732 | 5955.49 |
| 64 | 8.7893 | 7281.54 |
| 128 | 15.5768 | 8217.37 |

Batch size 128 achieved the highest throughput, with a speedup of 4.11× compared with batch size 1.

Throughput temporarily stopped improving significantly between batch sizes 16 and 32. However, it increased again at larger batch sizes, meaning that a sustained plateau was not established.

## Task 4 – CPU Thread Scaling

I investigated how the number of CPU threads affects single-sample inference performance.

| Threads | Latency (ms) | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 0.3970 | 1.00× | 100% |
| 2 | 0.3616 | 1.10× | 54.90% |
| 4 | 0.4833 | 0.82× | 20.53% |
| 8 | 0.5092 | 0.78× | 9.74% |

Two threads achieved the best measured performance. Increasing the thread count further reduced performance, possibly because of thread management overhead and the small workload.

This experiment showed that using more CPU threads does not always improve performance.

## Task 5 – Roofline Experiment

I measured matrix multiplication performance and element-wise addition bandwidth to investigate compute-bound and memory-bound workloads.

### Hardware Reference

- Estimated base-clock compute peak: 243.20 GFLOP/s
- Published maximum memory bandwidth: 37.50 GB/s
- Ridge point: 6.49 FLOP/byte

### Matrix Multiplication Results

| Matrix size | GFLOP/s | Arithmetic intensity | Predicted classification |
|---:|---:|---:|---|
| 128 | 70.23 | 21.33 | Compute-bound |
| 256 | 106.22 | 42.67 | Compute-bound |
| 512 | 181.48 | 85.33 | Compute-bound |
| 1024 | 171.34 | 170.67 | Compute-bound |
| 2048 | 199.97 | 341.33 | Compute-bound |

The highest performance was 199.97 GFLOP/s, representing 82.23% of the estimated base-clock reference.

### Element-wise Addition

- Vector size: 10,000,000
- Execution time: 7.2196 ms
- Achieved bandwidth: 16.62 GB/s
- Arithmetic intensity: 0.0833 FLOP/byte
- Predicted classification: Memory-bound

Matrix multiplication has higher arithmetic intensity because data can be reused. Element-wise addition requires relatively more data movement than computation.

The classifications are theoretical roofline predictions. The compute peak is calculated rather than directly published, and actual memory bandwidth depends on the installed RAM configuration.

Hardware source: [Intel Core i7-8650U specifications](https://www.intel.com/content/www/us/en/products/sku/124968/intel-core-i78650u-processor-8m-cache-up-to-4-20-ghz/specifications.html).

## Task 6 – Energy and Carbon Emissions

I used CodeCarbon to estimate energy consumption and carbon emissions during training and inference.

| Metric | Training | Inference |
|---|---:|---:|
| Samples processed | 60000 | 100 |
| Duration (seconds) | 37.1582 | 0.062513 |
| Energy (kWh) | 0.0001387970 | 0.0000002344 |
| Emissions (kg CO2e) | 0.0000878901 | 0.0000001484 |

The CNN achieved a training accuracy of 81.22% and a loss of 0.5231 after one epoch.

Training consumed approximately 592.21 times more total energy than inference. However, the workloads processed different numbers of samples and used different batch sizes.

CodeCarbon estimates energy consumption using hardware information and regional carbon intensity. The measurements are not exact electricity readings, and the short inference duration limits their reliability.

## Task 7 – PyTorch vs ONNX Runtime

I exported the original CNN to ONNX and compared its inference performance with PyTorch using the same input, model weights and benchmark settings.

Five paired benchmark rounds were performed, with 100 measured inferences per framework in each round.

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| Mean latency (ms) | 0.5425 | 0.0857 |
| Run-to-run standard deviation (ms) | 0.0596 | 0.0096 |
| P50 (ms) | 0.5163 | 0.0878 |
| P95 (ms) | 0.7050 | 0.1014 |
| P99 (ms) | 1.2714 | 0.1875 |
| Throughput (samples/sec) | 1843.48 | 11673.24 |

ONNX Runtime achieved a speedup of 6.33× and reduced mean inference latency by 84.21%.

Both frameworks produced matching outputs, with a maximum absolute difference of 0.0000000447.

The mean paired latency difference was 0.456785 ms, which exceeded the observed standard deviation of 0.067437 ms.

The approximate 95% confidence interval was [0.373051, 0.540519] ms. Since the interval excludes zero, the results support a performance advantage for ONNX Runtime in this experiment.

However, only five rounds were performed within the same process, limiting the generalisability of the findings.

## Project Structure

```
lab09/
├── src/
│   ├── task1.py
│   ├── task2.py
│   ├── task3.py
│   ├── task4.py
│   ├── task5.py
│   ├── task6.py
│   └── task7.py
├── results/
│   ├── models/
│   ├── plots/
│   ├── CSV results
│   └── Text reports
└── README.md
```

## Conclusion

This lab helped me understand how hardware resources, batch size, memory bandwidth and software frameworks affect machine learning performance.

I learned that increasing computational resources does not always improve performance and that benchmarking requires consistent measurement conditions.

ONNX Runtime provided the largest inference performance improvement in this experiment. I also learned the importance of warm-up iterations, statistical variation and the limitations of energy estimation tools.