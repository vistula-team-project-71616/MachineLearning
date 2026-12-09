# Lab 9: Benchmarking and Acceleration Concepts

## 1. Goal

The goal of this lab was to measure model performance, CPU scaling, computational efficiency, energy consumption and compare PyTorch with ONNX Runtime.

## 2. Method

The experiments were performed on:

- CPU: Intel Core i5-8250U
- Python: 3.11.8
- PyTorch: 2.3.1
- ONNX Runtime: 1.18.0
- Device: CPU
- Random seed: 42

The benchmark protocol used 10 warm-up runs and 100 repetitions for latency measurements. Unnecessary applications were closed and the laptop was connected to power.

## 3. Results

### 3.1 Single-sample latency

| Metric | Result |
|---|---:|
| Cold start | 46.817 ms |
| p50 | 0.369 ms |
| p95 | 0.616 ms |
| p99 | 0.635 ms |

The cold-start latency was much higher because the first inference includes initialization overhead.

![Latency histogram](results/latency_histogram.png)

### 3.2 Throughput

| Batch size | Throughput (images/sec) |
|---:|---:|
| 1 | 2063.56 |
| 2 | 1970.83 |
| 4 | 2763.96 |
| 8 | 4136.72 |
| 16 | 5676.58 |
| 32 | 7115.22 |
| 64 | 7579.26 |
| 128 | 7695.68 |

Throughput increased with batch size. The improvement became much smaller after batch size 32.

![Throughput](results/throughput.png)

### 3.3 CPU thread scaling

| Threads | Latency (ms) | Speedup |
|---:|---:|---:|
| 1 | 7.875 | 1.00 |
| 2 | 6.414 | 1.23 |
| 4 | 4.466 | 1.76 |
| 8 | 3.144 | 2.50 |

The maximum number of available CPU threads was 8. Performance improved with more threads, but the speedup was lower than ideal linear scaling.

![Thread scaling](results/thread_scaling.png)

### 3.4 Roofline-style experiment

| Matrix size | GFLOP/s | Memory bandwidth (GB/s) |
|---:|---:|---:|
| 128 | 65.33 | 14.25 |
| 256 | 178.96 | 19.61 |
| 512 | 260.72 | 30.31 |
| 1024 | 193.16 | 9.08 |
| 2048 | 63.70 | 10.62 |

The highest measured matrix multiplication performance was 260.72 GFLOP/s at size 512.

Matrix multiplication is mainly compute-bound because it requires many arithmetic operations. Element-wise addition is mainly memory-bound because it depends on reading and writing data.

The CPU is an Intel Core i5-8250U. Its memory bandwidth specification is up to 37.5 GB/s. The measured maximum was 30.31 GB/s.

![Compute performance](results/roofline_compute.png)

![Memory bandwidth](results/roofline_bandwidth.png)

### 3.5 Energy and carbon emissions

| Workload | Estimated CO2 emissions |
|---|---:|
| Training (1 epoch) | 0.00008651 kg |
| Inference (test dataset) | 0.00001018 kg |

Training produced higher estimated emissions than inference.

These values are estimates. CodeCarbon calculates emissions using measured or estimated energy consumption and the carbon intensity of electricity. Results depend on hardware, monitoring accuracy and measurement duration.

### 3.6 PyTorch vs ONNX Runtime

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| Median latency (ms) | 0.5753 | 0.0731 |
| Standard deviation (ms) | 0.0866 | 0.0027 |

ONNX Runtime was approximately 7.87 times faster than PyTorch in this experiment.

The difference was much larger than the measured run-to-run variation. ONNX Runtime also showed more stable latency.

## 4. Conclusions

1. Larger batches improved throughput, but the improvement became smaller after batch size 32.
2. Increasing CPU threads improved performance, but the speedup was not linear. Matrix multiplication was mainly compute-bound, while element-wise addition was mainly memory-bound.
3. ONNX Runtime achieved significantly lower inference latency than PyTorch and produced more stable measurements.

## 5. Limitations

The latency, throughput, thread scaling and runtime comparison experiments used randomly generated tensors with the Fashion-MNIST input shape. The training and inference energy experiments used the Fashion-MNIST dataset.

Energy and carbon values are estimates. Results may also vary depending on CPU load, temperature and background processes.