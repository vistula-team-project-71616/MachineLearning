@'
# Benchmark Protocol

## Workload
Single-sample inference using Fashion-MNIST CNN.

## Environment
- Python 3.11.8
- PyTorch 2.3.1
- ONNX Runtime 1.18.0
- Device: CPU

## Measurement Settings
- Random seed: 42
- Warm-up runs: 10
- Repetitions: 100
- Latency metrics: p50, p95, p99
- Throughput batch sizes: 1, 2, 4, 8, 16, 32, 64, 128
- CPU threads: 1, 2, 4, 8, maximum

## Controlled Conditions
- Laptop connected to power.
- Close unnecessary applications.
- Use the same input data for both runtimes.
- Use the same model and batch sizes.
- Record cold-start latency separately.
- Report median and percentile measurements.

## Energy and Carbon
Measure one training run and one inference run using CodeCarbon.
Results are estimates and depend on hardware and measurement conditions.
'@ | Set-Content benchmark_protocol.md