# Lab 8 – Quantization and Export

## 1. Goal

The goal of this lab was to apply different quantization methods, export a model to ONNX, and compare model variants in terms of accuracy, latency and size.

## 2. Method

The experiments were performed using the Fashion-MNIST dataset and a CNN model.

The baseline model was trained for 5 epochs using Adam optimizer with a learning rate of 0.001 and batch size of 128.

The following methods were tested:
- Manual quantization with 8-bit, 4-bit and 2-bit precision.
- Per-tensor and per-channel quantization.
- Dynamic quantization using the FBGEMM backend.
- Static quantization calibrated on 500 training images.
- ONNX export and validation with ONNX Runtime.
- Pruning and knowledge distillation.
- Combination of pruning or distillation with dynamic quantization.

## 3. Manual Quantization

One weight tensor from the trained baseline model was quantized using symmetric quantization.

| Bits | Per-tensor MSE | Per-channel MSE |
|---|---:|---:|
| 8-bit | 0.00000162 | 0.00000079 |
| 4-bit | 0.00045270 | 0.00031569 |
| 2-bit | 0.03111764 | 0.01588500 |

Per-channel quantization produced lower reconstruction error in all experiments. The error increased when the number of bits decreased.

## 4. Dynamic and Static Quantization

Dynamic quantization used the FBGEMM backend.

Static quantization used 500 training images for calibration.

Calibration data should represent the real input distribution. Otherwise, activation ranges may be estimated incorrectly, which can reduce model accuracy.

| Method | Accuracy | Latency (ms) | Size (KB) |
|---|---:|---:|---:|
| Baseline | 90.46% | 0.4451 | 811.64 |
| Dynamic quantization | 90.45% | 0.7191 | 221.39 |
| Static quantization | 90.58% | 0.5816 | 213.90 |

Both quantization methods significantly reduced model size. Static quantization achieved the highest accuracy, while dynamic quantization had higher latency than the baseline in this experiment.

## 5. ONNX Export

The baseline model was exported using `torch.onnx.export`.

The ONNX model passed the ONNX checker.

The maximum difference between PyTorch and ONNX outputs was:

`0.00000191`

This value is below the required tolerance of `1e-4`.

ONNX Runtime latency was **0.0604 ms**.

The exported ONNX model size was **810.33 KB**.

## 6. Pruning and Knowledge Distillation

Pruning removed 30% of the smallest weights globally.

Knowledge distillation used the baseline model as a teacher and a smaller CNN as a student.

| Method | Accuracy | Latency (ms) | Size (KB) |
|---|---:|---:|---:|
| Pruned | 90.41% | 0.6687 | 811.18 |
| Distilled | 88.98% | 0.4119 | 206.96 |
| Pruned + quantization | 90.48% | 0.7739 | 221.44 |
| Distilled + quantization | 88.98% | 0.7906 | 59.61 |

Pruning alone did not significantly reduce the file size because the model was saved in a dense format.

Combining distillation with quantization produced the smallest model.

## 7. Model Comparison

The following variants were compared:

| Model | Accuracy | Latency (ms) | Size (KB) |
|---|---:|---:|---:|
| Baseline | 90.46% | 0.4451 | 811.64 |
| Pruned | 90.41% | 0.6687 | 811.18 |
| Distilled | 88.98% | 0.4119 | 206.96 |
| Dynamic quantization | 90.45% | 0.7191 | 221.39 |
| Static quantization | 90.58% | 0.5816 | 213.90 |
| Pruned + quantization | 90.48% | 0.7739 | 221.44 |
| Distilled + quantization | 88.98% | 0.7906 | 59.61 |

Two plots were generated:
- `results/accuracy_latency.png`
- `results/accuracy_size.png`

## 8. Deployment Decisions

- **Cloud:** Baseline model. It provides high accuracy and has no need for aggressive compression under the assumed deployment conditions.
- **Edge:** Static quantization. It provides the highest measured accuracy with a much smaller model.
- **Mobile:** Distilled + quantized model. Its size is only 59.61 KB, making it suitable for resource-constrained devices.
- **TinyML:** Distilled + quantized model is a possible candidate because its file size is below 100 KB and its measured latency is below 10 ms. However, RAM usage was not measured, so TinyML suitability is not fully confirmed.

## 9. Conclusions

1. Quantization significantly reduced model size while keeping accuracy close to the baseline.
2. Static quantization provided the best accuracy among the tested variants.
3. Combining distillation with quantization produced the smallest model, but its accuracy was lower than the baseline.

## 10. Reproducibility

The experiments were performed using Python 3.11.8 and PyTorch 2.3.1 on CPU.

The results, trained models, ONNX export and plots are stored in the `results` directory.