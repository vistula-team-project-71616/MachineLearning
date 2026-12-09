# Lightweight AI-Based Art Style Recognition
## Karina Romanova 71616
## Group 2

## 1. Introduction

The goal of this project is to develop a CNN model that recognizes artistic styles in images using the ArtBench-10 dataset.

## 2. Dataset

- Dataset: ArtBench-10
- Training images: 50,000
- Test images: 10,000
- Number of classes: 10
- Image size: 64 × 64 pixels

## 3. Baseline Model

A CNN with three convolutional layers was trained for 5 epochs using Adam optimizer.

- Accuracy: 39.99%
- Parameters: 2,193,226
- Model size: 8.37 MB
- Latency: 2.12 ms

## 4. Model Pruning

Global unstructured pruning was applied with a target sparsity of 50%.

- Accuracy: 40.05%
- Sparsity: 49.99%
- Model size: 8.37 MB
- Latency: 3.10 ms

Pruning reduced the number of non-zero weights but did not reduce the dense model size or improve inference speed.

## 5. Knowledge Distillation

A smaller Student CNN was trained using the baseline model as Teacher.

- Student accuracy: 38.99%
- Parameters: 549,290
- Model size: 2.10 MB
- Latency: 0.84 ms

## 6. Model Comparison

| Model | Accuracy | Parameters | Size (MB) | Latency (ms) |
|---|---:|---:|---:|---:|
| Teacher CNN | 39.99% | 2,193,226 | 8.37 | 2.12 |
| Pruned CNN | 40.05% | 2,193,226 | 8.37 | 3.10 |
| Student CNN | 38.99% | 549,290 | 2.10 | 0.84 |

## 7. Conclusion

1. The baseline CNN achieved 39.99% accuracy on the test dataset.
2. Pruning reduced the number of non-zero weights, but did not improve model size or inference speed.
3. Knowledge Distillation produced a smaller and faster model, with a small decrease in accuracy.
4. The Student model provides a better balance between model size, speed, and accuracy for lightweight deployment.