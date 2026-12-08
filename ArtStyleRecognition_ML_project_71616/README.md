# Lightweight AI-Based Art Style Recognition

## Karina Romanova 71616

## Project Description

This project uses Convolutional Neural Networks to classify artworks into 10 artistic styles from the ArtBench-10 dataset.

The project includes:
- CNN baseline model
- Global unstructured pruning
- Knowledge Distillation
- Model performance comparison

## Dataset

ArtBench-10:
- 50,000 training images
- 10,000 test images
- 10 artistic styles

The dataset is downloaded automatically when running the project.

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

## Running the Project

Train the baseline model:

```bash
python -m src.train
```

Evaluate the baseline:

```bash
python -m src.evaluate
```

Run pruning:

```bash
python -m src.pruning
```

Run Knowledge Distillation:

```bash
python -m src.distillation
```

Compare the models:

```bash
python -m src.compare
```

## Results

The project compares model accuracy, number of parameters, file size, and inference latency.

Detailed results and plots are available in the `results` folder.

## Technologies

- Python
- PyTorch
- torchvision
- NumPy
- pandas
- Matplotlib