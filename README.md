# MLP vs CNN Image Classification

A PyTorch comparison of a multi-layer perceptron (MLP) and a convolutional neural network (CNN) on MNIST and CIFAR-10, including a test with both models held to the same parameter budget.

## What this project shows

- On simple greyscale digits (MNIST) the two models are nearly equal.
- On colour photographs (CIFAR-10) the CNN is about 21 points more accurate.
- The CNN keeps that lead even when both models have about 500,000 parameters, so the gain comes from the architecture and not from model size.

## Data

| Dataset | Images | Type | Classes |
| --- | --- | --- | --- |
| MNIST | 60,000 train, 10,000 test | Greyscale digits | 10 |
| CIFAR-10 | 50,000 train, 10,000 test | Colour photographs | 10 |

All images are resized to 32×32 and normalised with the mean and standard deviation computed from each training set. Training data is split 80/20 into training and validation sets. Both datasets download automatically through `torchvision`.

## Models

**MLP:** four hidden layers (512, 256, 128, 64) with ReLU and dropout of 0.3. It has 697,930 parameters on MNIST and 1,746,506 on CIFAR-10, because the input layer grows with the number of colour channels.

**CNN:** three convolutional blocks (32, 64 and 128 filters), each followed by max pooling, then a two-layer fully connected head.

Both are trained with Adam and a batch size of 128, with a fixed random seed (42) for reproducibility.

## Results

### Part A: same architectures on both datasets

| Dataset | MLP test accuracy | CNN test accuracy | CNN lead |
| --- | --- | --- | --- |
| MNIST | 98.34% | 99.31% | +0.97 |
| CIFAR-10 | 53.18% | 74.33% | +21.15 |

### Part B: equal parameter budget on CIFAR-10

| Model | Parameters | Test accuracy | Seconds per epoch |
| --- | --- | --- | --- |
| MLP | 509,258 | 53.86% | 22.95 |
| CNN | 505,058 | 75.14% | 27.67 |

The MLP spends about 77% of its parameters on the first layer alone, because it treats every pixel as an unrelated input. The CNN's convolutional layers use about 18% of its parameters and reuse the same filters across the whole image, which is why it learns far more from the same budget. The CNN takes about 20% longer per epoch.

## How to run

1. Install the requirements:
   ```
   pip install torch torchvision numpy matplotlib jupyter
   ```
2. Open the notebook and run all cells:
   ```
   jupyter notebook mlp_vs_cnn.ipynb
   ```

The datasets download on first run. A GPU is recommended; the notebook uses one automatically if available.

## Author

Mzwandile Fuku, University of Cape Town, 2026.
