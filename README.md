# Fashion Image Classification Using PyTorch

## Project Overview

This project focuses on classifying clothing images using deep learning with **PyTorch**. It uses the FashionMNIST dataset to train and evaluate two neural network architectures:

- **Multi-Layer Perceptron (MLP)**
- **Convolutional Neural Network (CNN)**

The main objective is to understand how neural networks learn image features and compare the performance of a traditional MLP with a CNN for image classification.

## Dataset

This project uses the [FashionMNIST dataset](https://github.com/zalandoresearch/fashion-mnist).

- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Image channels: 1 (grayscale)
- Number of classes: 10

### FashionMNIST Classes

1. T-shirt/top
2. Trouser
3. Pullover
4. Dress
5. Coat
6. Sandal
7. Shirt
8. Sneaker
9. Bag
10. Ankle boot

## Models

### 1. Multi-Layer Perceptron (MLP)

The baseline MLP model uses fully connected layers to classify flattened image pixels.

Architecture:

- Flatten layer
- Linear layer (784 → 256)
- ReLU activation
- Linear output layer (256 → 10)

### 2. Convolutional Neural Network (CNN)

The CNN model uses convolutional and pooling layers to extract spatial features from images.

Architecture:

- Convolutional layer (1 → 16 channels)
- ReLU activation
- Max pooling
- Convolutional layer (16 → 32 channels)
- ReLU activation
- Max pooling
- Flatten layer
- Fully connected layer (1568 → 128)
- ReLU activation
- Output layer (128 → 10)

## Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Loss function | CrossEntropyLoss |
| Optimizer | SGD |
| Learning rate | 0.001 |
| Batch size | 128 |
| CNN training epochs | 15 |
| Device | CPU/GPU depending on availability |

## Results

| Model | Training Epochs | Test Accuracy |
|---|---:|---:|
| MLP | 5 | 64.93% |
| CNN | 15 | 75.02% |

**Observation:** The CNN achieved higher test accuracy. Its convolutional layers help learn spatial patterns and visual features from images, making CNNs suitable for image classification tasks.

Note: These results were obtained using different training durations, so this is an initial comparison rather than a controlled model comparison.

## Project Structure

```text
Fashion_Image_Classification/
│
├── datasets/
│
├── models/
│   └── fashion_cnn.pth
│
├── notebooks/
│   └── fashion_image_classification.ipynb
│
└── README.md
```

## Key Concepts Learned

- PyTorch tensors and datasets
- DataLoader and batch processing
- Neural network implementation using `nn.Module`
- Forward propagation and backpropagation
- Loss functions and optimizers
- Model training and evaluation
- MLP vs. CNN
- Convolution and max pooling
- Saving model weights using `state_dict()`
- Evaluating classification accuracy

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Jupyter Notebook

## Future Improvements

- Train the CNN for more epochs.
- Experiment with different learning rates and optimizers.
- Improve model accuracy through hyperparameter tuning.
- Evaluate the model using a confusion matrix and classification report.
- Compare MLP and CNN under the same training conditions.
- Experiment with data augmentation and regularization.

