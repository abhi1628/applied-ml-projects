# Plant Disease Detection using CNN

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A deep learning project that uses Convolutional Neural Networks (CNN) to detect and classify plant diseases from leaf images. The model is trained on three classes of plant diseases: Corn Common Rust, Potato Early Blight, and Tomato Bacterial Spot. The project compares multiple optimizers (Adam, RMSprop, SGD) and loss functions to find the best performing configuration.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Model Architecture](#model-architecture)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Results](#results)
7. [File Structure](#file-structure)
8. [License](#license)

---

## Project Overview

This project implements a CNN-based image classification system to identify plant diseases from leaf images. The model achieves **98.89% test accuracy** after training with various optimizer and loss function combinations.

### Key Features

- Image preprocessing and resizing (256x256)
- Data augmentation and normalization
- CNN with Batch Normalization and Dropout layers
- Comparison of 3 optimizers (Adam, RMSprop, SGD) and 2 loss functions
- Model saving in multiple formats (H5, JSON, Weights)
- Visualization of training history and predictions

---

## Dataset

The dataset consists of leaf images from three plant disease categories:

| Class | Label | Samples |
|-------|-------|---------|
| Corn Common Rust | `Corn-Common_rust` | 300 |
| Potato Early Blight | `Potato-Early_blight` | 300 |
| Tomato Bacterial Spot | `Tomato-Bacterial_spot` | 300 |
| **Total** | | **900** |

### Data Preprocessing

- Images resized to **256x256 pixels**
- Pixel values normalized to range **[0, 1]**
- Labels converted to categorical one-hot encoding
- Train-test split: **80% training, 20% testing**

---

## Model Architecture

```
Input (256, 256, 3)
    |
Conv2D (32 filters, 3x3) + ReLU + BatchNorm
    |
MaxPooling2D (3x3) + Dropout (0.25)
    |
Conv2D (64 filters, 3x3) + ReLU + BatchNorm
    |
Conv2D (64 filters, 3x3) + ReLU + BatchNorm
    |
MaxPooling2D (2x2) + Dropout (0.25)
    |
Flatten
    |
Dense (512) + ReLU + BatchNorm + Dropout (0.5)
    |
Dense (3) + Softmax
```

### Model Summary

| Layer | Output Shape | Parameters |
|-------|-------------|------------|
| conv2d | (None, 256, 256, 32) | 896 |
| batch_normalization | (None, 256, 256, 32) | 128 |
| max_pooling2d | (None, 85, 85, 32) | 0 |
| dropout | (None, 85, 85, 32) | 0 |
| conv2d_1 | (None, 85, 85, 64) | 18,496 |
| batch_normalization_1 | (None, 85, 85, 64) | 256 |
| conv2d_2 | (None, 85, 85, 64) | 36,928 |
| batch_normalization_2 | (None, 85, 85, 64) | 256 |
| max_pooling2d_1 | (None, 42, 42, 64) | 0 |
| dropout_1 | (None, 42, 42, 64) | 0 |
| flatten | (None, 112,896) | 0 |
| dense | (None, 512) | 57,803,264 |
| batch_normalization_3 | (None, 512) | 2,048 |
| dropout_2 | (None, 512) | 0 |
| dense_1 | (None, 3) | 1,539 |
| **Total Params** | | **57,863,811** |
| Trainable Params | | 57,862,467 |
| Non-trainable Params | | 1,344 |

---

## Installation

### Prerequisites

- Python 3.10 or higher
- Google Colab or local GPU (recommended)

### Required Libraries

```bash
pip install numpy pandas matplotlib opencv-python pillow scikit-learn tensorflow
```

### Dependencies

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import os
from PIL import Image
from sklearn.preprocessing import label_binarize, LabelBinarizer
from sklearn.model_selection import train_test_split
from keras.preprocessing.image import img_to_array, array_to_img
from keras.optimizers import Adam, RMSprop, SGD
from keras.models import Sequential, model_from_json
from keras.layers import Conv2D, MaxPooling2D, Activation, Flatten, Dropout, Dense, BatchNormalization
from keras.utils import to_categorical
```

---

## Usage

### 1. Dataset Preparation

Organize your dataset in the following structure:

```
Plant_images/
├── Corn-Common_rust/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── Potato-Early_blight/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── Tomato-Bacterial_spot/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

### 2. Image Loading and Preprocessing

```python
def convert_image_to_array(image_dir, target_size=(256, 256)):
    try:
        image = cv2.imread(image_dir)
        if image is not None:
            image = cv2.resize(image, target_size)
            return img_to_array(image)
        else:
            print(f"Error: Unable to read image at {image_dir}")
            return None
    except Exception as e:
        print(f"Error: {e} occurred while processing image at {image_dir}")
        return None
```

### 3. Training the Model

```python
# Data preprocessing
x_train, x_test, y_train, y_test = train_test_split(
    image_list, label_list, test_size=0.2, random_state=10
)

x_train = np.array(x_train, dtype=np.float32) / 255.0
x_test = np.array(x_test, dtype=np.float32) / 255.0
x_train = x_train.reshape(-1, 256, 256, 3)
x_test = x_test.reshape(-1, 256, 256, 3)

y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# Compile and train
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=["accuracy"])

history = model.fit(x_train, y_train,
                    validation_data=(x_test, y_test),
                    epochs=10,
                    batch_size=32,
                    verbose=1)
```

### 4. Save the Model

```python
# Save complete model
model.save("/content/drive/My Drive/plant_disease.h5")

# Save architecture as JSON
json_model = model.to_json()
with open("/content/drive/My Drive/plant_model.json", 'w') as f:
    f.write(json_model)

# Save weights only
model.save_weights("/content/drive/My Drive/plant_model_weights.h5")
```

### 5. Make Predictions

```python
y_pred = model.predict(x_test)

# Compare original vs predicted
print("Originally : ", all_labels[np.argmax(y_test[10])])
print("Predicted : ", all_labels[np.argmax(y_pred[10])])
```

---

## Results

### Optimizer Comparison

The model was trained with different optimizer and loss function combinations:

| Optimizer | Loss Function | Best Val Accuracy | Notes |
|-----------|--------------|-------------------|-------|
| Adam | Categorical Crossentropy | 32.78% | Severe overfitting |
| Adam | Mean Squared Error | 67.78% | Gradual improvement |
| RMSprop | Categorical Crossentropy | **99.44%** | Best performance |
| RMSprop | Mean Squared Error | 97.78% | Stable training |
| SGD | Categorical Crossentropy | 98.89% | Good convergence |
| SGD | Mean Squared Error | 98.89% | Consistent results |

### Best Configuration

- **Optimizer:** RMSprop with `learning_rate=0.001`
- **Loss Function:** Categorical Crossentropy
- **Test Accuracy:** **98.89%**

### Training Observations

- **Adam + Categorical Crossentropy:** Training accuracy reached 100% but validation stuck at 32.78% -- severe overfitting
- **RMSprop + Categorical Crossentropy:** Best convergence, validation accuracy reached 99.44%
- **SGD:** Stable training with consistent ~98-99% validation accuracy
- **Mean Squared Error:** Generally slower convergence but more stable in later epochs

### Sample Prediction

```
Originally :  Potato-Early_blight
Predicted :  Potato-Early_blight
```

---

## File Structure

```
project/
├── plant_disease.ipynb          # Main Colab notebook
├── plant_disease.h5             # Saved model (complete)
├── plant_model.json             # Model architecture
├── plant_model_weights.h5       # Model weights only
├── Plant_images/                # Dataset directory
│   ├── Corn-Common_rust/
│   ├── Potato-Early_blight/
│   └── Tomato-Bacterial_spot/
└── README.md                    # This file
```

---

## License

This project is licensed under the MIT License -- see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- Dataset: PlantVillage or similar plant disease image datasets
- Framework: TensorFlow/Keras
- Development Environment: Google Colab

---

**Happy Gardening with AI!** :seedling:

If you found this project helpful, please consider giving it a :star: on GitHub.
