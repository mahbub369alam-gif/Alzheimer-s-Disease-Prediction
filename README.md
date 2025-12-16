# Alzheimer's Disease Prediction using Deep Learning

A deep learning model for predicting Alzheimer's disease stages from brain MRI images using transfer learning with VGG16, ResNet50, and MobileNetV2 architectures.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Training](#training)
- [Results](#results)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Configuration](#configuration)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)
- [Contact](#contact)

<a id="overview"></a>
## 🎯 Overview

This project implements a multi-class classification model to predict Alzheimer's disease stages from brain MRI images. The model classifies images into four categories:

- **NonDemented**: No signs of dementia
- **VeryMildDemented**: Very mild cognitive impairment
- **MildDemented**: Mild dementia
- **ModerateDemented**: Moderate dementia

The final model uses VGG16 transfer learning and achieves **93.09% test accuracy**.

<a id="features"></a>
## ✨ Features

- Transfer learning with pre-trained models (VGG16, ResNet50, MobileNetV2)
- Image preprocessing and normalization
- Stratified train/validation/test split
- Model evaluation and prediction pipeline
- Support for single image inference

<a id="dataset"></a>
## 📊 Dataset

The dataset contains brain MRI images organized into four classes. The images are preprocessed to 160x160 pixels and normalized to [0, 1] range.

### Download Dataset

The training dataset is available on Google Drive. Please download it using the following link:

**Dataset Link**: [Download Training Images](https://drive.google.com/drive/folders/12SQgdPzJJsvb_NUjl0xqh-iZcPW5hYkX?usp=drive_link)

The dataset structure should be:

```
dataset/
├── train/
│   ├── MildDemented/
│   ├── ModerateDemented/
│   ├── NonDemented/
│   └── VeryMildDemented/
├── val/
│   ├── MildDemented/
│   ├── ModerateDemented/
│   ├── NonDemented/
│   └── VeryMildDemented/
└── test/
    ├── MildDemented/
    ├── ModerateDemented/
    ├── NonDemented/
    └── VeryMildDemented/
```

### Dataset Statistics

- **Total Images**: 4,141
- **Training Set**: 2,898 (70%)
- **Validation Set**: 621 (15%)
- **Test Set**: 622 (15%)
- **Image Size**: 160x160x3 (RGB)
- **Classes**: 4

<a id="model-architecture"></a>
## 🏗️ Model Architecture

### VGG16 (Final Model)

The final model uses VGG16 as the base architecture with the following configuration:

- **Base Model**: VGG16 (ImageNet weights)
- **Input Shape**: (160, 160, 3)
- **Transfer Learning**: Last 5 layers unfrozen, rest frozen
- **Top Layers**:
  - GlobalAveragePooling2D
  - Dense(256, activation='relu')
  - Dropout(0.4)
  - Dense(4, activation='softmax')
- **Optimizer**: Adam (learning rate: 1e-4)
- **Loss Function**: Categorical Crossentropy
- **Epochs**: 15
- **Batch Size**: 16

### Other Models Tested

- **MobileNetV2**: Lightweight model for faster inference
- **ResNet50**: Residual network architecture

<a id="installation"></a>
## 🚀 Installation

### Prerequisites

- Python 3.7+
- pip or conda

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/Alzheimer-s-Disease-Prediction.git
cd Alzheimer-s-Disease-Prediction
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n alzheimer-env python=3.8
conda activate alzheimer-env
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

If `requirements.txt` doesn't exist, install manually:

```bash
pip install tensorflow==2.13.0
pip install opencv-python
pip install numpy
pip install pandas
pip install matplotlib
pip install seaborn
pip install scikit-learn
pip install jupyter
```

<a id="usage"></a>
## 💻 Usage

### Loading the Pre-trained Model

```python
from tensorflow.keras.models import load_model
import numpy as np
import cv2

# Load model and class names
model = load_model("vgg16_final_model.h5")
class_names = np.load("class_names.npy")
```

### Making Predictions

```python
def predict_image(img_path, threshold=0.5):
    """
    Predict Alzheimer's class from a single image.

    Args:
        img_path: Path to the image file
        threshold: Minimum confidence threshold (default: 0.5)

    Returns:
        class_name: Predicted class or None if low-confidence
        confidence: Confidence value (0-1)
        valid_flag: True if valid MRI image, False otherwise
    """
    # Load and preprocess image
    img = cv2.imread(img_path)
    if img is None:
        return None, 0.0, False

    img = cv2.resize(img, (160, 160))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    pred = model.predict(img)[0]
    confidence = np.max(pred)
    class_name = class_names[np.argmax(pred)]

    if confidence < threshold:
        return None, confidence, False

    return class_name, confidence, True

# Example usage
img_path = "path/to/your/image.jpg"
class_name, confidence, valid = predict_image(img_path)

if valid:
    print(f"✅ Prediction: {class_name} (Confidence: {confidence*100:.2f}%)")
else:
    print(f"⚠️ Low confidence prediction: {confidence*100:.2f}%")
```

<a id="training"></a>
## 🎓 Training

### Step 1: Prepare Dataset

1. Download the dataset from the [Google Drive link](#download-dataset)
2. Extract and organize the images into `train/`, `val/`, and `test/` directories
3. Ensure each directory contains subdirectories for each class

### Step 2: Run Training Notebook

Open and run the Jupyter notebook:

```bash
jupyter notebook image_data.ipynb
```

### Step 3: Training Process

The training process includes:

1. **Data Preprocessing**:

   - Resize images to 160x160
   - Normalize pixel values to [0, 1]
   - Convert labels to categorical format

2. **Data Splitting**:

   - Train: 70%
   - Validation: 15%
   - Test: 15%
   - Stratified split to maintain class distribution

3. **Model Training**:

   - Transfer learning with frozen base layers
   - Fine-tuning of top layers
   - Early stopping and learning rate scheduling (optional)

4. **Model Evaluation**:
   - Evaluate on test set
   - Generate classification report

### Step 4: Save Model

After training, save the model:

```python
model.save("vgg16_final_model.h5")
print("✅ Model saved successfully!")
```

<a id="results"></a>
## 📈 Results

### VGG16 Model Performance

- **Test Accuracy**: 93.09%
- **Test Loss**: 0.2959
- **Validation Accuracy**: ~90% (varies by epoch)

### Training Metrics

The model shows excellent performance with:

- High training accuracy (98%+)
- Good validation accuracy (88-90%)
- Stable learning curve
- Low overfitting

<a id="project-structure"></a>
## 📁 Project Structure

```
Alzheimer-s-Disease-Prediction/
│
├── README.md                 # Project documentation
├── image_data.ipynb         # Main training notebook
├── vgg16_final_model.h5     # Trained VGG16 model
├── class_names.npy          # Class names array
│
├── requirements.txt         # Python dependencies (to be created)
│
└── dataset/                 # Dataset directory (not included)
    ├── train/
    ├── val/
    └── test/
```

<a id="requirements"></a>
## 📦 Requirements

### Core Dependencies

- **TensorFlow**: 2.13.0+ (Deep learning framework)
- **OpenCV**: 4.5+ (Image processing)
- **NumPy**: 1.21+ (Numerical operations)
- **Pandas**: 1.3+ (Data manipulation)
- **Matplotlib**: 3.4+ (Visualization)
- **Seaborn**: 0.11+ (Statistical visualization)
- **Scikit-learn**: 0.24+ (Machine learning utilities)
- **Jupyter**: 1.0+ (Notebook environment)

### System Requirements

- **RAM**: 8GB minimum (16GB recommended)
- **GPU**: Optional but recommended (CUDA-compatible GPU for faster training)
- **Storage**: ~2GB for dataset and model files

<a id="configuration"></a>
## 🔧 Configuration

### Model Parameters

You can modify these parameters in the notebook:

```python
input_shape = (160, 160, 3)  # Image dimensions
num_classes = 4              # Number of classes
epochs = 15                  # Training epochs
batch_size = 16              # Batch size
learning_rate = 1e-4         # Learning rate
dropout_rate = 0.4           # Dropout rate
```

### Data Augmentation (Optional)

To improve model generalization, you can add data augmentation:

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2
)
```

<a id="contributing"></a>
## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

<a id="license"></a>
## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

<a id="acknowledgments"></a>
## 🙏 Acknowledgments

- Dataset: Alzheimer's Disease MRI images
- Pre-trained Models: ImageNet weights from Keras Applications
- Libraries: TensorFlow, OpenCV, and the open-source community

<a id="contact"></a>
## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

**Note**: This model is for research and educational purposes only. It should not be used as a substitute for professional medical diagnosis.
