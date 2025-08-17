# Deep Learning Explorations: Classification and Regression with Keras

As a data scientist passionate about deep learning, I developed this project to demonstrate my expertise in leveraging Keras and TensorFlow for building neural networks. This notebook explores image classification on the Fashion MNIST dataset and regression on California housing prices, while incorporating hardware acceleration with GPU testing and mixed precision training. These implementations highlight my ability to experiment with model architectures, optimize for performance, and integrate tools like scikit-learn for hyperparameter tuning—skills I've applied in real-world AI projects to enhance model efficiency and scalability.

## Problem Statement and Goal of Project

This project addresses two fundamental machine learning challenges:
- **Classification**: Categorize 28x28 grayscale images of fashion items into 10 distinct classes using the Fashion MNIST dataset.
- **Regression**: Predict median house values based on socioeconomic and geographic features from the California housing dataset.

The overarching goal is to implement, train, and evaluate neural network models for these tasks, emphasizing practical workflows in Keras. By incorporating GPU acceleration and hyperparameter optimization, the project showcases my hands-on experience in creating efficient, scalable AI solutions that balance exploration with performance.

## Solution Approach

### Classification (Fashion MNIST)
- **Data Preparation**: Loaded the dataset and normalized pixel values to the [0, 1] range by dividing by 255.0.
- **Model Architecture**: Built a Sequential neural network with:
  - Flatten input layer.
  - Two Dense layers (100 and 75 neurons, ReLU activation).
  - Output Dense layer (10 neurons, softmax activation).
- **Compilation and Training**: Used sparse categorical cross-entropy loss, SGD optimizer, and accuracy metric. Trained for 50 epochs with a 15% validation split to monitor overfitting.

### Regression (California Housing)
- **Data Preparation**: Fetched the dataset, split into train/validation/test sets, and applied StandardScaler for feature normalization.
- **Model Architectures**: Experimented with Sequential models and Functional API, including wide-and-deep networks with auxiliary outputs for multi-task learning.
- **Compilation and Training**: Employed mean squared error loss, Adam optimizer, and mean absolute error metric. Integrated callbacks like EarlyStopping (patience=5, restore best weights) and TensorBoard for logging.
- **Hyperparameter Tuning**: Wrapped Keras models in scikeras for GridSearchCV, tuning parameters such as number of layers, neurons per layer, activation functions, learning rates, batch sizes, and epochs.

### Performance Optimization
- Verified TensorFlow version and GPU availability.
- Enabled mixed precision training (`mixed_float16` policy) for faster computations.
- Performed a GPU test with matrix multiplication to confirm hardware acceleration.

This approach reflects a structured methodology, focusing on iterative experimentation to build robust models.

## Technologies & Libraries

- **Python 3.9.21**: Core programming language.
- **TensorFlow 2.10.0 (with Keras)**: For building and training neural networks.
- **Scikit-learn**: Dataset loading, data splitting, scaling, and GridSearchCV for hyperparameter tuning.
- **Matplotlib & NumPy**: Visualization and numerical operations.
- **TensorFlow mixed_precision**: Optimized training on GPU hardware.

## Description about Dataset

- **Fashion MNIST**: A benchmark dataset with 60,000 training images and 10,000 test images, each 28x28 pixels in grayscale. Labels are integers (0-9) representing categories like T-shirt/top (0) or Ankle boot (9). Data was normalized to facilitate model convergence.
- **California Housing**: Contains 20,640 samples with 8 numerical features (e.g., median income, housing median age, average rooms) and a target variable (median house value). The dataset was split into training, validation, and test sets for evaluation.

## Installation & Execution Guide

1. **Clone the Repository**:
   ```
   git clone https://github.com/imehranasgari/deep-learning-explorations-keras.git
   cd deep-learning-explorations-keras
   ```

2. **Install Dependencies** (in a virtual environment recommended):
   ```
   pip install tensorflow==2.10.0 scikit-learn matplotlib numpy scikeras
   ```
   *Note*: For GPU acceleration, install compatible NVIDIA drivers and CUDA toolkit (e.g., CUDA 11.x for TensorFlow 2.10.0).

3. **Run the Notebook**:
   ```
   jupyter notebook Ch01.ipynb
   ```
   Execute cells sequentially. The GridSearchCV process is computationally intensive and may have been interrupted (e.g., via KeyboardInterrupt) in the provided notebook—rerun as needed.

## Key Results / Performance

- **GPU Verification & Optimization**:
  - TensorFlow 2.10.0 detected an NVIDIA GeForce RTX 3070 Ti Laptop GPU (compute capability 8.6).
  - Mixed precision training enabled successfully.
  - Matrix multiplication test confirmed operations on GPU.

- **Classification Results**:
  - Training Accuracy: ~92.6% (after 50 epochs).
  - Validation Accuracy: ~87.7%.
  - Steady loss reduction, demonstrating effective learning.

- **Regression Results**:
  - Baseline models: Validation MAE ~0.41.
  - Wide-and-deep with auxiliary outputs: Primary MAE ~0.42, Auxiliary MAE ~0.46 (after limited epochs).
  - GridSearchCV explored optimal configurations but was interrupted; results highlight tuning potential.

These metrics, while not state-of-the-art, intentionally prioritize technique demonstration over perfection, underscoring my focus on learning and practical application.

## Screenshots / Sample Outputs

- **TensorFlow and GPU Confirmation**:
  ```
  TensorFlow version: 2.10.0
  GPU Available: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
  INFO:tensorflow:Mixed precision compatibility check (mixed_float16): OK
  Your GPU will likely run quickly with dtype policy mixed_float16 as it has compute capability of at least 7.0. Your GPU: NVIDIA GeForce RTX 3070 Ti Laptop GPU, compute capability 8.6
  Calculation done on GPU ✅
  ```

- **Sample Fashion MNIST Image** :

- TensorFlow and GPU confirmation:
  ```
  TensorFlow version: 2.10.0
  GPU Available: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
  INFO:tensorflow:Mixed precision compatibility check (mixed_float16): OK
  Your GPU will likely run quickly with dtype policy mixed_float16 as it has compute capability of at least 7.0. Your GPU: NVIDIA GeForce RTX 3070 Ti Laptop GPU, compute capability 8.6
  Calculation done on GPU ✅
  ```

**Fashion MNIST Sample:**
*(class 9: Ankle boot)*
![Sample Fashion MNIST Image](docs/fashion_sample.png)

**GPU Confirmation Output:**
![GPU Check](docs/gpu_check.png)

---

## 8. Additional Learnings / Reflections

This project was designed to:

* Demonstrate **modeling skills** in both classification and regression with Keras.
* Showcase **hardware acceleration** (GPU + mixed precision).
* Illustrate **hyperparameter tuning** workflows with scikit-learn.
* Present **realistic exploration**, where not all experiments aim for maximum accuracy but for deeper understanding of methods and optimizations.

---

## 👤 Author

**Mehran Asgari**
📧 [imehranasgari@gmail.com](mailto:imehranasgari@gmail.com)
💻 [GitHub Profile](https://github.com/imehranasgari)

---

## 📄 License

This project is licensed under the Apache 2.0 License – see the `LICENSE` file for details.

---

💡 *Some interactive outputs (e.g., plots, widgets) may not display correctly on GitHub. If so, please view this notebook via [nbviewer.org](https://nbviewer.org) for full rendering.*

---


