# MNIST Handwritten Digit Recognition

A Python machine learning project that compares K-Nearest Neighbors (KNN), an Artificial Neural Network (ANN), and a Convolutional Neural Network (CNN) for classifying handwritten digits from 0 to 9. The project includes exploratory data analysis, preprocessing, model training, validation, fine-tuning, held-out test evaluation, robustness experiments, and a Tkinter desktop application.

**Best model: Optimized CNN | MNIST test accuracy: 99.29% | Correct predictions: 9,929 / 10,000**

## Dataset and experimental design

The project uses the [MNIST dataset in CSV format on Kaggle](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv). It contains 70,000 labeled grayscale images, each with a resolution of 28 × 28 pixels and one of ten digit labels (0–9).

| Dataset split | Images | Purpose |
|---|---:|---|
| Training | 54,000 | Model fitting |
| Validation | 6,000 | Model selection and optimization |
| Test | 10,000 | Held-out final evaluation |

The original 60,000 training images were split into training and validation subsets using a stratified 90/10 split with a random seed of 42. The original 10,000 test images were reserved for final evaluation. Pixel intensities were normalized to [0, 1]. KNN and ANN use flattened 784-element input vectors; CNN uses 28 × 28 × 1 inputs.

## Models

| Model | Configuration |
|---|---|
| KNN | 5 neighbors, Euclidean distance, uniform weights, brute-force search |
| ANN | Dense layers with 256 and 128 units, ReLU, dropout (0.2), 10-unit softmax output |
| CNN | 32 and 64 convolutional filters (3 × 3), max pooling, dropout, 128-unit dense layer, 10-unit softmax output |
| Optimized CNN | CNN weights fine-tuned with a lower learning rate of 0.0001 for up to five additional epochs |

Both neural networks use Adam, sparse categorical cross-entropy, a batch size of 128, and early stopping based on validation loss. Initial training uses a learning rate of 0.001, with up to 20 epochs for ANN and 15 epochs for CNN. The CNN was selected and its optimized version retained using validation accuracy and F1-score, before the final test evaluation.

## Results

### Validation performance (6,000 images)

| Model | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Errors |
|---|---:|---:|---:|---:|---:|
| KNN | 96.83 | 96.90 | 96.79 | 96.83 | 190 |
| ANN | 97.77 | 97.75 | 97.76 | 97.75 | 134 |
| CNN | 98.97 | 98.96 | 98.96 | 98.96 | 62 |
| **Optimized CNN** | **99.15** | **99.15** | **99.15** | **99.15** | **51** |

Fine-tuning increased validation accuracy by 0.1833 percentage points and reduced the number of errors from 62 to 51 (a relative reduction of 17.74%).

### Final test performance (10,000 images)

| Model | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Correct | Incorrect |
|---|---:|---:|---:|---:|---:|---:|
| KNN | 96.80 | 96.85 | 96.77 | 96.79 | 9,680 | 320 |
| ANN | 97.97 | 97.97 | 97.95 | 97.96 | 9,797 | 203 |
| CNN | 99.18 | 99.16 | 99.17 | 99.17 | 9,918 | 82 |
| **Optimized CNN** | **99.29** | **99.28** | **99.28** | **99.28** | **9,929** | **71** |

Compared with baseline CNN, the optimized model improved test accuracy by 0.11 percentage points and made 11 fewer mistakes. Compared with KNN, it reduced the number of test errors by 77.81%.

![Final model accuracy comparison](results/final_accuracy_comparison.png)

![Confusion matrices for all four models](results/final_confusion_matrices.png)

### Computational performance

| Model | Baseline training time (s) | Validation prediction time (s), 6,000 images | Test prediction time (s), 10,000 images |
|---|---:|---:|---:|
| KNN | 0.0281 | 9.1513 | 4.6285 |
| ANN | 47.6479 | 0.2985 | 0.3478 |
| CNN | 232.8464 | 0.5072 | 0.5607 |
| Optimized CNN | — | — | 0.5452 |

Times are measured elapsed times from the reported local run, not standardized benchmarks. Training time for the optimized model is not included because the corresponding measurement was not provided in the exported comparison table. KNN has a low fitting cost but a comparatively high prediction cost. ANN recorded the shortest test prediction time, while optimized CNN recorded the highest test accuracy.

### Robustness evaluation

The selected model was evaluated on the same 1,000 randomly selected test images under four conditions (seed 42). These experiments were conducted after model selection and were not used for fine-tuning.

| Condition | Accuracy (%) | Macro F1 (%) | Incorrect predictions | Accuracy drop vs. original (percentage points) |
|---|---:|---:|---:|---:|
| Original | 99.60 | 99.59 | 4 | 0.00 |
| Rotation (15°) | 98.50 | 98.51 | 15 | 1.10 |
| Gaussian noise (standard deviation 0.15 on normalized pixels) | 99.40 | 99.38 | 6 | 0.20 |
| Horizontal shift (3 pixels to the right) | 92.90 | 92.95 | 71 | 6.70 |

The model remained accurate under the tested noise and rotation settings, but horizontal displacement had a larger impact. These results describe the specific perturbations and subset used, not every possible distortion.

![Robustness evaluation](results/robustness_comparison.png)

### Personal handwriting test

Ten independently drawn digit images (one image for each class) were processed and classified using the saved optimized CNN. All ten were correctly classified, giving a sample accuracy of 100% (10/10). This is a small demonstration, not evidence of 100% accuracy on arbitrary real-world handwriting.

![Personal handwriting recognition results](results/real_handwriting_predictions.png)

## Desktop application

`app.py` provides a Tkinter interface for drawing a single digit with a mouse or uploading an image. Users can select KNN, ANN, CNN, or the final optimized CNN and view the predicted digit, the preprocessed 28 × 28 input, and class scores.

The preprocessing pipeline detects light or dark backgrounds, crops the digit, preserves its aspect ratio, resizes it, centers it by intensity, and normalizes pixel values. The displayed confidence is a model score (softmax or KNN vote-based probability), not a calibrated guarantee of correctness.

The application uses the saved models, so retraining is not required to launch it.

## Repository structure

```text
MNIST-Handwritten-Digit-Recognition/
├── MNIST_Project.ipynb
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
├── models/
│   ├── ann_model.keras
│   ├── cnn_model.keras
│   ├── knn_model.joblib
│   ├── optimized_model.keras
│   ├── final_model.keras
│   └── model_info.json
├── results/
│   ├── validation_model_comparison.csv
│   ├── optimization_comparison.csv
│   ├── final_test_results.csv
│   ├── final_classification_report.csv
│   ├── final_accuracy_comparison.png
│   ├── final_confusion_matrices.png
│   ├── robustness_results.csv
│   ├── robustness_samples.png
│   ├── robustness_comparison.png
│   ├── real_handwriting_test.csv
│   └── real_handwriting_predictions.png
└── real_test/
    ├── t-0.png
    ├── ...
    └── t-9.png
```

The original dataset and local Python virtual environments are intentionally excluded from version control. The tree lists the expected project files; additional figures and reports can be included if available.

## Installation and usage (Windows / VS Code)

### 1. Set up the Python environment

Download or clone this repository, open its folder in VS Code, and open a PowerShell terminal. The development environment used Python 3.12.10.

```powershell
py -3.12 -m venv .venv_mnist
.\.venv_mnist\Scripts\python.exe -m pip install --upgrade pip
.\.venv_mnist\Scripts\python.exe -m pip install -r requirements.txt
```

Activation of the virtual environment is not required when using its Python executable directly. Tkinter is normally included with the standard Windows Python installation.

### 2. Run the desktop application (no dataset download needed)

Make sure the `models/` directory and its saved model files are present.

```powershell
.\.venv_mnist\Scripts\python.exe app.py
```

Draw or upload a single digit, select the desired model, and click **Recognize digit**. Only load serialized model files from sources you trust, particularly Joblib files.

### 3. Reproduce training and evaluation

Download and extract the [MNIST CSV dataset](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv). Place `mnist_train.csv` and `mnist_test.csv` in the repository root, next to `MNIST_Project.ipynb`.

Install the Python and Jupyter extensions in VS Code. Open the notebook, select the `.venv_mnist` Python environment as the kernel, and execute the cells from top to bottom. The notebook trains the models, evaluates them, and exports results. To reproduce the personal handwriting test, keep `t-0.png` through `t-9.png` in the `real_test/` folder.

Running the notebook may overwrite the saved models and result files. Exact scores and timings may vary across hardware, software versions, and training runs.

## Technologies

Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, TensorFlow/Keras, Pillow, Joblib, Tkinter, Jupyter Notebook and Visual Studio Code.

## Limitations and future work

- The current system recognizes one isolated digit, not multi-digit numbers, letters, or full handwriting documents.
- The robustness experiment covers one rotation angle, one noise level, and one displacement direction. Horizontal translation is the main observed weakness under these settings.
- The personal handwriting experiment includes only ten samples. Larger, multi-writer evaluations are needed to characterize real-world generalization.
- Data augmentation with random translations, rotations, and varied stroke styles could be explored in future work using training data and a validation set. An independent test set should be retained for subsequent evaluation.
- Model confidence scores have not been calibrated; high confidence does not guarantee a correct prediction.

## Dataset reference

- MNIST: Yann LeCun, Corinna Cortes and Christopher J. C. Burges, *The MNIST Database of Handwritten Digits*.
- CSV distribution: [MNIST in CSV — Kaggle](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv).

This project was developed for an academic machine learning assignment and is intended as an educational demonstration and portfolio project.
