# Lab 12: SVM Classification for Heart Disease and Color Detection

This repository contains the implementation of Support Vector Machine (SVM) algorithms for two distinct classification tasks as part of Lab 12.

## Tasks Overview

### Task 1: Heart Disease Classification
- **Objective**: Predict the presence of heart disease based on patient clinical data.
- **Dataset**: `heart_v2.csv` (Features: Age, Sex, BP, Cholesterol).
- **Implementation**:
  - Feature scaling using `StandardScaler`.
  - 80:20 Train-Test split.
  - Hyperparameter tuning for kernels (`linear`, `poly`, `rbf`), `C`, and `gamma`.
  - Performance evaluation using Accuracy, Precision, Recall, and F1-score.

### Task 2: RGB Color Classification
- **Objective**: Classify colors based on RGB values extracted from images.
- **Dataset**: Image collection in `ColorClassification/` directory.
- **Implementation**:
  - Feature extraction: Calculated Mean and Standard Deviation for R, G, and B channels (6 features total).
  - SVM Training with an RBF kernel.
  - **Visualization**: Includes Confusion Matrix and Decision Boundary plots in the 2D projected space (Red vs Green).

---

## Repository Structure

```text
├── i232548_Lab12.ipynb   # Final Jupyter Notebook with both tasks
├── Task1.py              # Python script for Heart Disease task
├── Task2.py              # Python script for Color Classification task
├── heart_v2.csv          # Heart disease dataset
├── ColorClassification/  # RGB images and metadata for Task 2
├── task2_confusion_matrix.png
├── task2_decision_boundaries.png
└── venv/                 # Virtual environment (recommended)
```

## Setup & Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd i232548_Lab12
   ```

2. **Set up the Virtual Environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install pandas scikit-learn opencv-python matplotlib seaborn numpy
   ```

## Usage

### Running the Python Scripts
To execute the standalone tasks:
```bash
python Task1.py
python Task2.py
```

### Running the Jupyter Notebook
To view the step-by-step implementation and visualizations:
```bash
jupyter notebook i232548_Lab12.ipynb
```

## Results

### Task 1 (Heart Disease)
- Achieving stable accuracy across various kernels, with hyperparameter experiments demonstrating the sensitivity of SVM to the small feature set.

### Task 2 (Color Classification)
- **Final Accuracy**: ~74%
- The model successfully separates 9 color categories. The decision boundaries visualize how the RBF kernel clusters colors like Red, Green, and Blue in the feature space.

## Author
- **Student ID**: i232548
