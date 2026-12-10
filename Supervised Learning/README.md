# Supervised Learning

Five supervised classification experiments implementing core ML algorithms both **from scratch** in NumPy/SciPy and with **`scikit-learn`** on Iris, Heart Disease, and MNIST datasets.

## Problem Statement

This sub-project solves binary and multi-class classification problems across tabular medical/botanical datasets and handwritten digits while exploring:
- How closed-form least-squares linear classifiers compare to logistic regression across linearly separable vs. overlapping class merges.
- How Linear Discriminant Analysis (LDA) behaves on clinical heart-disease features.
- How learning rate affects gradient-descent Logistic Regression under 10-Fold Cross-Validation.
- How Gaussian Naive Bayes performs using analytical class probability densities.
- How spatial **block centroid** feature extraction reduces 784-pixel MNIST digits into compact geometric features for a linear SVM.

## Project Structure

```text
Supervised Learning/
├── README.md
├── Binary Classification Experiments on IRIS with Linear and Logistic Models.ipynb
├── Heart Disease Prediction with LDA and Linear Classifier.ipynb
├── Logistic Regression Evaluation using K-Fold Cross-Validation.ipynb
├── Naive Bayes Classification on IRIS Dataset.ipynb
└── SVM Classification on MNIST Using Block Centroid Features.ipynb
```

## Notebooks, Solutions & Results

### 1. [Binary Classification Experiments on IRIS with Linear and Logistic Models.ipynb](./Binary%20Classification%20Experiments%20on%20IRIS%20with%20Linear%20and%20Logistic%20Models.ipynb)
- **Solution:** Converts the 3-class Iris dataset into three binary tasks by merging pairs of classes. Compares a **from-scratch least-squares Linear Classifier** ($w = (X^T X)^{-1} X^T y$ with threshold `0.5`) against `sklearn.linear_model.LogisticRegression`.
- **Results:**

| Merged Binary Split | Linear Classifier Accuracy | Logistic Regression Accuracy |
| :--- | :---: | :---: |
| **Merge Class 2 & Class 3** *(Setosa vs. Rest)* | **100.0%** | **100.0%** |
| **Merge Class 1 & Class 3** | **73.33%** | 70.0% |
| **Merge Class 1 & Class 2** | **86.67%** | 60.0% |

---

### 2. [Heart Disease Prediction with LDA and Linear Classifier.ipynb](./Heart%20Disease%20Prediction%20with%20LDA%20and%20Linear%20Classifier.ipynb)
- **Solution:** Predicts heart attack risk on `heart.csv` using two pipelines: (1) computing feature-level LDA with custom shuffling (`my_shuffle_data`), and (2) applying `LinearDiscriminantAnalysis` (`n_components=1`) directly on the dataset.
- **Results:**
  - Feature-wise LDA approach: **57.38%** accuracy
  - Direct `LinearDiscriminantAnalysis` (`n_components=1`): **93.44%** accuracy

---

### 3. [Logistic Regression Evaluation using K-Fold Cross-Validation.ipynb](./Logistic%20Regression%20Evaluation%20using%20K-Fold%20Cross-Validation.ipynb)
- **Solution:** Filters `mnist_784` to digits `0` and `1`, standardizes features with `StandardScaler`, implements **Logistic Regression from scratch** (`sigmoid` clipped to `[-500, 500]`, `1000` epochs), and evaluates 4 learning rates using a **from-scratch 10-Fold Cross-Validation** splitter (`k_fold_split`).
- **Results (10-Fold Average Validation Accuracy):**

| Learning Rate | Average 10-Fold Accuracy |
| :---: | :---: |
| `0.0001` | 91.62% |
| `0.001` | 94.61% |
| `0.01` | 98.38% |
| **`0.1`** | **99.33%** |

---

### 4. [Naive Bayes Classification on IRIS Dataset.ipynb](./Naive%20Bayes%20Classification%20on%20IRIS%20Dataset.ipynb)
- **Solution:** Splits Iris (`80%` train / `20%` test, `random_state=42`) and implements **Gaussian Naive Bayes from scratch** by computing per-class feature means and standard deviations and evaluating likelihoods with `scipy.stats.norm.pdf`.
- **Results:** **96.67%** test accuracy.

---

### 5. [SVM Classification on MNIST Using Block Centroid Features.ipynb](./SVM%20Classification%20on%20MNIST%20Using%20Block%20Centroid%20Features.ipynb)
- **Solution:** Combines all `70,000` MNIST images (`28×28`), divides each digit into a user-specified grid of blocks (run with **2 rows × 3 columns**), extracts intensity-weighted `(X_Bar, Y_Bar)` centroids per block via `Calculate_Centroid`, splits `70%` train / `30%` test, and trains a linear `SVC(kernel='linear')`.
- **Results:** **77.96%** test accuracy using only `2×3×2 = 12` geometric centroid features per image.

## Key Libraries

`numpy`, `pandas`, `scikit-learn`, `scipy`, `keras`
