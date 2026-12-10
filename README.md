# Machine Learning

From-scratch and `scikit-learn` implementations of **Supervised** and **Unsupervised Learning** algorithms across classic tabular (`Iris`, `Heart Disease`) and image (`MNIST`) benchmarks.

## Problem Statement

Understanding how classical machine learning algorithms work mathematically requires implementing them directly—from closed-form linear classifiers, Gaussian Naive Bayes, gradient-descent Logistic Regression with K-Fold CV, and block-centroid feature engineering to density-based clustering (DBSCAN) paired with eigendecomposition PCA—and evaluating their accuracy, hyperparameter sensitivity, and dimensionality trade-offs.

## Project Structure

```text
Machine Learning/
├── README.md
├── Supervised Learning/
│   ├── README.md
│   ├── Binary Classification Experiments on IRIS with Linear and Logistic Models.ipynb
│   ├── Heart Disease Prediction with LDA and Linear Classifier.ipynb
│   ├── Logistic Regression Evaluation using K-Fold Cross-Validation.ipynb
│   ├── Naive Bayes Classification on IRIS Dataset.ipynb
│   └── SVM Classification on MNIST Using Block Centroid Features.ipynb
└── Unsupervised Learning/
    ├── README.md
    └── Exploring DBSCAN Clustering with and without PCA on MNIST Dataset.ipynb
```

## Sub-Projects

| Sub-Project | Focus Area | Notebooks & Algorithms | Key Results | Details |
| :--- | :--- | :--- | :--- | :--- |
| **[Supervised Learning](./Supervised%20Learning/README.md)** | Classification, Cross-Validation & Feature Engineering | 5 notebooks: Least-Squares Linear Classifier, Logistic Regression (10-Fold CV), LDA, Gaussian Naive Bayes, Linear SVC with Block Centroids | **100%** (Iris 2&3 merge); **99.33%** (MNIST 0 vs. 1 @ LR=0.1); **96.67%** (Iris Naive Bayes); **93.44%** (Heart Disease LDA); **77.96%** (MNIST SVM) | [Read more](./Supervised%20Learning/README.md) |
| **[Unsupervised Learning](./Unsupervised%20Learning/README.md)** | Density-Based Clustering & Dimensionality Reduction | 1 notebook: From-scratch DBSCAN + custom PCA on 3,000 MNIST images | **9 clusters / 961 outliers** (without PCA) vs. **1 cluster / 647 outliers** (with 350-component PCA, `eps=6`) | [Read more](./Unsupervised%20Learning/README.md) |

## Key Libraries

`numpy`, `pandas`, `scikit-learn`, `scipy`, `keras` (MNIST loader), `matplotlib`
