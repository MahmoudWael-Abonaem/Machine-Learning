# Unsupervised Learning

From-scratch density-based clustering (**DBSCAN**) and custom eigendecomposition **PCA** experiments on the **MNIST** handwritten digits dataset.

## Problem Statement

Clustering high-dimensional image data like MNIST (`784` pixel dimensions per image) is computationally expensive and suffers from the curse of dimensionality. This project investigates how **DBSCAN** clusters raw normalized digit images versus **PCA-reduced** representations—and why fixed density hyperparameters (`eps`, `min_samples`) behave very differently after dimensionality reduction.

## Project Structure

```text
Unsupervised Learning/
├── README.md
└── Exploring DBSCAN Clustering with and without PCA on MNIST Dataset.ipynb
```

## Solution Overview

Implemented in [Exploring DBSCAN Clustering with and without PCA on MNIST Dataset.ipynb](./Exploring%20DBSCAN%20Clustering%20with%20and%20without%20PCA%20on%20MNIST%20Dataset.ipynb):

1. **From-Scratch DBSCAN (`DBSCAN(X, eps, min_samples)`):**
   - Implements core-point discovery, region neighborhood queries, recursive/queue-based cluster expansion, and noise labeling (`-1`).
2. **Dataset Preparation:**
   - Loads `3,000` MNIST training images (`28×28` -> `784` flattened features) and normalizes them.
3. **Experiment 1 — DBSCAN Without PCA:**
   - Runs `DBSCAN(Normalized_Data, eps=6, min_samples=6)` directly on the `784`-dimensional normalized images and visualizes the discovered clusters.
4. **Experiment 2 — Custom PCA + DBSCAN:**
   - Implements PCA from scratch: mean-centering (`Shifted_Mean`), covariance matrix computation, `np.linalg.eigh` eigendecomposition sorted in descending order, selecting the top **`350`** eigenvectors (`Q_Matrix[0:350]`), projecting, and reconstructing `CompressedImage`.
   - Re-runs `DBSCAN(CompressedImage, eps=6, min_samples=6)` and compares cluster granularity and runtime.

## Results & Metrics

| Representation (`3,000` MNIST Samples) | Hyperparameters | Clusters Found | Outliers (`-1`) | Observation |
| :--- | :---: | :---: | :---: | :--- |
| **Normalized Raw Pixels (No PCA)** | `eps = 6`, `min_samples = 6` | **9** | 961 | Captures digit diversity across multiple clusters |
| **After Custom PCA (`350` components)** | `eps = 6`, `min_samples = 6` | **1** | 647 | Faster runtime, but compressed inter-point distances merge clusters under the same `eps`, requiring smaller `eps` tuning |

## Key Libraries

`numpy`, `matplotlib`, `keras` (MNIST dataset)
