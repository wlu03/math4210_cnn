# Convolutional Neural Networks (CNN)
This project implements a Convolutional Neural Network (CNN) using **Keras** and compares it against four classical machine learning classifiers (**Logistic Regression, KNN, Random Forest, and RBF-SVM**) implemented with **scikit-learn**. We evaluate all five models across four image classification datasets spanning small-sample aligned grayscale faces to large-scale RGB natural images, studying how performance, overfitting, and compute cost evolve with image complexity, color, and dataset size.

# Datasets

| Dataset | Images (Train / Test) | Image Size | Classes | Purpose |
| --- | ---: | --- | ---: | --- |
| [ORL / Olivetti Faces](https://scikit-learn.org/stable/datasets/real_world.html#olivetti-faces-dataset) | 400 (280 / 120, 5 seeds) | 64 × 64, grayscale | 40 | Test the small-data regime ($n \ll p$, only 7 train images per class) on aligned faces. |
| [MNIST](https://www.tensorflow.org/datasets/catalog/mnist) | 70,000 (60k / 10k) | 28 × 28, grayscale | 10 | Recognize handwritten digits and establish a clean, centered baseline. |
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | 70,000 (60k / 10k) | 28 × 28, grayscale | 10 | Recognize clothing items with the same size as MNIST but higher visual complexity. |
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | 60,000 (50k / 10k) | 32 × 32, RGB | 10 | Recognize natural objects with color, background clutter, and spatial variation. |

All datasets are loaded automatically via `keras.datasets` and `sklearn.datasets.fetch_olivetti_faces` (see `data.py` and `cnn.py`).

# Models Compared

| Method | Script | Configuration |
| --- | --- | --- |
| **CNN** | `cnn.py` | `Conv2D(32, 3×3, ReLU) → MaxPool → Conv2D(64, 3×3, ReLU) → MaxPool → Flatten → Dense(softmax)`, Adam optimizer |
| **Random Forest** | `rf.py` | 200 trees, `max_features="sqrt"` |
| **SVM\*** | `svm.py` | RBF kernel (`C=10`, `gamma="scale"`); stratified `n_train=10,000` cap on MNIST, Fashion-MNIST, and CIFAR-10 due to $O(n^2\text{–}n^3)$ scaling |
| **Logistic Regression** | `lr.py` | `StandardScaler` + L2-regularized multinomial logistic regression (`C=0.01`, `max_iter=300`) |
| **K-Nearest Neighbors** | `knn.py` | $K = 5$ Euclidean neighbors |

# Results

### Test Accuracy Summary

| Dataset | CNN | Random Forest | SVM\* | Logistic Reg | KNN |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ORL Faces** *(5-seed mean ± SD)* | 95.7% ± 2.2% | 94.8% ± 1.9% | 95.3% ± 2.7% | **96.8% ± 2.5%** | 80.8% ± 3.6% |
| **MNIST** | **98.6%** | 97.1% | 96.9% | 92.6% | 96.9% |
| **Fashion-MNIST** | **89.4%** | 87.9% | 87.2% | 84.5% | 85.5% |
| **CIFAR-10** | **69.4%** | 48.1% | 48.0% | 39.8% | 34.0% |

*\*SVM trained on a stratified 10,000-image subset for MNIST, Fashion-MNIST, and CIFAR-10.*

### Key Takeaways
1. **Small, aligned datasets ($n \ll p$):** On ORL Faces ($n_{\text{train}} = 280$, $p = 4{,}096$), L2-regularized **Logistic Regression (96.8%)** slightly outperforms the CNN (95.7%) and SVM (95.3%), showing that CNNs do not automatically win when training data is scarce and objects are pre-aligned.
2. **Complex natural color images:** On CIFAR-10, the **CNN (69.4%)** beats the best classical models (RF 48.1%, SVM 48.0%) by **+21 percentage points**, because 2D convolutions exploit local spatial structure and translation invariance rather than treating flattened pixels independently.
3. **Overfitting gap:** On CIFAR-10, Random Forest (100.0% train vs. 48.1% test, $\Delta = 51.9\%$) and SVM (99.4% train vs. 48.0% test, $\Delta = 51.4\%$) heavily memorize raw pixel patterns, whereas the CNN generalizes with a much tighter gap (75.4% train vs. 69.4% test, $\Delta = 6.0\%$).
4. **Scalability:** Even capped at 10,000 training images, RBF-SVM takes **484.1s** total on CIFAR-10 (221.5s train + 262.7s predict), compared to **84.5s** for the CNN on all 50,000 images.

### Visualizations
Run `python analyze_results.py` to regenerate `summary_results.csv` and all four figures in `figures/`:
- `figures/01_test_accuracy_comparison.png` — Test accuracy across all 4 datasets and 5 models
- `figures/02_overfitting_gap.png` — Train vs. test accuracy gap on Fashion-MNIST and CIFAR-10
- `figures/03_runtime_vs_accuracy.png` — CIFAR-10 train/predict runtime breakdown and accuracy-vs-runtime trade-off
- `figures/04_orl_seed_stability.png` — 5-seed accuracy stability on ORL Faces

# Get Started

Install Python 3 and run the following commands in the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Run individual models (outputs *_results.csv)
python cnn.py
python rf.py
python svm.py
python lr.py
python knn.py

# Aggregate results and generate figures/
python analyze_results.py
```

# References
- Slides: https://docs.google.com/presentation/d/1wnJMYiNNhWZ4wx8B--sQabTAN9TiTCJwYPzcYqq-NJE/edit?usp=sharing
- LeCun, Y., Bottou, L., Bengio, Y., and Haffner, P. (1998). Gradient-Based Learning Applied to Document Recognition. *Proceedings of the IEEE*.
- Samaria, F., and Harter, A. (1994). Parameterisation of a Stochastic Model for Human Face Identification (ORL / Olivetti Faces). *IEEE Workshop on Applications of Computer Vision*.
- Xiao, H., Rasul, K., and Vollgraf, R. (2017). Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.
- Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images. *University of Toronto Technical Report*.
