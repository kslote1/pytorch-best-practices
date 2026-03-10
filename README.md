# 🔥 PyTorch for the Mathematics of Deep Learning

This repository contains lecture materials for an introductory PyTorch module, designed for students with a background in the mathematics of deep learning. The notebooks bridge theory and implementation — showing how the mathematical concepts you've studied map onto real, runnable code.

---

## 📁 Repository Structure

```
.
├── PyTorch-Introduction.ipynb      # Core PyTorch concepts and a feedforward network
├── PyTorch-Best-Practices.ipynb    # Production patterns: Datasets, LSTMs, and hyperparameter tuning
└── README.md
```

---

## 📓 Notebook 1: Introduction to PyTorch

**File:** `PyTorch-Introduction.ipynb`  
**Run on Colab:** [Open notebook](https://colab.research.google.com/drive/13aVvxxrqLNR_qxruCnAQncpbVfSh_X0P)

This notebook introduces PyTorch from the ground up, using a synthetic linear regression task to illustrate the full training pipeline.

### Topics Covered

**Tensors**
- Creating tensors from scratch, from NumPy arrays, and with random initialisation
- Element-wise operations vs. matrix multiplication (`@` / `torch.matmul`)
- Reshaping with `view()` and `reshape()`, adding/removing dimensions with `squeeze()` / `unsqueeze()`
- Indexing, slicing, boolean masking, `cat` vs. `stack`
- Reductions: `sum`, `mean`, `max`, `argmax`, `topk` along specified dimensions
- Tracking gradients with `requires_grad=True`

**Autograd**
- How PyTorch builds a computation graph dynamically
- Computing gradients via `.backward()`
- The mathematical connection to the chain rule

**Neural Network Modules (`torch.nn`)**
- Implementing a configurable deep feedforward network (`DFFNN`)
- Activation functions: Sigmoid, ReLU, Softmax — and when to use each
- Dropout regularisation and its effect on generalisation

**Loss Functions**
- Mean Squared Error (MSE) for regression: $\mathcal{L} = \frac{1}{n}\sum(\hat{y}_i - y_i)^2$
- Overview of `nn.BCELoss` and `nn.CrossEntropyLoss` for classification tasks

**Training Loops & Optimizers**
- The four-step loop: forward → loss → backward → update
- Mini-batch training with `DataLoader` and `TensorDataset`
- Comparing SGD, AdaGrad, RMSProp, and Adam — intuition and typical learning rates
- L1 and L2 regularisation: theory and implementation

---

## 📓 Notebook 2: PyTorch Best Practices

**File:** `PyTorch-Best-Practices.ipynb`  
**Run on Colab:** [Open notebook](https://colab.research.google.com/drive/1IOXJAMh3I_lP-exy2Gy5CZp3O_yJEJEp)

This notebook moves from toy examples to production-quality code, applied to a real NLP task: **binary sentiment classification on the IMDb Movie Review dataset** (25,000 train / 25,000 test reviews).

### Topics Covered

**Custom Datasets**
- Subclassing `torch.utils.data.Dataset` — implementing `__init__`, `__len__`, and `__getitem__`
- Memory-efficient lazy loading (reading files on demand rather than all at once)
- Building and reusing a vocabulary with minimum frequency filtering

**DataLoaders**
- Batching, shuffling, and parallel loading with `DataLoader`
- Writing a custom `collate_fn` to pad variable-length sequences

**Text Preprocessing**
- Tokenisation and numericalization
- Handling out-of-vocabulary tokens (`<unk>`) and padding tokens (`<pad>`)

**LSTM Architecture**
- Sequence modelling with `nn.LSTM`
- Embedding layers, bidirectional LSTMs, and stacked layers
- Using `BCEWithLogitsLoss` for numerically stable binary classification

**Checkpointing**
- Saving and restoring model weights with `torch.save` / `torch.load`
- Persisting the best configuration to JSON so training can resume after interruption

**Hyperparameter Tuning**
- **Grid search** — exhaustive enumeration of a discrete parameter grid
- **Bayesian optimisation** with [Optuna](https://optuna.org/) — efficient search over continuous ranges using a probabilistic surrogate model
- Saving the best configuration and retraining the final model from scratch

---

## ⚙️ Setup

### Prerequisites

- Python 3.9+
- A CUDA-enabled GPU, Apple Silicon (MPS), or CPU (the code detects automatically)

### Installation

```bash
pip install torch torchvision numpy matplotlib optuna
```

### Google Colab (recommended)

Both notebooks are designed to run on Colab. For GPU acceleration, go to **Runtime → Change runtime type → GPU** before running.

---

## 🧮 Mathematical Background

Students should be familiar with the following before working through these notebooks:

- Linear algebra: matrix multiplication, dot products, vector norms
- Multivariable calculus: partial derivatives, the chain rule, the Jacobian
- Probability: basic distributions, the notion of a loss as a negative log-likelihood
- Neural networks: the feedforward computation and what training is trying to minimise

---

## 📚 Further Reading

- [PyTorch Documentation](https://pytorch.org/docs/stable/)
- [Google's Hyperparameter Tuning Playbook](https://github.com/google-research/tuning_playbook)
- [Optuna Documentation](https://optuna.readthedocs.io/)
- IMDb Dataset: [Stanford AI Lab](https://ai.stanford.edu/~amaas/data/sentiment/)
