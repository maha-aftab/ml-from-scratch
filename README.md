# Logistic Regression from Scratch with Backpropagation

A complete implementation of logistic regression without using ML libraries, featuring manual gradient descent, comprehensive visualizations, and comparison with scikit-learn.

## 📋 Project Overview

This project implements a **binary logistic regression classifier from scratch** using only NumPy for numerical computations. The implementation includes:

- ✅ Complete forward propagation with sigmoid activation
- ✅ Backpropagation with gradient descent optimization
- ✅ Binary cross-entropy loss function
- ✅ Training loss visualization
- ✅ Decision boundary plotting
- ✅ Performance comparison with scikit-learn
- ✅ Comprehensive PDF report with mathematical formulas

## 🎯 Key Features

### 1. **Manual Gradient Descent Implementation**
- Custom backpropagation algorithm
- Configurable learning rate and iterations
- Loss tracking for convergence analysis

### 2. **Visualizations**
- **Loss Curve**: Shows training progress over iterations
- **Decision Boundary**: Displays how the model separates classes

### 3. **Scikit-learn Comparison**
- Side-by-side metrics comparison
- Validates custom implementation correctness
- Demonstrates comparable performance

### 4. **Professional Report**
- Problem overview and motivation
- Mathematical formulations with gradient update equations
- Results table with accuracy, precision, recall, and F1 score
- Lessons learned from implementing from scratch

## 📐 Mathematical Foundation

### Sigmoid Function
```
σ(z) = 1 / (1 + e^(-z))
```

### Loss Function (Binary Cross-Entropy)
```
L(w, b) = -1/m Σ [y·log(ŷ) + (1-y)·log(1-ŷ)]
```

### Gradient Descent Updates
```
∂L/∂w = 1/m · X^T · (ŷ - y)
∂L/∂b = 1/m · Σ(ŷ - y)

w = w - α · ∂L/∂w
b = b - α · ∂L/∂b
```

## 🚀 Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Setup

1. **Clone or navigate to the project directory**
```bash
cd /path/to/BASIC
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install numpy matplotlib scikit-learn reportlab
```

## 💻 Usage

### Quick Start - Run Everything
```bash
python run_complete_project.py
```

This will:
1. Generate a synthetic binary classification dataset
2. Train the custom logistic regression model
3. Create visualizations (loss curve and decision boundary)
4. Compare with scikit-learn
5. Generate a comprehensive PDF report

### Run Individual Components

**Train the model only:**
```bash
python logistic_regression.py
```

**Generate report with custom data:**
```python
from generate_report import create_report

comparison_results = {
    'custom': {'accuracy': 0.95, 'precision': 0.94, 'recall': 0.96, 'f1': 0.95},
    'sklearn': {'accuracy': 0.955, 'precision': 0.945, 'recall': 0.965, 'f1': 0.955}
}

model_params = {'weights': [0.5, 0.3], 'bias': 0.1}

training_stats = {
    'train_samples': 800,
    'test_samples': 200,
    'n_features': 2,
    'learning_rate': 0.1,
    'n_iterations': 1000,
    'initial_loss': 0.693,
    'final_loss': 0.123,
    'train_accuracy': 0.9625,
    'test_accuracy': 0.95
}

create_report(comparison_results, model_params, training_stats)
```

## 📊 Example Output

```
================================================================================
LOGISTIC REGRESSION FROM SCRATCH
================================================================================

[1] Generating synthetic dataset...
✓ Dataset created: 1000 samples, 2 features

[2] Splitting data into train/test sets...
✓ Training set: 800 samples
✓ Test set: 200 samples

[3] Normalizing features...
✓ Features normalized using z-score

[4] Training custom logistic regression model...
Iteration 0: Loss = 0.6931
Iteration 100: Loss = 0.3421
...
Iteration 1000: Loss = 0.1245

[5] Evaluating model performance...
✓ Training Accuracy: 0.9625
✓ Test Accuracy: 0.9500

[6] Creating visualizations...
✓ Loss curve saved as 'loss_curve.png'
✓ Decision boundary saved as 'decision_boundary.png'

[7] Comparing with scikit-learn implementation...

COMPARISON RESULTS
================================================================================
Metric          Custom Model         Scikit-learn        
--------------------------------------------------------------------------------
Accuracy        0.9500              0.9550              
Precision       0.9412              0.9444              
Recall          0.9600              0.9650              
F1              0.9505              0.9546              

TRAINING COMPLETE!
```

## 📁 Project Structure

```
BASIC/
│
├── logistic_regression.py      # Core implementation
├── generate_report.py           # PDF report generator
├── run_complete_project.py      # Main runner script
├── requirements.txt             # Python dependencies
├── README.md                    # This file
│
└── Generated outputs:
    ├── loss_curve.png                      # Training loss visualization
    ├── decision_boundary.png               # Decision boundary plot
    └── Logistic_Regression_Report.pdf     # Comprehensive report
```

## 🎓 Learning Outcomes

This project demonstrates:

1. **Deep understanding of logistic regression internals**
   - How sigmoid activation maps linear outputs to probabilities
   - Why cross-entropy loss is used for classification
   - How gradients flow backward through the network

2. **Gradient descent optimization**
   - Computing partial derivatives with respect to parameters
   - Iteratively updating weights to minimize loss
   - Importance of learning rate selection

3. **Best practices in ML implementation**
   - Feature normalization for faster convergence
   - Train/test splitting for unbiased evaluation
   - Numerical stability considerations (epsilon terms, clipping)

4. **Comparison with production libraries**
   - Validation through scikit-learn comparison
   - Understanding trade-offs between simplicity and optimization
   - Appreciation for well-tested ML frameworks

## 📈 Performance Metrics

The implementation achieves:
- **~95% test accuracy** on synthetic 2D dataset
- **Comparable performance** to scikit-learn (within 0.5%)
- **Fast convergence** within 1000 iterations
- **Stable training** with proper normalization

## 🔧 Customization

### Adjust Hyperparameters

```python
model = LogisticRegressionScratch(
    learning_rate=0.1,      # Step size for gradient descent
    n_iterations=1000,      # Number of training iterations
    verbose=True            # Print training progress
)
```

### Use Your Own Data

```python
from logistic_regression import LogisticRegressionScratch, normalize_features

# Load your data
X_train, y_train = load_your_data()
X_test, y_test = load_your_test_data()

# Normalize
X_train_norm, X_test_norm = normalize_features(X_train, X_test)

# Train
model = LogisticRegressionScratch(learning_rate=0.1, n_iterations=1000)
model.fit(X_train_norm, y_train)

# Evaluate
accuracy = model.score(X_test_norm, y_test)
print(f"Test Accuracy: {accuracy:.4f}")
```

## 📝 Report Contents

The generated PDF report includes:

1. **Problem Overview**
   - Motivation and objectives
   - Dataset description
   - Key components

2. **Mathematical Formulation**
   - Sigmoid activation function
   - Binary cross-entropy loss
   - Gradient descent update equations
   - Backpropagation derivation

3. **Results**
   - Performance metrics table
   - Training statistics
   - Loss curve and decision boundary visualizations
   - Comparison with scikit-learn

4. **Lessons Learned**
   - Understanding fundamentals
   - Numerical stability challenges
   - Importance of preprocessing
   - Learning rate selection
   - Vectorization benefits

## 🐛 Troubleshooting

**Issue**: Model not converging
- **Solution**: Increase learning rate or iterations, ensure features are normalized

**Issue**: Numerical overflow/underflow
- **Solution**: Already handled with clipping and epsilon terms, but check input data ranges

**Issue**: Poor accuracy
- **Solution**: Check data quality, try different learning rates, increase iterations

**Issue**: Report generation fails
- **Solution**: Ensure visualizations were created first (loss_curve.png, decision_boundary.png)

## 🤝 Contributing

This is an educational project. Feel free to:
- Extend to multi-class classification (softmax)
- Add regularization (L1/L2)
- Implement mini-batch gradient descent
- Add early stopping
- Optimize with vectorization

## 📚 References

- **Logistic Regression**: [Wikipedia](https://en.wikipedia.org/wiki/Logistic_regression)
- **Gradient Descent**: [Stanford CS229](http://cs229.stanford.edu/)
- **NumPy Documentation**: [numpy.org](https://numpy.org/)
- **Scikit-learn**: [scikit-learn.org](https://scikit-learn.org/)

## 📄 License

This project is for educational purposes. Feel free to use, modify, and distribute.

## ✨ Acknowledgments

Built as a demonstration of implementing machine learning algorithms from scratch to understand the underlying mathematics and optimization techniques.

---

**Author**: Machine Learning Educational Project  
**Date**: December 2025  
**Version**: 1.0

For questions or improvements, please open an issue or submit a pull request!

