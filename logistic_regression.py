"""
Logistic Regression from Scratch with Backpropagation
No ML libraries used for the core implementation
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List


class LogisticRegressionScratch:
    """
    Logistic Regression implemented from scratch using gradient descent
    """
    
    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000, 
                 add_bias: bool = True, verbose: bool = False):
        """
        Initialize the Logistic Regression model
        
        Parameters:
        -----------
        learning_rate : float
            Step size for gradient descent
        n_iterations : int
            Number of training iterations
        add_bias : bool
            Whether to add bias term
        verbose : bool
            Print training progress
        """
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.add_bias = add_bias
        self.verbose = verbose
        self.weights = None
        self.bias = None
        self.losses = []
        
    def sigmoid(self, z: np.ndarray) -> np.ndarray:
        """
        Sigmoid activation function
        σ(z) = 1 / (1 + e^(-z))
        
        Parameters:
        -----------
        z : np.ndarray
            Linear combination of inputs and weights
            
        Returns:
        --------
        np.ndarray
            Sigmoid output between 0 and 1
        """
        # Clip to prevent overflow
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Binary Cross-Entropy Loss
        L = -1/m * Σ[y*log(ŷ) + (1-y)*log(1-ŷ)]
        
        Parameters:
        -----------
        y_true : np.ndarray
            True labels
        y_pred : np.ndarray
            Predicted probabilities
            
        Returns:
        --------
        float
            Loss value
        """
        m = len(y_true)
        # Add small epsilon to prevent log(0)
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        loss = -1/m * np.sum(
            y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
        )
        return loss
    
    def compute_gradients(self, X: np.ndarray, y_true: np.ndarray, 
                         y_pred: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Compute gradients using backpropagation
        
        Gradient formulas:
        ∂L/∂w = 1/m * X^T * (ŷ - y)
        ∂L/∂b = 1/m * Σ(ŷ - y)
        
        Parameters:
        -----------
        X : np.ndarray
            Input features
        y_true : np.ndarray
            True labels
        y_pred : np.ndarray
            Predicted probabilities
            
        Returns:
        --------
        Tuple[np.ndarray, float]
            Gradients for weights and bias
        """
        m = X.shape[0]
        
        # Error term: (predicted - actual)
        error = y_pred - y_true
        
        # Compute gradients
        dw = (1/m) * np.dot(X.T, error)
        db = (1/m) * np.sum(error)
        
        return dw, db
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LogisticRegressionScratch':
        """
        Train the logistic regression model using gradient descent
        
        Parameters:
        -----------
        X : np.ndarray
            Training features of shape (m, n)
        y : np.ndarray
            Training labels of shape (m,)
            
        Returns:
        --------
        self
            Trained model
        """
        m, n = X.shape
        
        # Initialize weights and bias
        self.weights = np.zeros(n)
        self.bias = 0
        
        # Gradient descent
        for iteration in range(self.n_iterations):
            # Forward pass
            z = np.dot(X, self.weights) + self.bias
            y_pred = self.sigmoid(z)
            
            # Compute loss
            loss = self.compute_loss(y, y_pred)
            self.losses.append(loss)
            
            # Backpropagation: compute gradients
            dw, db = self.compute_gradients(X, y, y_pred)
            
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # Print progress
            if self.verbose and (iteration % 100 == 0 or iteration == self.n_iterations - 1):
                print(f"Iteration {iteration}: Loss = {loss:.4f}")
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probabilities for input samples
        
        Parameters:
        -----------
        X : np.ndarray
            Input features
            
        Returns:
        --------
        np.ndarray
            Predicted probabilities
        """
        z = np.dot(X, self.weights) + self.bias
        return self.sigmoid(z)
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict class labels for input samples
        
        Parameters:
        -----------
        X : np.ndarray
            Input features
        threshold : float
            Classification threshold
            
        Returns:
        --------
        np.ndarray
            Predicted class labels (0 or 1)
        """
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate accuracy score
        
        Parameters:
        -----------
        X : np.ndarray
            Input features
        y : np.ndarray
            True labels
            
        Returns:
        --------
        float
            Accuracy score
        """
        predictions = self.predict(X)
        accuracy = np.mean(predictions == y)
        return accuracy


def generate_dataset(n_samples: int = 1000, n_features: int = 2, 
                    random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a synthetic binary classification dataset
    
    Parameters:
    -----------
    n_samples : int
        Number of samples
    n_features : int
        Number of features
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    Tuple[np.ndarray, np.ndarray]
        Features and labels
    """
    np.random.seed(random_state)
    
    # Generate two classes with different means
    n_per_class = n_samples // 2
    
    # Class 0: centered at origin
    X0 = np.random.randn(n_per_class, n_features) + np.array([-2, -2])
    y0 = np.zeros(n_per_class)
    
    # Class 1: centered at (2, 2)
    X1 = np.random.randn(n_per_class, n_features) + np.array([2, 2])
    y1 = np.ones(n_per_class)
    
    # Combine
    X = np.vstack([X0, X1])
    y = np.hstack([y0, y1])
    
    # Shuffle
    indices = np.random.permutation(n_samples)
    X = X[indices]
    y = y[indices]
    
    return X, y


def normalize_features(X_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalize features using z-score normalization
    
    Parameters:
    -----------
    X_train : np.ndarray
        Training features
    X_test : np.ndarray
        Test features
        
    Returns:
    --------
    Tuple[np.ndarray, np.ndarray]
        Normalized training and test features
    """
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    
    X_train_normalized = (X_train - mean) / (std + 1e-8)
    X_test_normalized = (X_test - mean) / (std + 1e-8)
    
    return X_train_normalized, X_test_normalized


def train_test_split(X: np.ndarray, y: np.ndarray, 
                     test_size: float = 0.2, 
                     random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into training and test sets
    
    Parameters:
    -----------
    X : np.ndarray
        Features
    y : np.ndarray
        Labels
    test_size : float
        Proportion of test set
    random_state : int
        Random seed
        
    Returns:
    --------
    Tuple
        X_train, X_test, y_train, y_test
    """
    np.random.seed(random_state)
    n_samples = X.shape[0]
    n_test = int(n_samples * test_size)
    
    indices = np.random.permutation(n_samples)
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    
    return X_train, X_test, y_train, y_test


def plot_loss_curve(losses: List[float], title: str = "Training Loss Curve"):
    """
    Visualize the loss curve during training
    
    Parameters:
    -----------
    losses : List[float]
        Loss values at each iteration
    title : str
        Plot title
    """
    plt.figure(figsize=(10, 6))
    plt.plot(losses, linewidth=2, color='#2E86AB')
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Binary Cross-Entropy Loss', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('loss_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Loss curve saved as 'loss_curve.png'")


def plot_decision_boundary(X: np.ndarray, y: np.ndarray, model: LogisticRegressionScratch, 
                          title: str = "Decision Boundary"):
    """
    Visualize the decision boundary for 2D data
    
    Parameters:
    -----------
    X : np.ndarray
        Features (must be 2D)
    y : np.ndarray
        Labels
    model : LogisticRegressionScratch
        Trained model
    title : str
        Plot title
    """
    if X.shape[1] != 2:
        print("Decision boundary plot only works for 2D features")
        return
    
    plt.figure(figsize=(10, 8))
    
    # Create mesh
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Predict on mesh
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plot decision boundary
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlBu', levels=1)
    
    # Plot data points
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', 
                         edgecolors='black', linewidth=1.5, s=50)
    plt.colorbar(scatter, label='Class')
    
    plt.xlabel('Feature 1', fontsize=12)
    plt.ylabel('Feature 2', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('decision_boundary.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Decision boundary saved as 'decision_boundary.png'")


def compare_with_sklearn(X_train: np.ndarray, y_train: np.ndarray,
                        X_test: np.ndarray, y_test: np.ndarray,
                        custom_model: LogisticRegressionScratch) -> dict:
    """
    Compare custom implementation with scikit-learn
    
    Parameters:
    -----------
    X_train, y_train : Training data
    X_test, y_test : Test data
    custom_model : Trained custom model
    
    Returns:
    --------
    dict
        Comparison results
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    # Train sklearn model
    sklearn_model = LogisticRegression(max_iter=1000, random_state=42)
    sklearn_model.fit(X_train, y_train)
    
    # Predictions
    custom_pred = custom_model.predict(X_test)
    sklearn_pred = sklearn_model.predict(X_test)
    
    # Calculate metrics
    results = {
        'custom': {
            'accuracy': accuracy_score(y_test, custom_pred),
            'precision': precision_score(y_test, custom_pred, zero_division=0),
            'recall': recall_score(y_test, custom_pred, zero_division=0),
            'f1': f1_score(y_test, custom_pred, zero_division=0)
        },
        'sklearn': {
            'accuracy': accuracy_score(y_test, sklearn_pred),
            'precision': precision_score(y_test, sklearn_pred, zero_division=0),
            'recall': recall_score(y_test, sklearn_pred, zero_division=0),
            'f1': f1_score(y_test, sklearn_pred, zero_division=0)
        }
    }
    
    return results


if __name__ == "__main__":
    print("=" * 70)
    print("LOGISTIC REGRESSION FROM SCRATCH - IMPLEMENTATION")
    print("=" * 70)
    
    # 1. Generate dataset
    print("\n[1] Generating synthetic dataset...")
    X, y = generate_dataset(n_samples=1000, n_features=2, random_state=42)
    print(f"✓ Dataset created: {X.shape[0]} samples, {X.shape[1]} features")
    
    # 2. Split data
    print("\n[2] Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"✓ Training set: {X_train.shape[0]} samples")
    print(f"✓ Test set: {X_test.shape[0]} samples")
    
    # 3. Normalize features
    print("\n[3] Normalizing features...")
    X_train_norm, X_test_norm = normalize_features(X_train, X_test)
    print("✓ Features normalized using z-score")
    
    # 4. Train custom model
    print("\n[4] Training custom logistic regression model...")
    model = LogisticRegressionScratch(
        learning_rate=0.1,
        n_iterations=1000,
        verbose=True
    )
    model.fit(X_train_norm, y_train)
    
    # 5. Evaluate model
    print("\n[5] Evaluating model performance...")
    train_accuracy = model.score(X_train_norm, y_train)
    test_accuracy = model.score(X_test_norm, y_test)
    print(f"✓ Training Accuracy: {train_accuracy:.4f}")
    print(f"✓ Test Accuracy: {test_accuracy:.4f}")
    
    # 6. Visualize loss curve
    print("\n[6] Creating visualizations...")
    plot_loss_curve(model.losses, "Logistic Regression - Training Loss Curve")
    plot_decision_boundary(X_test_norm, y_test, model, "Logistic Regression - Decision Boundary")
    
    # 7. Compare with scikit-learn
    print("\n[7] Comparing with scikit-learn implementation...")
    comparison = compare_with_sklearn(X_train_norm, y_train, X_test_norm, y_test, model)
    
    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)
    print(f"\n{'Metric':<15} {'Custom Model':<20} {'Scikit-learn':<20}")
    print("-" * 70)
    for metric in ['accuracy', 'precision', 'recall', 'f1']:
        custom_val = comparison['custom'][metric]
        sklearn_val = comparison['sklearn'][metric]
        print(f"{metric.capitalize():<15} {custom_val:<20.4f} {sklearn_val:<20.4f}")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print("\nModel Parameters:")
    print(f"  - Weights: {model.weights}")
    print(f"  - Bias: {model.bias:.4f}")
    print(f"  - Final Loss: {model.losses[-1]:.4f}")
    print("\nGenerated files:")
    print("  - loss_curve.png")
    print("  - decision_boundary.png")
    print("=" * 70)

