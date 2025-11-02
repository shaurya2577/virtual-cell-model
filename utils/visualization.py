"""
Visualization utilities for training and evaluation.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import List, Dict, Optional
import os


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    train_metrics: Optional[Dict[str, List[float]]] = None,
    val_metrics: Optional[Dict[str, List[float]]] = None,
    save_path: Optional[str] = None,
    task_type: str = 'classification',
    show: bool = False
):
    """
    Plot training curves for loss and metrics.
    
    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        train_metrics: Dictionary of training metrics (e.g., {'accuracy': [...], 'f1': [...]})
        val_metrics: Dictionary of validation metrics
        save_path: Path to save the plot (optional)
        task_type: 'classification' or 'regression'
    """
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(train_losses) + 1)
    
    # Plot loss
    axes[0].plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Plot metrics
    if task_type == 'classification' and train_metrics and val_metrics:
        if 'accuracy' in train_metrics and 'accuracy' in val_metrics:
            axes[1].plot(epochs, train_metrics['accuracy'], 'b-', label='Train Accuracy', linewidth=2)
            axes[1].plot(epochs, val_metrics['accuracy'], 'r-', label='Val Accuracy', linewidth=2)
            axes[1].set_ylabel('Accuracy', fontsize=12)
        
        if 'f1' in train_metrics and 'f1' in val_metrics:
            ax2 = axes[1].twinx()
            ax2.plot(epochs, train_metrics['f1'], 'b--', label='Train F1', linewidth=2, alpha=0.7)
            ax2.plot(epochs, val_metrics['f1'], 'r--', label='Val F1', linewidth=2, alpha=0.7)
            ax2.set_ylabel('F1 Score', fontsize=12)
            ax2.legend(loc='upper right', fontsize=10)
        
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_title('Training and Validation Metrics', fontsize=14, fontweight='bold')
        axes[1].legend(loc='upper left', fontsize=11)
        axes[1].grid(True, alpha=0.3)
    
    elif task_type == 'regression' and train_metrics and val_metrics:
        if 'r2' in train_metrics and 'r2' in val_metrics:
            axes[1].plot(epochs, train_metrics['r2'], 'b-', label='Train R²', linewidth=2)
            axes[1].plot(epochs, val_metrics['r2'], 'r-', label='Val R²', linewidth=2)
            axes[1].set_ylabel('R² Score', fontsize=12)
            axes[1].set_xlabel('Epoch', fontsize=12)
            axes[1].set_title('Training and Validation Metrics', fontsize=14, fontweight='bold')
            axes[1].legend(fontsize=11)
            axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    normalize: bool = True,
    show: bool = False
):
    """
    Plot confusion matrix for classification results.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Optional list of class names
        save_path: Path to save the plot (optional)
        normalize: Whether to normalize the confusion matrix
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='.2f' if normalize else 'd',
        cmap='Blues',
        xticklabels=class_names or range(len(cm)),
        yticklabels=class_names or range(len(cm)),
        cbar_kws={'label': 'Normalized Frequency' if normalize else 'Count'}
    )
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_predictions_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[str] = None,
    show: bool = False
):
    """
    Plot predictions vs actual values for regression tasks.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        save_path: Path to save the plot (optional)
    """
    plt.figure(figsize=(8, 8))
    
    # Scatter plot
    plt.scatter(y_true, y_pred, alpha=0.6, s=50)
    
    # Perfect prediction line
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Values', fontsize=12)
    plt.ylabel('Predicted Values', fontsize=12)
    plt.title('Predictions vs Actual Values', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    # Add R² score
    from sklearn.metrics import r2_score
    r2 = r2_score(y_true, y_pred)
    plt.text(0.05, 0.95, f'R² = {r2:.3f}', transform=plt.gca().transAxes,
             fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()

