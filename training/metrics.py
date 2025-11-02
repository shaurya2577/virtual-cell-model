"""
Metrics for evaluating cell behavior models.
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)
from typing import Dict, Optional, Tuple


class MetricsTracker:
    """
    Tracks and computes metrics during training and evaluation.
    """
    
    def __init__(self, task_type: str = 'classification'):
        """
        Initialize metrics tracker.
        
        Args:
            task_type: 'classification' or 'regression'
        """
        self.task_type = task_type
        self.reset()
    
    def reset(self):
        """Reset all accumulated metrics."""
        self.predictions = []
        self.targets = []
        self.losses = []
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        loss: Optional[float] = None
    ):
        """
        Update metrics with a batch of predictions.
        
        Args:
            predictions: Model predictions
            targets: True labels
            loss: Loss value for this batch (optional)
        """
        # Convert to numpy (detach first to remove gradient tracking)
        if isinstance(predictions, torch.Tensor):
            if self.task_type == 'classification':
                # Get predicted classes
                pred_classes = predictions.argmax(dim=1).detach().cpu().numpy()
            else:
                # For regression, squeeze to match target shape
                pred_classes = predictions.squeeze().detach().cpu().numpy()
            predictions_np = pred_classes
        else:
            predictions_np = predictions
        
        if isinstance(targets, torch.Tensor):
            targets_np = targets.detach().cpu().numpy()
        else:
            targets_np = targets
        
        self.predictions.append(predictions_np)
        self.targets.append(targets_np)
        
        if loss is not None:
            self.losses.append(loss)
    
    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics from accumulated predictions.
        
        Returns:
            Dictionary of metric names and values
        """
        # Concatenate all predictions and targets
        y_pred = np.concatenate(self.predictions)
        y_true = np.concatenate(self.targets)
        
        metrics = {}
        
        if self.task_type == 'classification':
            # Classification metrics
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            metrics['precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            
            # Per-class metrics
            precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
            recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
            f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
            
            for i, (p, r, f) in enumerate(zip(precision_per_class, recall_per_class, f1_per_class)):
                metrics[f'precision_class_{i}'] = p
                metrics[f'recall_class_{i}'] = r
                metrics[f'f1_class_{i}'] = f
        
        else:  # regression
            # Regression metrics
            metrics['mse'] = mean_squared_error(y_true, y_pred)
            metrics['mae'] = mean_absolute_error(y_true, y_pred)
            metrics['rmse'] = np.sqrt(metrics['mse'])
            metrics['r2'] = r2_score(y_true, y_pred)
        
        # Average loss if available
        if self.losses:
            metrics['avg_loss'] = np.mean(self.losses)
        
        return metrics
    
    def get_confusion_matrix(self) -> np.ndarray:
        """
        Get confusion matrix (classification only).
        
        Returns:
            Confusion matrix as numpy array
        """
        if self.task_type != 'classification':
            raise ValueError("Confusion matrix only available for classification tasks")
        
        y_pred = np.concatenate(self.predictions)
        y_true = np.concatenate(self.targets)
        
        return confusion_matrix(y_true, y_pred)
    
    def get_classification_report(self, class_names: Optional[list] = None) -> str:
        """
        Get detailed classification report (classification only).
        
        Args:
            class_names: Optional list of class names
            
        Returns:
            Classification report as string
        """
        if self.task_type != 'classification':
            raise ValueError("Classification report only available for classification tasks")
        
        y_pred = np.concatenate(self.predictions)
        y_true = np.concatenate(self.targets)
        
        return classification_report(y_true, y_pred, target_names=class_names)


def compute_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    task_type: str = 'classification'
) -> Dict[str, float]:
    """
    Compute metrics for a batch of predictions.
    
    Args:
        predictions: Model predictions
        targets: True labels
        task_type: 'classification' or 'regression'
        
    Returns:
        Dictionary of metric values
    """
    tracker = MetricsTracker(task_type=task_type)
    tracker.update(predictions, targets)
    return tracker.compute()

