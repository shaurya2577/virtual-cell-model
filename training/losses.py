"""
Loss functions for training cell behavior models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    Paper: "Focal Loss for Dense Object Detection" by Lin et al.
    Helps focus learning on hard examples.
    """
    
    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0):
        """
        Initialize Focal Loss.
        
        Args:
            alpha: Weighting factor for each class (tensor of size num_classes)
            gamma: Focusing parameter (higher = more focus on hard examples)
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            inputs: Predicted logits (batch_size, num_classes)
            targets: True class indices (batch_size,)
            
        Returns:
            Scalar loss value
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


class LabelSmoothingLoss(nn.Module):
    """
    Label smoothing loss for regularization.
    Helps prevent overconfident predictions.
    """
    
    def __init__(self, smoothing: float = 0.1, num_classes: Optional[int] = None):
        """
        Initialize label smoothing loss.
        
        Args:
            smoothing: Smoothing parameter (0 = no smoothing, 1 = uniform)
            num_classes: Number of classes (required if targets are not provided)
        """
        super(LabelSmoothingLoss, self).__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute label smoothing loss.
        
        Args:
            inputs: Predicted logits (batch_size, num_classes)
            targets: True class indices (batch_size,)
            
        Returns:
            Scalar loss value
        """
        num_classes = inputs.size(1) if self.num_classes is None else self.num_classes
        
        # Create smoothed targets
        confidence = 1.0 - self.smoothing
        smooth_value = self.smoothing / (num_classes - 1)
        
        one_hot = torch.zeros_like(inputs)
        one_hot.fill_(smooth_value)
        one_hot.scatter_(1, targets.unsqueeze(1), confidence)
        
        log_probs = F.log_softmax(inputs, dim=1)
        loss = -torch.sum(one_hot * log_probs, dim=1).mean()
        
        return loss


def get_loss_function(
    loss_name: str = 'cross_entropy',
    task_type: str = 'classification',
    **kwargs
) -> nn.Module:
    """
    Get a loss function by name.
    
    Args:
        loss_name: Name of the loss function:
            - 'cross_entropy': Standard cross-entropy (classification)
            - 'mse': Mean squared error (regression)
            - 'focal': Focal loss (classification)
            - 'label_smoothing': Label smoothing loss (classification)
            - 'mae': Mean absolute error (regression)
            - 'huber': Huber loss (regression)
        task_type: 'classification' or 'regression'
        **kwargs: Additional arguments for the loss function
        
    Returns:
        Loss function module
    """
    if task_type == 'classification':
        if loss_name == 'cross_entropy':
            return nn.CrossEntropyLoss(weight=kwargs.get('class_weights'))
        elif loss_name == 'focal':
            return FocalLoss(
                alpha=kwargs.get('alpha'),
                gamma=kwargs.get('gamma', 2.0)
            )
        elif loss_name == 'label_smoothing':
            return LabelSmoothingLoss(
                smoothing=kwargs.get('smoothing', 0.1),
                num_classes=kwargs.get('num_classes')
            )
        else:
            raise ValueError(f"Unknown classification loss: {loss_name}")
    
    else:  # regression
        if loss_name == 'mse':
            return nn.MSELoss()
        elif loss_name == 'mae':
            return nn.L1Loss()
        elif loss_name == 'huber':
            return nn.HuberLoss(delta=kwargs.get('delta', 1.0))
        else:
            raise ValueError(f"Unknown regression loss: {loss_name}")

