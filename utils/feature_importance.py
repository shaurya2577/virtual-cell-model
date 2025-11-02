"""
Feature importance analysis utilities for cell behavior models.
"""

import torch
import numpy as np
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import seaborn as sns


def compute_gradient_based_importance(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: torch.nn.Module,
    n_samples: Optional[int] = None
) -> np.ndarray:
    """
    Compute feature importance using gradient-based methods.
    
    For each feature, computes the average absolute gradient value
    when backpropagating through the model. Features with larger
    gradients are considered more important.
    
    Args:
        model: Trained PyTorch model
        dataloader: DataLoader with features and labels
        device: Device to run computation on
        criterion: Loss function
        n_samples: Number of samples to use (None = use all)
        
    Returns:
        Array of feature importance scores (higher = more important)
    """
    model.eval()
    model.zero_grad()
    
    feature_gradients = []
    samples_processed = 0
    
    with torch.set_grad_enabled(True):
        for batch in dataloader:
            if n_samples is not None and samples_processed >= n_samples:
                break
                
            features = batch['features'].to(device)
            labels = batch['labels'].to(device)
            features.requires_grad = True
            
            # Forward pass
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Collect gradients
            grad = features.grad.abs().mean(dim=0).cpu().numpy()
            feature_gradients.append(grad)
            
            samples_processed += len(features)
    
    # Average across all samples
    importance = np.mean(feature_gradients, axis=0)
    
    return importance


def compute_permutation_importance(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    metric_fn: callable,
    baseline_score: Optional[float] = None,
    n_samples: Optional[int] = None,
    n_permutations: int = 5
) -> np.ndarray:
    """
    Compute feature importance using permutation importance.
    
    For each feature, randomly permutes its values and measures
    the drop in model performance. Larger drops indicate more
    important features.
    
    Args:
        model: Trained PyTorch model
        dataloader: DataLoader with features and labels
        device: Device to run computation on
        metric_fn: Function that takes (predictions, targets) and returns a score
        baseline_score: Baseline score (None = compute from model)
        n_samples: Number of samples to use (None = use all)
        n_permutations: Number of random permutations per feature
        
    Returns:
        Array of feature importance scores (higher = more important)
    """
    model.eval()
    
    # Collect all data first
    all_features = []
    all_labels = []
    samples_processed = 0
    
    with torch.no_grad():
        for batch in dataloader:
            if n_samples is not None and samples_processed >= n_samples:
                break
            all_features.append(batch['features'].cpu().numpy())
            all_labels.append(batch['labels'].cpu().numpy())
            samples_processed += len(batch['features'])
    
    features = np.concatenate(all_features)
    labels = np.concatenate(all_labels)
    n_features = features.shape[1]
    
    # Compute baseline score
    if baseline_score is None:
        features_tensor = torch.FloatTensor(features).to(device)
        labels_tensor = torch.LongTensor(labels).to(device)
        with torch.no_grad():
            predictions = model(features_tensor)
            if predictions.dim() > 1 and predictions.size(1) > 1:
                predictions = predictions.argmax(dim=1)
            baseline_score = metric_fn(predictions.cpu().numpy(), labels)
    
    # Compute importance for each feature
    importance_scores = []
    
    for feature_idx in range(n_features):
        permutation_scores = []
        
        for _ in range(n_permutations):
            # Permute feature
            permuted_features = features.copy()
            np.random.shuffle(permuted_features[:, feature_idx])
            
            # Evaluate model
            features_tensor = torch.FloatTensor(permuted_features).to(device)
            with torch.no_grad():
                predictions = model(features_tensor)
                if predictions.dim() > 1 and predictions.size(1) > 1:
                    predictions = predictions.argmax(dim=1)
            
            score = metric_fn(predictions.cpu().numpy(), labels)
            permutation_scores.append(baseline_score - score)  # Drop in performance
        
        importance_scores.append(np.mean(permutation_scores))
    
    return np.array(importance_scores)


def plot_feature_importance(
    importance_scores: np.ndarray,
    feature_names: Optional[List[str]] = None,
    top_k: Optional[int] = None,
    save_path: Optional[str] = None
):
    """
    Plot feature importance scores.
    
    Args:
        importance_scores: Array of importance scores
        feature_names: Optional list of feature names
        top_k: Number of top features to display (None = show all)
        save_path: Path to save the plot (optional)
    """
    if feature_names is None:
        feature_names = [f'Feature {i}' for i in range(len(importance_scores))]
    
    # Get top k features
    if top_k is not None:
        top_indices = np.argsort(importance_scores)[-top_k:][::-1]
        importance_scores = importance_scores[top_indices]
        feature_names = [feature_names[i] for i in top_indices]
    
    # Plot
    plt.figure(figsize=(10, max(6, len(feature_names) * 0.3)))
    sns.barplot(x=importance_scores, y=feature_names, palette='viridis')
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title('Feature Importance', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        import os
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()

