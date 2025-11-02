"""
Dataset loading and preprocessing utilities for cell behavior data.
"""

import os
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple, Optional, Dict


class CellBehaviorDataset(Dataset):
    """
    PyTorch Dataset for cell behavior data.
    Supports both classification and regression tasks.
    """
    
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        """
        Initialize the dataset.
        
        Args:
            features: Input features array (N, D) where N is samples, D is features
            labels: Target labels array (N,) for classification or (N, M) for regression
        """
        self.features = features.astype(np.float32)
        self.labels = labels
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return {
            'features': self.features[idx],
            'labels': self.labels[idx]
        }


def load_synthetic_cell_data(
    n_samples: int = 1000,
    n_features: int = 50,
    n_classes: int = 5,
    task_type: str = 'classification',
    noise_level: float = 0.1,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic cell behavior data for demonstration.
    
    This creates a dataset where cell features (e.g., gene expression)
    predict cell behavior/type. Useful for learning and experimentation.
    
    Args:
        n_samples: Number of samples to generate
        n_features: Number of input features (e.g., gene expression levels)
        n_classes: Number of cell types/behaviors (for classification)
        task_type: 'classification' or 'regression'
        noise_level: Amount of noise to add (0-1)
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (features, labels) as numpy arrays
    """
    np.random.seed(random_state)
    
    # Generate features with some structure
    # Create clusters that correspond to different cell types
    features = np.random.randn(n_samples, n_features)
    
    if task_type == 'classification':
        # Create meaningful clusters for classification
        n_clusters = n_classes
        cluster_centers = np.random.randn(n_clusters, n_features) * 2
        cluster_assignments = np.random.randint(0, n_clusters, n_samples)
        
        # Add cluster structure to features
        for i, cluster_idx in enumerate(cluster_assignments):
            features[i] += cluster_centers[cluster_idx]
            features[i] += np.random.randn(n_features) * noise_level
        
        # Labels are cluster assignments
        labels = cluster_assignments.astype(np.int64)
        
    else:  # regression
        # Create a continuous target from features
        # Use a weighted combination of features + nonlinearity
        weights = np.random.randn(n_features)
        labels = (features @ weights + 
                  0.1 * np.sum(features ** 2, axis=1) + 
                  np.random.randn(n_samples) * noise_level)
        labels = labels.astype(np.float32)
    
    return features, labels


def preprocess_data(
    features: np.ndarray,
    labels: np.ndarray,
    task_type: str = 'classification',
    normalize: bool = True,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42
) -> Dict:
    """
    Preprocess data and create train/val/test splits.
    
    Args:
        features: Input features array
        labels: Target labels array
        task_type: 'classification' or 'regression'
        normalize: Whether to standardize features
        test_size: Fraction of data for test set
        val_size: Fraction of training data for validation
        random_state: Random seed
        
    Returns:
        Dictionary containing:
        - train_dataset, val_dataset, test_dataset: PyTorch datasets
        - scaler: Fitted StandardScaler (if normalize=True)
        - label_encoder: LabelEncoder (for classification)
        - n_classes: Number of classes (for classification)
    """
    # Normalize features
    scaler = None
    if normalize:
        scaler = StandardScaler()
        features = scaler.fit_transform(features)
    
    # Encode labels for classification
    label_encoder = None
    n_classes = None
    if task_type == 'classification':
        label_encoder = LabelEncoder()
        labels = label_encoder.fit_transform(labels)
        n_classes = len(np.unique(labels))
    
    # Split data
    X_temp, X_test, y_temp, y_test = train_test_split(
        features, labels, test_size=test_size, random_state=random_state, 
        stratify=labels if task_type == 'classification' else None
    )
    
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state,
        stratify=y_temp if task_type == 'classification' else None
    )
    
    # Create datasets
    train_dataset = CellBehaviorDataset(X_train, y_train)
    val_dataset = CellBehaviorDataset(X_val, y_val)
    test_dataset = CellBehaviorDataset(X_test, y_test)
    
    return {
        'train_dataset': train_dataset,
        'val_dataset': val_dataset,
        'test_dataset': test_dataset,
        'scaler': scaler,
        'label_encoder': label_encoder,
        'n_classes': n_classes,
        'n_features': features.shape[1]
    }


def create_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    batch_size: int = 32,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders for train, validation, and test sets.
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        test_dataset: Test dataset
        batch_size: Batch size for training
        num_workers: Number of worker processes for data loading
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def load_external_dataset(
    filepath: str,
    feature_columns: Optional[list] = None,
    label_column: str = 'label',
    task_type: str = 'classification'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a dataset from a CSV file.
    
    Args:
        filepath: Path to CSV file
        feature_columns: List of column names to use as features (None = all except label)
        label_column: Name of the label column
        task_type: 'classification' or 'regression'
        
    Returns:
        Tuple of (features, labels) as numpy arrays
    """
    df = pd.read_csv(filepath)
    
    if feature_columns is None:
        feature_columns = [col for col in df.columns if col != label_column]
    
    features = df[feature_columns].values
    labels = df[label_column].values
    
    return features, labels

