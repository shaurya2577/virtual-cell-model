"""
Main entry point for training virtual cell behavior models.
"""

import argparse
import torch
import os
from pathlib import Path

from data.datasets import (
    load_synthetic_cell_data,
    preprocess_data,
    create_dataloaders
)
from models.cell_model import create_model, get_model_summary
from training.trainer import Trainer
from utils.config import load_config
from utils.visualization import plot_training_curves, plot_confusion_matrix, plot_predictions_vs_actual
from training.metrics import MetricsTracker


def main():
    parser = argparse.ArgumentParser(description='Train a virtual cell behavior model')
    parser.add_argument('--config', type=str, default='configs/default_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data_path', type=str, default=None,
                       help='Path to external dataset (CSV format)')
    parser.add_argument('--use_synthetic', action='store_true',
                       help='Use synthetic data for demonstration')
    parser.add_argument('--n_samples', type=int, default=1000,
                       help='Number of synthetic samples to generate')
    parser.add_argument('--n_features', type=int, default=50,
                       help='Number of input features')
    parser.add_argument('--n_classes', type=int, default=5,
                       help='Number of classes (for classification)')
    parser.add_argument('--task_type', type=str, choices=['classification', 'regression'],
                       default='classification', help='Task type')
    parser.add_argument('--output_dir', type=str, default='experiments',
                       help='Directory to save experiment outputs')
    
    args = parser.parse_args()
    
    # Load configuration
    config_path = args.config
    if os.path.exists(config_path):
        config = load_config(config_path)
        print(f"Loaded configuration from {config_path}")
    else:
        print(f"Config file not found: {config_path}")
        print("Using default configuration")
        config = get_default_config(
            task_type=args.task_type,
            n_classes=args.n_classes,
            n_features=args.n_features
        )
    
    # Override config with command line arguments
    if args.task_type:
        config['task_type'] = args.task_type
    if args.output_dir:
        config['output_dir'] = args.output_dir
    
    # Set random seeds for reproducibility
    torch.manual_seed(config.get('random_seed', 42))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.get('random_seed', 42))
    
    # Load or generate data
    print("\n" + "=" * 60)
    print("Loading Data")
    print("=" * 60)
    
    if args.use_synthetic or args.data_path is None:
        print("Generating synthetic cell behavior data...")
        features, labels = load_synthetic_cell_data(
            n_samples=args.n_samples,
            n_features=args.n_features,
            n_classes=args.n_classes if args.task_type == 'classification' else None,
            task_type=args.task_type,
            noise_level=config.get('noise_level', 0.1),
            random_state=config.get('random_seed', 42)
        )
        print(f"Generated {len(features)} samples with {features.shape[1]} features")
    else:
        from data.datasets import load_external_dataset
        print(f"Loading dataset from {args.data_path}...")
        features, labels = load_external_dataset(
            filepath=args.data_path,
            task_type=args.task_type
        )
        print(f"Loaded {len(features)} samples with {features.shape[1]} features")
    
    # Preprocess data
    print("\nPreprocessing data...")
    data_info = preprocess_data(
        features=features,
        labels=labels,
        task_type=config['task_type'],
        normalize=config.get('normalize', True),
        test_size=config.get('test_size', 0.2),
        val_size=config.get('val_size', 0.1),
        random_state=config.get('random_seed', 42)
    )
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset=data_info['train_dataset'],
        val_dataset=data_info['val_dataset'],
        test_dataset=data_info['test_dataset'],
        batch_size=config.get('batch_size', 32),
        num_workers=config.get('num_workers', 0)
    )
    
    # Create model
    print("\n" + "=" * 60)
    print("Creating Model")
    print("=" * 60)
    
    model_config = {
        'input_size': data_info['n_features'],
        'output_size': data_info['n_classes'] if config['task_type'] == 'classification' else 1,
        'task_type': config['task_type'],
        'hidden_sizes': config.get('hidden_sizes', [128, 64, 32]),
        'dropout_rate': config.get('dropout_rate', 0.3),
        'use_batch_norm': config.get('use_batch_norm', True),
        'activation': config.get('activation', 'relu')
    }
    
    model = create_model(model_config)
    
    # Print model summary
    print(get_model_summary(model, data_info['n_features']))
    
    # Create trainer
    print("\n" + "=" * 60)
    print("Training Configuration")
    print("=" * 60)
    
    # Set default loss based on task type and validate config loss
    default_loss = 'cross_entropy' if config['task_type'] == 'classification' else 'mse'
    config_loss = config.get('loss', default_loss)
    
    # Validate loss matches task type, use default if incompatible
    classification_losses = ['cross_entropy', 'focal', 'label_smoothing']
    regression_losses = ['mse', 'mae', 'huber']
    
    if config['task_type'] == 'classification' and config_loss not in classification_losses:
        print(f"Warning: Loss '{config_loss}' is not valid for classification. Using '{default_loss}' instead.")
        config_loss = default_loss
    elif config['task_type'] == 'regression' and config_loss not in regression_losses:
        print(f"Warning: Loss '{config_loss}' is not valid for regression. Using '{default_loss}' instead.")
        config_loss = default_loss
    
    trainer_config = {
        'task_type': config['task_type'],
        'optimizer': config.get('optimizer', 'adam'),
        'learning_rate': config.get('learning_rate', 1e-3),
        'weight_decay': config.get('weight_decay', 0.0),
        'scheduler': config.get('scheduler', None),
        'loss': config_loss,
        'early_stopping_patience': config.get('early_stopping_patience', None),
        'monitor_metric': config.get('monitor_metric', 'loss'),
        'max_grad_norm': config.get('max_grad_norm', None),
        **{k: v for k, v in config.items() if k.startswith('scheduler_') or k.startswith('loss_')}
    }
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=trainer_config,
        checkpoint_dir=os.path.join(config.get('output_dir', 'experiments'), 'checkpoints'),
        experiment_dir=config.get('output_dir', 'experiments')
    )
    
    # Train model
    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)
    
    trainer.train(num_epochs=config.get('num_epochs', 50))
    
    # Evaluate on test set
    print("\n" + "=" * 60)
    print("Evaluating on Test Set")
    print("=" * 60)
    
    model.eval()
    test_tracker = MetricsTracker(task_type=config['task_type'])
    
    device = trainer.device
    criterion = trainer.criterion
    
    with torch.no_grad():
        for batch in test_loader:
            features = batch['features'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(features)
            
            # For regression, squeeze outputs to match label shape if needed
            if config['task_type'] == 'regression' and outputs.dim() > 1 and outputs.size(1) == 1:
                outputs = outputs.squeeze(-1)
            
            loss = criterion(outputs, labels)
            
            test_tracker.update(outputs, labels, loss.item())
    
    test_metrics = test_tracker.compute()
    
    print("\nTest Set Results:")
    if config['task_type'] == 'classification':
        print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"  Precision: {test_metrics['precision']:.4f}")
        print(f"  Recall: {test_metrics['recall']:.4f}")
        print(f"  F1 Score: {test_metrics['f1']:.4f}")
    else:
        print(f"  MSE: {test_metrics['mse']:.4f}")
        print(f"  MAE: {test_metrics['mae']:.4f}")
        print(f"  RMSE: {test_metrics['rmse']:.4f}")
        print(f"  R²: {test_metrics['r2']:.4f}")
    
    # Visualization
    print("\n" + "=" * 60)
    print("Generating Visualizations")
    print("=" * 60)
    
    # Training curves
    plot_training_curves(
        train_losses=trainer.train_losses,
        val_losses=trainer.val_losses,
        train_metrics=_extract_metrics(trainer.train_metrics, config['task_type']),
        val_metrics=_extract_metrics(trainer.val_metrics, config['task_type']),
        save_path=os.path.join(config.get('output_dir', 'experiments'), 'training_curves.png'),
        task_type=config['task_type']
    )
    
    # Task-specific visualizations
    if config['task_type'] == 'classification':
        y_pred = test_tracker.predictions
        y_true = test_tracker.targets
        if len(y_pred) > 0:
            import numpy as np
            y_pred_flat = np.concatenate(y_pred)
            y_true_flat = np.concatenate(y_true)
            
            plot_confusion_matrix(
                y_true=y_true_flat,
                y_pred=y_pred_flat,
                save_path=os.path.join(config.get('output_dir', 'experiments'), 'confusion_matrix.png')
            )
    else:
        y_pred = test_tracker.predictions
        y_true = test_tracker.targets
        if len(y_pred) > 0:
            import numpy as np
            y_pred_flat = np.concatenate(y_pred)
            y_true_flat = np.concatenate(y_true)
            
            plot_predictions_vs_actual(
                y_true=y_true_flat,
                y_pred=y_pred_flat,
                save_path=os.path.join(config.get('output_dir', 'experiments'), 'predictions_vs_actual.png')
            )
    
    print("\nTraining and evaluation completed!")
    print(f"Results saved to: {config.get('output_dir', 'experiments')}")


def get_default_config(task_type: str = 'classification', n_classes: int = 5, n_features: int = 50) -> dict:
    """Get default configuration."""
    return {
        'task_type': task_type,
        'random_seed': 42,
        'normalize': True,
        'test_size': 0.2,
        'val_size': 0.1,
        'batch_size': 32,
        'num_workers': 0,
        'hidden_sizes': [128, 64, 32],
        'dropout_rate': 0.3,
        'use_batch_norm': True,
        'activation': 'relu',
        'optimizer': 'adam',
        'learning_rate': 1e-3,
        'weight_decay': 0.0,
        'scheduler': None,
        'loss': 'cross_entropy',
        'num_epochs': 50,
        'early_stopping_patience': 10,
        'monitor_metric': 'loss',
        'max_grad_norm': 1.0,
        'output_dir': 'experiments',
        'noise_level': 0.1
    }


def _extract_metrics(metrics_list: list, task_type: str) -> dict:
    """Extract metric lists from list of metric dictionaries."""
    result = {}
    if not metrics_list:
        return result
    
    if task_type == 'classification':
        result['accuracy'] = [m.get('accuracy', 0) for m in metrics_list]
        result['f1'] = [m.get('f1', 0) for m in metrics_list]
    else:
        result['mse'] = [m.get('mse', 0) for m in metrics_list]
        result['r2'] = [m.get('r2', 0) for m in metrics_list]
    
    return result


if __name__ == '__main__':
    main()

