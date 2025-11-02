# Virtual Cell Model - Machine Learning Project

A supervised learning project for predicting cell behavior from features, with a focus on understanding model training processes.

## Project Overview

This project implements a complete machine learning pipeline for training models that predict cell behavior from input features. It's designed as an educational tool to help understand:

- Forward and backward passes in neural networks
- Loss functions and their selection
- Optimizer mechanics (momentum, adaptive learning rates)
- Overfitting detection and mitigation
- Hyperparameter impact on training
- Best practices for experiment reproducibility

## Features

- **Flexible Model Architecture**: Configurable neural networks with batch normalization and dropout
- **Multiple Training Options**: Support for different optimizers (Adam, AdamW, SGD), learning rate schedulers, and loss functions
- **Comprehensive Monitoring**: TensorBoard integration for real-time visualization
- **Early Stopping**: Automatic stopping based on validation metrics
- **Checkpointing**: Save and resume training from checkpoints
- **Evaluation Tools**: Built-in metrics and visualization for classification and regression tasks
- **Synthetic Data**: Generate synthetic cell behavior datasets for experimentation

## Installation

1. Clone this repository or navigate to the project directory:
```bash
cd "virtual cell model"
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### Using Synthetic Data (Recommended for Learning)

Train a model on synthetic data to get started quickly:

```bash
python main.py --use_synthetic --task_type classification --n_samples 1000 --n_features 50 --n_classes 5
```

For regression:
```bash
python main.py --use_synthetic --task_type regression --n_samples 1000 --n_features 50
```

### Using External Datasets

If you have a CSV file with features and labels:

```bash
python main.py --data_path path/to/your/data.csv --task_type classification
```

The CSV should have:
- Feature columns (automatically detected as all columns except the label column)
- A label column (default name: 'label', can be specified with `--label_column`)

### Using Configuration Files

Create custom training configurations:

```bash
python main.py --config configs/my_config.yaml
```

See `configs/default_config.yaml` for an example configuration file.

## Project Structure

```
virtual-cell-model/
├── data/
│   ├── raw/           # Original datasets
│   ├── processed/      # Preprocessed data
│   └── datasets.py     # Dataset loading utilities
├── models/
│   ├── __init__.py
│   └── cell_model.py   # Model architecture definitions
├── training/
│   ├── __init__.py
│   ├── trainer.py      # Main training loop
│   ├── losses.py       # Custom loss functions
│   └── metrics.py      # Evaluation metrics
├── utils/
│   ├── __init__.py
│   ├── visualization.py
│   └── config.py       # Configuration management
├── notebooks/
│   └── exploration.ipynb  # Data exploration
├── experiments/
│   └── .gitkeep        # Track experiment runs
├── checkpoints/
│   └── .gitkeep        # Saved model checkpoints
├── configs/
│   └── default_config.yaml
├── requirements.txt
├── README.md
└── main.py             # Entry point for training
```

## Configuration Options

### Model Architecture
- `hidden_sizes`: List of hidden layer sizes (e.g., `[128, 64, 32]`)
- `dropout_rate`: Dropout probability (0.0 to 1.0)
- `use_batch_norm`: Enable batch normalization
- `activation`: Activation function ('relu', 'tanh', 'gelu', 'leaky_relu')

### Training Parameters
- `optimizer`: 'adam', 'adamw', or 'sgd'
- `learning_rate`: Initial learning rate
- `weight_decay`: L2 regularization strength
- `scheduler`: Learning rate scheduler ('step', 'cosine', 'plateau', or null)
- `loss`: Loss function ('cross_entropy', 'focal', 'label_smoothing', 'mse', 'mae', 'huber')
- `num_epochs`: Maximum number of training epochs
- `early_stopping_patience`: Early stopping patience (None to disable)
- `monitor_metric`: Metric to monitor for best model selection
- `max_grad_norm`: Gradient clipping threshold

## Training Concepts Explained

### Loss Functions

- **Cross Entropy**: Standard loss for classification
- **Focal Loss**: Addresses class imbalance by focusing on hard examples
- **Label Smoothing**: Regularization technique to prevent overconfident predictions
- **MSE/MAE**: Standard regression losses
- **Huber Loss**: Robust to outliers

### Optimizers

- **Adam**: Adaptive learning rates, good default choice
- **AdamW**: Adam with improved weight decay
- **SGD**: Stochastic gradient descent with momentum

### Learning Rate Schedulers

- **Step**: Reduces LR by factor at fixed intervals
- **Cosine**: Smooth cosine annealing schedule
- **Plateau**: Reduces LR when validation metric plateaus

## Monitoring Training

### TensorBoard

View training progress in real-time:

```bash
tensorboard --logdir experiments
```

Then open `http://localhost:6006` in your browser.

### Output Files

After training, check the `experiments/` directory for:
- `training_curves.png`: Training and validation curves
- `confusion_matrix.png`: Confusion matrix (classification)
- `predictions_vs_actual.png`: Prediction scatter plot (regression)
- `checkpoints/best_model.pth`: Best model checkpoint
- `checkpoints/latest_model.pth`: Latest model checkpoint

## Example Experiments

### Experiment 1: Basic Training
```bash
python main.py --use_synthetic --n_samples 1000 --n_features 50 --n_classes 5
```

### Experiment 2: Different Optimizers
Create `configs/adamw_config.yaml`:
```yaml
optimizer: adamw
learning_rate: 0.001
weight_decay: 0.01
```

Run:
```bash
python main.py --config configs/adamw_config.yaml --use_synthetic
```

### Experiment 3: Regression Task
```bash
python main.py --use_synthetic --task_type regression --n_samples 2000 --n_features 100
```

## Extending the Project

### Adding New Loss Functions

1. Add your loss class to `training/losses.py`
2. Register it in `get_loss_function()` function
3. Use it in your config: `loss: your_loss_name`

### Adding New Model Architectures

1. Create your model class in `models/cell_model.py` or a new file
2. Implement `forward()` method
3. Update `create_model()` to support your architecture

### Loading Real Datasets

Use `load_external_dataset()` in `data/datasets.py` or create custom loaders following the same pattern.

### Feature Importance Analysis

After training, analyze which features are most important:

```python
from utils.feature_importance import compute_gradient_based_importance, plot_feature_importance
from torch.utils.data import DataLoader

# Compute importance
importance = compute_gradient_based_importance(
    model=trained_model,
    dataloader=test_loader,
    device=device,
    criterion=loss_function
)

# Visualize top features
plot_feature_importance(importance, top_k=20)
```

## Troubleshooting

### CUDA Out of Memory
- Reduce batch size: `batch_size: 16` in config
- Reduce model size: smaller `hidden_sizes`
- Use gradient accumulation: `gradient_accumulation_steps: 4` in config (effectively multiplies batch size)

### Training Not Converging
- Check learning rate (try lower values like 1e-4)
- Verify data preprocessing (normalization)
- Check for data leakage or incorrect splits

### Overfitting
- Increase dropout rate
- Add weight decay
- Use early stopping
- Reduce model capacity

## License

This project is designed for educational purposes. Feel free to modify and extend it for your learning and research.

## Contributing

This is an independent research project. Feel free to fork and adapt for your own learning!

