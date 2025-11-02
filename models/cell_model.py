"""
Neural network architectures for predicting cell behavior.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict


class CellBehaviorModel(nn.Module):
    """
    Flexible neural network for predicting cell behavior from features.
    Supports both classification and regression tasks.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_sizes: List[int] = [128, 64, 32],
        output_size: int = 1,
        task_type: str = 'classification',
        dropout_rate: float = 0.3,
        use_batch_norm: bool = True,
        activation: str = 'relu'
    ):
        """
        Initialize the model.
        
        Args:
            input_size: Number of input features
            hidden_sizes: List of hidden layer sizes
            output_size: Number of output units (classes for classification, 1 for regression)
            task_type: 'classification' or 'regression'
            dropout_rate: Dropout probability
            use_batch_norm: Whether to use batch normalization
            activation: Activation function ('relu', 'tanh', 'gelu', 'leaky_relu')
        """
        super(CellBehaviorModel, self).__init__()
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.task_type = task_type
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        
        # Select activation function
        activations = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'gelu': nn.GELU(),
            'leaky_relu': nn.LeakyReLU(0.2)
        }
        self.activation = activations.get(activation, nn.ReLU())
        
        # Build layers
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_size))
            
            layers.append(self.activation)
            layers.append(nn.Dropout(dropout_rate))
            
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier uniform initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, input_size)
            
        Returns:
            Output tensor:
            - For classification: (batch_size, output_size) logits
            - For regression: (batch_size, output_size) predictions
        """
        return self.network(x)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Make predictions on input data.
        
        Args:
            x: Input tensor
            
        Returns:
            Predictions:
            - For classification: class probabilities
            - For regression: direct predictions
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
            if self.task_type == 'classification':
                return F.softmax(output, dim=1)
            else:
                return output


def create_model(config: Dict) -> CellBehaviorModel:
    """
    Create a model from a configuration dictionary.
    
    Args:
        config: Dictionary containing model configuration:
            - input_size: Number of input features
            - hidden_sizes: List of hidden layer sizes
            - output_size: Number of output units
            - task_type: 'classification' or 'regression'
            - dropout_rate: Dropout probability
            - use_batch_norm: Whether to use batch normalization
            - activation: Activation function name
            
    Returns:
        Initialized CellBehaviorModel
    """
    return CellBehaviorModel(
        input_size=config['input_size'],
        hidden_sizes=config.get('hidden_sizes', [128, 64, 32]),
        output_size=config['output_size'],
        task_type=config.get('task_type', 'classification'),
        dropout_rate=config.get('dropout_rate', 0.3),
        use_batch_norm=config.get('use_batch_norm', True),
        activation=config.get('activation', 'relu')
    )


def count_parameters(model: nn.Module) -> int:
    """
    Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_summary(model: nn.Module, input_size: int) -> str:
    """
    Generate a summary of the model architecture.
    
    Args:
        model: PyTorch model
        input_size: Size of input features
        
    Returns:
        String summary of the model
    """
    total_params = count_parameters(model)
    
    summary = f"""
Model Summary:
==============
Input size: {input_size}
Task type: {model.task_type}
Output size: {model.output_size}
Hidden layers: {model.hidden_sizes}
Total parameters: {total_params:,}
Dropout rate: {model.dropout_rate}
Batch normalization: {model.use_batch_norm}
Activation: {model.activation.__class__.__name__}
"""
    return summary

