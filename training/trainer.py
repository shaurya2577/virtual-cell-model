"""
Training utilities for virtual cell models.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Optional, Callable
from tqdm import tqdm
import numpy as np

from .metrics import MetricsTracker
from .losses import get_loss_function


class Trainer:
    """
    Main trainer class for cell behavior models.
    Handles training loops, validation, checkpointing, and monitoring.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict,
        device: Optional[torch.device] = None,
        checkpoint_dir: str = 'checkpoints',
        experiment_dir: str = 'experiments'
    ):
        """
        Initialize the trainer.
        
        Args:
            model: PyTorch model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Training configuration dictionary
            device: Device to train on (default: cuda if available)
            checkpoint_dir: Directory to save checkpoints
            experiment_dir: Directory to save experiment logs
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.checkpoint_dir = checkpoint_dir
        self.experiment_dir = experiment_dir
        
        # Create directories
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(experiment_dir, exist_ok=True)
        
        # Setup optimizer
        self.optimizer = self._create_optimizer()
        
        # Setup loss function (use appropriate default based on task type)
        task_type = config.get('task_type', 'classification')
        default_loss = 'cross_entropy' if task_type == 'classification' else 'mse'
        config_loss = config.get('loss', default_loss)
        
        # Validate loss matches task type, use default if incompatible
        classification_losses = ['cross_entropy', 'focal', 'label_smoothing']
        regression_losses = ['mse', 'mae', 'huber']
        
        if task_type == 'classification' and config_loss not in classification_losses:
            config_loss = default_loss
        elif task_type == 'regression' and config_loss not in regression_losses:
            config_loss = default_loss
        
        self.criterion = get_loss_function(
            loss_name=config_loss,
            task_type=task_type,
            **config.get('loss_kwargs', {})
        )
        
        # Setup learning rate scheduler
        self.scheduler = self._create_scheduler()
        
        # Setup TensorBoard writer
        self.writer = SummaryWriter(log_dir=experiment_dir)
        
        # Training state
        self.current_epoch = 0
        self.best_val_metric = float('inf') if config.get('task_type') == 'regression' else 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        self.train_losses = []
        self.val_losses = []
        self.train_metrics = []
        self.val_metrics = []
        
        # Early stopping
        self.early_stopping_patience = config.get('early_stopping_patience', None)
        self.monitor_metric = config.get('monitor_metric', 'loss')
        
        # Gradient accumulation
        self.gradient_accumulation_steps = config.get('gradient_accumulation_steps', 1)
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer based on configuration."""
        optimizer_name = self.config.get('optimizer', 'adam').lower()
        learning_rate = self.config.get('learning_rate', 1e-3)
        weight_decay = self.config.get('weight_decay', 0.0)
        
        if optimizer_name == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
                betas=self.config.get('betas', (0.9, 0.999))
            )
        elif optimizer_name == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
                momentum=self.config.get('momentum', 0.9),
                nesterov=self.config.get('nesterov', False)
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    def _create_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler based on configuration."""
        scheduler_name = self.config.get('scheduler', None)
        
        if scheduler_name is None:
            return None
        
        scheduler_name = scheduler_name.lower()
        
        if scheduler_name == 'step':
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.get('scheduler_step_size', 10),
                gamma=self.config.get('scheduler_gamma', 0.1)
            )
        elif scheduler_name == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.get('scheduler_t_max', 100),
                eta_min=self.config.get('scheduler_eta_min', 0)
            )
        elif scheduler_name == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min' if self.config.get('task_type') == 'regression' else 'max',
                factor=self.config.get('scheduler_factor', 0.5),
                patience=self.config.get('scheduler_patience', 5),
                verbose=True
            )
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_name}")
    
    def train_epoch(self) -> Dict:
        """
        Train for one epoch.
        
        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        metrics_tracker = MetricsTracker(task_type=self.config.get('task_type', 'classification'))
        
        # Zero gradients at start of epoch
        self.optimizer.zero_grad()
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch + 1} [Train]')
        
        for batch_idx, batch in enumerate(pbar):
            features = batch['features'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(features)
            
            # For regression, squeeze outputs to match label shape if needed
            if self.config.get('task_type') == 'regression' and outputs.dim() > 1 and outputs.size(1) == 1:
                outputs = outputs.squeeze(-1)
            
            # Compute loss (normalize by accumulation steps)
            loss = self.criterion(outputs, labels)
            loss = loss / self.gradient_accumulation_steps
            
            # Backward pass
            loss.backward()
            
            # Update weights only after accumulating gradients
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                # Gradient clipping
                max_grad_norm = self.config.get('max_grad_norm', None)
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                
                # Update weights
                self.optimizer.step()
                self.optimizer.zero_grad()
            
            # Track metrics (scale loss back for logging)
            metrics_tracker.update(outputs, labels, loss.item() * self.gradient_accumulation_steps)
            
            # Update progress bar
            current_loss = loss.item() * self.gradient_accumulation_steps
            pbar.set_postfix({'loss': f'{current_loss:.4f}'})
        
        # Handle remaining gradients if batch count doesn't divide evenly
        if len(self.train_loader) % self.gradient_accumulation_steps != 0:
            max_grad_norm = self.config.get('max_grad_norm', None)
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
            self.optimizer.step()
            self.optimizer.zero_grad()
        
        # Compute epoch metrics
        metrics = metrics_tracker.compute()
        metrics['loss'] = metrics.get('avg_loss', 0.0)
        
        return metrics
    
    def validate(self) -> Dict:
        """
        Validate the model on validation set.
        
        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        metrics_tracker = MetricsTracker(task_type=self.config.get('task_type', 'classification'))
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Epoch {self.current_epoch + 1} [Val]')
            
            for batch in pbar:
                features = batch['features'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                outputs = self.model(features)
                
                # For regression, squeeze outputs to match label shape if needed
                if self.config.get('task_type') == 'regression' and outputs.dim() > 1 and outputs.size(1) == 1:
                    outputs = outputs.squeeze(-1)
                
                # Compute loss
                loss = self.criterion(outputs, labels)
                
                # Track metrics
                metrics_tracker.update(outputs, labels, loss.item())
                
                current_loss = loss.item()
                pbar.set_postfix({'loss': f'{current_loss:.4f}'})
        
        # Compute epoch metrics
        metrics = metrics_tracker.compute()
        metrics['loss'] = metrics.get('avg_loss', 0.0)
        
        return metrics
    
    def train(self, num_epochs: int):
        """
        Main training loop.
        
        Args:
            num_epochs: Number of epochs to train
        """
        print(f"\nStarting training on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        if self.gradient_accumulation_steps > 1:
            print(f"Gradient accumulation steps: {self.gradient_accumulation_steps}")
        print("-" * 60)
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            self.train_losses.append(train_metrics['loss'])
            self.train_metrics.append(train_metrics)
            
            # Validate
            val_metrics = self.validate()
            self.val_losses.append(val_metrics['loss'])
            self.val_metrics.append(val_metrics)
            
            # Learning rate scheduling
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics.get(self.monitor_metric, val_metrics['loss']))
                else:
                    self.scheduler.step()
            
            # Log to TensorBoard
            self._log_metrics(train_metrics, val_metrics, epoch)
            
            # Print epoch summary
            self._print_epoch_summary(train_metrics, val_metrics)
            
            # Checkpointing
            is_best = self._check_and_save_checkpoint(val_metrics)
            
            # Early stopping
            if self.early_stopping_patience is not None:
                if self._should_stop_early(val_metrics):
                    print(f"\nEarly stopping triggered at epoch {epoch + 1}")
                    break
        
        self.writer.close()
        print(f"\nTraining completed. Best model saved from epoch {self.best_epoch + 1}")
    
    def _log_metrics(self, train_metrics: Dict, val_metrics: Dict, epoch: int):
        """Log metrics to TensorBoard."""
        # Loss
        self.writer.add_scalar('Loss/Train', train_metrics['loss'], epoch)
        self.writer.add_scalar('Loss/Validation', val_metrics['loss'], epoch)
        
        # Learning rate
        current_lr = self.optimizer.param_groups[0]['lr']
        self.writer.add_scalar('Learning_Rate', current_lr, epoch)
        
        # Task-specific metrics
        task_type = self.config.get('task_type', 'classification')
        if task_type == 'classification':
            self.writer.add_scalar('Accuracy/Train', train_metrics.get('accuracy', 0), epoch)
            self.writer.add_scalar('Accuracy/Validation', val_metrics.get('accuracy', 0), epoch)
            self.writer.add_scalar('F1/Train', train_metrics.get('f1', 0), epoch)
            self.writer.add_scalar('F1/Validation', val_metrics.get('f1', 0), epoch)
        else:  # regression
            self.writer.add_scalar('MSE/Train', train_metrics.get('mse', 0), epoch)
            self.writer.add_scalar('MSE/Validation', val_metrics.get('mse', 0), epoch)
            self.writer.add_scalar('R2/Train', train_metrics.get('r2', 0), epoch)
            self.writer.add_scalar('R2/Validation', val_metrics.get('r2', 0), epoch)
    
    def _print_epoch_summary(self, train_metrics: Dict, val_metrics: Dict):
        """Print summary of epoch metrics."""
        task_type = self.config.get('task_type', 'classification')
        
        if task_type == 'classification':
            print(f"\nEpoch {self.current_epoch + 1}:")
            print(f"  Train Loss: {train_metrics['loss']:.4f} | "
                  f"Train Acc: {train_metrics.get('accuracy', 0):.4f} | "
                  f"Train F1: {train_metrics.get('f1', 0):.4f}")
            print(f"  Val Loss:   {val_metrics['loss']:.4f} | "
                  f"Val Acc:   {val_metrics.get('accuracy', 0):.4f} | "
                  f"Val F1:     {val_metrics.get('f1', 0):.4f}")
        else:  # regression
            print(f"\nEpoch {self.current_epoch + 1}:")
            print(f"  Train Loss: {train_metrics['loss']:.4f} | "
                  f"Train MSE: {train_metrics.get('mse', 0):.4f} | "
                  f"Train R2:  {train_metrics.get('r2', 0):.4f}")
            print(f"  Val Loss:   {val_metrics['loss']:.4f} | "
                  f"Val MSE:   {val_metrics.get('mse', 0):.4f} | "
                  f"Val R2:    {val_metrics.get('r2', 0):.4f}")
    
    def _check_and_save_checkpoint(self, val_metrics: Dict) -> bool:
        """
        Check if current model is best and save checkpoint.
        
        Args:
            val_metrics: Validation metrics
            
        Returns:
            True if this is the best model so far
        """
        task_type = self.config.get('task_type', 'classification')
        monitor_metric = self.monitor_metric
        
        if monitor_metric == 'loss':
            current_metric = val_metrics['loss']
            is_best = current_metric < self.best_val_metric
            if is_best:
                self.best_val_metric = current_metric
        else:
            current_metric = val_metrics.get(monitor_metric, 0)
            if task_type == 'classification':
                is_best = current_metric > self.best_val_metric
            else:
                is_best = current_metric < self.best_val_metric
            
            if is_best:
                self.best_val_metric = current_metric
        
        if is_best:
            self.best_epoch = self.current_epoch
            self._save_checkpoint(is_best=True)
        
        # Save latest checkpoint
        self._save_checkpoint(is_best=False)
        
        return is_best
    
    def _save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_metric': self.best_val_metric,
            'config': self.config
        }
        
        filename = 'best_model.pth' if is_best else 'latest_model.pth'
        filepath = os.path.join(self.checkpoint_dir, filename)
        torch.save(checkpoint, filepath)
    
    def _should_stop_early(self, val_metrics: Dict) -> bool:
        """
        Check if training should stop early.
        
        Args:
            val_metrics: Validation metrics
            
        Returns:
            True if early stopping should be triggered
        """
        current_metric = val_metrics.get(self.monitor_metric, val_metrics['loss'])
        
        task_type = self.config.get('task_type', 'classification')
        if self.monitor_metric == 'loss' or task_type == 'regression':
            improved = current_metric < self.best_val_metric
        else:
            improved = current_metric > self.best_val_metric
        
        if improved:
            self.patience_counter = 0
            return False
        else:
            self.patience_counter += 1
            return self.patience_counter >= self.early_stopping_patience
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if checkpoint['scheduler_state_dict'] is not None and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_metric = checkpoint['best_val_metric']
        print(f"Loaded checkpoint from epoch {self.current_epoch + 1}")

