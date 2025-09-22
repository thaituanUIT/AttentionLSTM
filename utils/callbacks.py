import os
import numpy as np
import torch
from typing import List, Dict, Any, Callable, Optional

class Callback:
    """Base class for all callbacks."""
    def on_train_begin(self, logs: Dict[str, Any] = None) -> None:
        """Called at the start of training."""
        pass

    def on_train_end(self, logs: Dict[str, Any] = None) -> None:
        """Called at the end of training."""
        pass

    def on_epoch_begin(self, epoch: int, logs: Dict[str, Any] = None) -> None:
        """Called at the beginning of each epoch."""
        pass

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any] = None) -> None:
        """Called at the end of each epoch."""
        pass

    def on_batch_begin(self, batch: int, logs: Dict[str, Any] = None) -> None:
        """Called at the beginning of each batch."""
        pass

    def on_batch_end(self, batch: int, logs: Dict[str, Any] = None) -> None:
        """Called at the end of each batch."""
        pass

    def on_validation_begin(self, logs: Dict[str, Any] = None) -> None:
        """Called at the beginning of validation."""
        pass

    def on_validation_end(self, logs: Dict[str, Any] = None) -> None:
        """Called at the end of validation."""
        pass


class CallbackList:
    """Container for managing callbacks."""
    def __init__(self, callbacks: List[Callback] = None):
        self.callbacks = callbacks or []

    def append(self, callback: Callback) -> None:
        self.callbacks.append(callback)

    def on_train_begin(self, logs: Dict[str, Any] = None) -> None:
        logs = logs or {}
        for callback in self.callbacks:
            callback.on_train_begin(logs)

    def on_train_end(self, logs: Dict[str, Any] = None) -> None:
        logs = logs or {}
        for callback in self.callbacks:
            callback.on_train_end(logs)

    def on_epoch_begin(self, epoch: int, logs: Dict[str, Any] = None) -> None:
        logs = logs or {}
        for callback in self.callbacks:
            callback.on_epoch_begin(epoch, logs)

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any] = None) -> None:
        logs = logs or {}
        for callback in self.callbacks:
            callback.on_epoch_end(epoch, logs)

    def on_batch_begin(self, batch: int, logs: Dict[str, Any] = None) -> None:
        logs = logs or {}
        for callback in self.callbacks:
            callback.on_batch_begin(batch, logs)

    def on_batch_end(self, batch: int, logs: Dict[str, Any] = None) -> None:
        logs = logs or {}
        for callback in self.callbacks:
            callback.on_batch_end(batch, logs)

    def on_validation_begin(self, logs: Dict[str, Any] = None) -> None:
        logs = logs or {}
        for callback in self.callbacks:
            callback.on_validation_begin(logs)

    def on_validation_end(self, logs: Dict[str, Any] = None) -> None:
        logs = logs or {}
        for callback in self.callbacks:
            callback.on_validation_end(logs)


# Example callbacks you might want to use
class ModelCheckpoint(Callback):
    """Save model checkpoints during training."""
    
    def __init__(self, 
                filepath: str, 
                monitor: str = 'macro_f1',
                save_best_only: bool = True,
                mode: str = 'max',
                verbose: bool = False):
        super(ModelCheckpoint, self).__init__()
        self.filepath = filepath
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.mode = mode
        self.verbose = verbose
        
        # Initialize best as worst value to ensure first model is saved
        self.best = float('-inf') if mode == 'max' else float('inf')
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    def on_epoch_end(self, epoch: int, logs: Dict[str, Any] = None) -> None:
        logs = logs or {}
        
        # Get current value
        current = logs.get(self.monitor)
        if current is None:
            return
        
        # Determine if this model should be saved
        if self.save_best_only:
            if self.mode == 'max' and current > self.best:
                if self.verbose:
                    print(f"\nEpoch {epoch+1}: {self.monitor} improved from {self.best:.4f} to {current:.4f}")
                self.best = current
                logs['model'].save(name=f"best_{current:.4f}.pth")
            elif self.mode == 'min' and current < self.best:
                if self.verbose:
                    print(f"\nEpoch {epoch+1}: {self.monitor} improved from {self.best:.4f} to {current:.4f}")
                self.best = current
                logs['model'].save(name=f"best_{current:.4f}.pth")
            elif self.verbose:
                print(f"\nEpoch {epoch+1}: {self.monitor} did not improve from {self.best:.4f}")
        else:
            # Save model every epoch
            filepath = self.filepath.format(epoch=epoch, **logs)
            if self.verbose:
                print(f"\nEpoch {epoch+1}: saving model to {filepath}")
            logs['model'].save(name=f"epoch_{epoch+1}_{current:.4f}.pth")


class EarlyStopping(Callback):
    """Stop training when monitored metric stops improving."""
    
    def __init__(self, 
                monitor: str = 'macro_f1',
                min_delta: float = 0,
                patience: int = 0,
                mode: str = 'max',
                verbose: bool = False):
        super(EarlyStopping, self).__init__()
        self.monitor = monitor
        self.min_delta = min_delta
        self.patience = patience
        self.mode = mode
        self.verbose = verbose
        
        # Initialize counter and best value
        self.wait = 0
        self.best = float('-inf') if mode == 'max' else float('inf')
        self.stopped_epoch = 0
        self.best_weights = None
        self.best_path = None
        
    def on_train_begin(self, logs: Dict[str, Any] = None) -> None:
        # Initialize wait counter at the start of training
        self.wait = 0
    
    def on_epoch_end(self, epoch: int, logs: Dict[str, Any] = None) -> None:
        logs = logs or {}
        
        # Get current monitored value
        current = logs.get(self.monitor)
        if current is None:
            return
        
        # Check if improvement
        if self.mode == 'max':
            if current > self.best + self.min_delta:
                self.best = current
                self.wait = 0
                # Save best model weights
                self.best_weights = logs.get('model_state_dict', None)
                self.best_path = logs.get('model_path', None)
            else:
                self.wait += 1
        else:  # mode == 'min'
            if current < self.best - self.min_delta:
                self.best = current
                self.wait = 0
                # Save best model weights
                self.best_weights = logs.get('model_state_dict', None)
                self.best_path = logs.get('model_path', None)
            else:
                self.wait += 1
        
        # Check if we should stop
        if self.wait >= self.patience:
            self.stopped_epoch = epoch
            logs['model'].load(self.best_path)
            logs['early_stopping'] = True
            if self.verbose:
                print(f"\nEpoch {epoch+1}: early stopping triggered after {self.patience} epochs")


class TqdmProgressCallback(Callback):
    """Update tqdm progress bar with current metrics."""
    
    def __init__(self, tqdm_obj):
        self.tqdm = tqdm_obj
    
    def on_batch_end(self, batch: int, logs: Dict[str, Any] = None) -> None:
        logs = logs or {}
        if 'loss' in logs:
            self.tqdm.set_postfix(loss=f"{logs['loss']:.4f}", refresh=True)
    
    def on_epoch_end(self, epoch: int, logs: Dict[str, Any] = None) -> None:
        if self.tqdm is not None:
            self.tqdm.reset()