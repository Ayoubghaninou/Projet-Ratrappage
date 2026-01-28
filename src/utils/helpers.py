"""
Utility functions for the project
"""
import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Tuple
import json


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Random seed set to {seed}")


def get_device(device_id: int = 0) -> torch.device:
    """
    Get the computing device (GPU if available, else CPU)

    Args:
        device_id: GPU device ID

    Returns:
        torch.device
    """
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{device_id}')
        print(f"Using GPU: {torch.cuda.get_device_name(device_id)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(device_id).total_memory / 1e9:.2f} GB")
    else:
        device = torch.device('cpu')
        print("Using CPU")

    return device


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count the number of trainable parameters in a model

    Args:
        model: PyTorch model

    Returns:
        Number of trainable parameters
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")

    return trainable_params


def save_config(config: dict, save_path: str):
    """
    Save configuration to JSON file

    Args:
        config: Configuration dictionary
        save_path: Path to save the config
    """
    with open(save_path, 'w') as f:
        json.dump(config, f, indent=4)
    print(f"Configuration saved to {save_path}")


def load_config(config_path: str) -> dict:
    """
    Load configuration from JSON file

    Args:
        config_path: Path to the config file

    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = json.load(f)
    print(f"Configuration loaded from {config_path}")
    return config


def visualize_samples(
    dataloader,
    class_names: List[str] = None,
    num_samples: int = 16,
    save_path: str = None
):
    """
    Visualize samples from the dataset

    Args:
        dataloader: DataLoader containing the dataset
        class_names: List of class names
        num_samples: Number of samples to visualize
        save_path: Path to save the visualization
    """
    if class_names is None:
        class_names = ['NORMAL', 'PNEUMONIA']

    # Get a batch of samples
    images, labels = next(iter(dataloader))

    # Denormalize images
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    images = images * std + mean
    images = torch.clamp(images, 0, 1)

    # Plot
    num_samples = min(num_samples, len(images))
    rows = int(np.sqrt(num_samples))
    cols = int(np.ceil(num_samples / rows))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten() if num_samples > 1 else [axes]

    for idx in range(num_samples):
        img = images[idx].permute(1, 2, 0).numpy()
        label = labels[idx].item()

        axes[idx].imshow(img)
        axes[idx].set_title(f'{class_names[label]}', fontsize=12, fontweight='bold')
        axes[idx].axis('off')

    # Hide extra subplots
    for idx in range(num_samples, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")

    plt.show()


def plot_learning_rate_schedule(
    scheduler,
    num_epochs: int,
    steps_per_epoch: int = 1,
    save_path: str = None
):
    """
    Visualize learning rate schedule

    Args:
        scheduler: Learning rate scheduler
        num_epochs: Number of epochs
        steps_per_epoch: Number of steps per epoch
        save_path: Path to save the plot
    """
    lrs = []

    for epoch in range(num_epochs):
        for step in range(steps_per_epoch):
            lrs.append(scheduler.get_last_lr()[0])
            scheduler.step()

    plt.figure(figsize=(10, 6))
    plt.plot(lrs)
    plt.xlabel('Step')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Learning rate schedule saved to {save_path}")

    plt.show()


def create_experiment_directory(base_dir: str, experiment_name: str) -> Path:
    """
    Create a directory for the experiment

    Args:
        base_dir: Base directory for experiments
        experiment_name: Name of the experiment

    Returns:
        Path to the experiment directory
    """
    exp_dir = Path(base_dir) / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    (exp_dir / 'checkpoints').mkdir(exist_ok=True)
    (exp_dir / 'logs').mkdir(exist_ok=True)
    (exp_dir / 'plots').mkdir(exist_ok=True)

    print(f"Experiment directory created: {exp_dir}")

    return exp_dir


def get_class_distribution(dataloader) -> dict:
    """
    Get class distribution in the dataset

    Args:
        dataloader: DataLoader

    Returns:
        Dictionary with class counts
    """
    class_counts = {}

    for _, labels in dataloader:
        for label in labels:
            label_item = label.item()
            class_counts[label_item] = class_counts.get(label_item, 0) + 1

    return class_counts


def plot_class_distribution(class_counts: dict, class_names: List[str] = None, save_path: str = None):
    """
    Plot class distribution

    Args:
        class_counts: Dictionary with class counts
        class_names: List of class names
        save_path: Path to save the plot
    """
    if class_names is None:
        class_names = ['NORMAL', 'PNEUMONIA']

    labels = [class_names[i] for i in sorted(class_counts.keys())]
    counts = [class_counts[i] for i in sorted(class_counts.keys())]

    plt.figure(figsize=(8, 6))
    bars = plt.bar(labels, counts, color=['skyblue', 'salmon'])
    plt.xlabel('Class')
    plt.ylabel('Number of Samples')
    plt.title('Class Distribution')

    # Add count labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Class distribution plot saved to {save_path}")

    plt.show()


class AverageMeter:
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve"""

    def __init__(self, patience: int = 10, min_delta: float = 0, mode: str = 'min'):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as an improvement
            mode: 'min' for loss, 'max' for accuracy
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif self.mode == 'min':
            if score > self.best_score - self.min_delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.counter = 0
        else:  # mode == 'max'
            if score < self.best_score + self.min_delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.counter = 0

        return self.early_stop
