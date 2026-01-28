"""
Model evaluation utilities
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from typing import Dict, Tuple, List


class ModelEvaluator:
    """
    Comprehensive model evaluation with various metrics and visualizations
    """

    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model.to(device)
        self.device = device
        self.model.eval()

    def predict(self, dataloader: DataLoader) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get predictions and ground truth labels

        Returns:
            y_true, y_pred, y_proba
        """
        all_labels = []
        all_preds = []
        all_probs = []

        with torch.no_grad():
            for inputs, labels in tqdm(dataloader, desc='Predicting'):
                inputs = inputs.to(self.device)

                outputs = self.model(inputs)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)

                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        return (
            np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs)
        )

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Evaluate model and return comprehensive metrics

        Returns:
            Dictionary of metrics
        """
        y_true, y_pred, y_proba = self.predict(dataloader)

        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='binary'),
            'recall': recall_score(y_true, y_pred, average='binary'),
            'f1_score': f1_score(y_true, y_pred, average='binary'),
            'specificity': self._calculate_specificity(y_true, y_pred),
            'auc_roc': roc_auc_score(y_true, y_proba[:, 1])
        }

        return metrics

    def _calculate_specificity(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate specificity (True Negative Rate)"""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        return specificity

    def print_evaluation_report(self, dataloader: DataLoader, class_names: List[str] = None):
        """Print comprehensive evaluation report"""
        if class_names is None:
            class_names = ['NORMAL', 'PNEUMONIA']

        print("\n" + "="*60)
        print("MODEL EVALUATION REPORT")
        print("="*60)

        # Get predictions
        y_true, y_pred, y_proba = self.predict(dataloader)

        # Calculate metrics
        metrics = self.evaluate(dataloader)

        print("\nOverall Metrics:")
        print("-"*60)
        print(f"Accuracy:    {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"Precision:   {metrics['precision']:.4f}")
        print(f"Recall:      {metrics['recall']:.4f}")
        print(f"F1-Score:    {metrics['f1_score']:.4f}")
        print(f"Specificity: {metrics['specificity']:.4f}")
        print(f"AUC-ROC:     {metrics['auc_roc']:.4f}")

        print("\nClassification Report:")
        print("-"*60)
        print(classification_report(y_true, y_pred, target_names=class_names))

        print("\nConfusion Matrix:")
        print("-"*60)
        cm = confusion_matrix(y_true, y_pred)
        print(cm)
        print(f"\nTrue Negatives:  {cm[0, 0]}")
        print(f"False Positives: {cm[0, 1]}")
        print(f"False Negatives: {cm[1, 0]}")
        print(f"True Positives:  {cm[1, 1]}")

        print("\n" + "="*60 + "\n")

        return metrics

    def plot_confusion_matrix(
        self,
        dataloader: DataLoader,
        class_names: List[str] = None,
        save_path: str = None,
        normalize: bool = False
    ):
        """Plot confusion matrix"""
        if class_names is None:
            class_names = ['NORMAL', 'PNEUMONIA']

        y_true, y_pred, _ = self.predict(dataloader)
        cm = confusion_matrix(y_true, y_pred)

        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            title = 'Normalized Confusion Matrix'
        else:
            fmt = 'd'
            title = 'Confusion Matrix'

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            cbar=True
        )
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")

        plt.show()

    def plot_roc_curve(self, dataloader: DataLoader, save_path: str = None):
        """Plot ROC curve"""
        y_true, _, y_proba = self.predict(dataloader)

        fpr, tpr, thresholds = roc_curve(y_true, y_proba[:, 1])
        auc = roc_auc_score(y_true, y_proba[:, 1])

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curve saved to {save_path}")

        plt.show()

    def plot_training_history(self, history: Dict, save_path: str = None):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Plot loss
        axes[0].plot(history['train_loss'], label='Train Loss', marker='o')
        axes[0].plot(history['val_loss'], label='Val Loss', marker='s')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # Plot accuracy
        axes[1].plot(history['train_acc'], label='Train Accuracy', marker='o')
        axes[1].plot(history['val_acc'], label='Val Accuracy', marker='s')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history saved to {save_path}")

        plt.show()

    def analyze_errors(
        self,
        dataloader: DataLoader,
        class_names: List[str] = None,
        num_examples: int = 10
    ):
        """
        Analyze misclassified examples

        Returns:
            Dictionary with misclassified samples information
        """
        if class_names is None:
            class_names = ['NORMAL', 'PNEUMONIA']

        y_true, y_pred, y_proba = self.predict(dataloader)

        # Find misclassified indices
        misclassified_idx = np.where(y_true != y_pred)[0]

        print(f"\nTotal misclassified samples: {len(misclassified_idx)}")
        print(f"Misclassification rate: {len(misclassified_idx)/len(y_true)*100:.2f}%")

        # Separate false positives and false negatives
        false_positives = misclassified_idx[y_true[misclassified_idx] == 0]
        false_negatives = misclassified_idx[y_true[misclassified_idx] == 1]

        print(f"\nFalse Positives (predicted PNEUMONIA, actually NORMAL): {len(false_positives)}")
        print(f"False Negatives (predicted NORMAL, actually PNEUMONIA): {len(false_negatives)}")

        return {
            'misclassified_idx': misclassified_idx,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
            'y_true': y_true,
            'y_pred': y_pred,
            'y_proba': y_proba
        }


def compare_models(
    models_dict: Dict[str, nn.Module],
    dataloader: DataLoader,
    device: torch.device,
    save_path: str = None
):
    """
    Compare multiple models on the same dataset

    Args:
        models_dict: Dictionary of model_name -> model
        dataloader: DataLoader for evaluation
        device: Device to run evaluation on
        save_path: Path to save comparison plot

    Returns:
        DataFrame with comparison results
    """
    import pandas as pd

    results = []

    for model_name, model in models_dict.items():
        print(f"\nEvaluating {model_name}...")
        evaluator = ModelEvaluator(model, device)
        metrics = evaluator.evaluate(dataloader)
        metrics['model'] = model_name
        results.append(metrics)

    df = pd.DataFrame(results)
    df = df.set_index('model')

    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80)
    print(df.to_string())
    print("="*80 + "\n")

    # Plot comparison
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score', 'specificity', 'auc_roc']

    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx // 3, idx % 3]
        df[metric].plot(kind='bar', ax=ax, color='skyblue')
        ax.set_title(metric.replace('_', ' ').title())
        ax.set_ylabel('Score')
        ax.set_ylim([0, 1])
        ax.grid(alpha=0.3, axis='y')
        ax.set_xticklabels(df.index, rotation=45, ha='right')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")

    plt.show()

    return df
