"""
Evaluation script for trained models
"""
import argparse
import torch
from pathlib import Path

from src.data import create_dataloaders
from src.models import create_baseline_model, create_transfer_model
from src.evaluation import ModelEvaluator
from src.utils import set_seed, get_device


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate pneumonia detection model')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to dataset directory')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Image size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--save_dir', type=str, default='./evaluation_results',
                        help='Directory to save evaluation results')
    parser.add_argument('--device', type=int, default=0,
                        help='GPU device ID')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    return parser.parse_args()


def load_model_from_checkpoint(checkpoint_path, device):
    """Load model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Try to determine model type from checkpoint or path
    if 'resnet' in checkpoint_path.lower():
        model_name = 'resnet50'
        model = create_transfer_model(model_name, num_classes=2, pretrained=False)
    elif 'efficientnet' in checkpoint_path.lower():
        model_name = 'efficientnet_b0'
        model = create_transfer_model(model_name, num_classes=2, pretrained=False)
    elif 'densenet' in checkpoint_path.lower():
        model_name = 'densenet121'
        model = create_transfer_model(model_name, num_classes=2, pretrained=False)
    elif 'baseline' in checkpoint_path.lower():
        model_name = 'baseline'
        model = create_baseline_model(model_type='simple', num_classes=2)
    else:
        raise ValueError(f"Cannot determine model type from checkpoint path: {checkpoint_path}")

    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model: {model_name}")

    return model


def main():
    args = parse_args()

    # Set seed
    set_seed(args.seed)

    # Get device
    device = get_device(args.device)

    # Create save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*60)
    print("Model Evaluation")
    print("="*60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Data directory: {args.data_dir}")
    print(f"Save directory: {args.save_dir}")

    # Load model
    print("\n" + "="*60)
    print("Loading Model")
    print("="*60)
    model = load_model_from_checkpoint(args.checkpoint, device)

    # Create data loaders
    print("\n" + "="*60)
    print("Loading Data")
    print("="*60)
    dataloaders_dict = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        augmentation_level='medium'
    )

    test_loader = dataloaders_dict['test']

    # Create evaluator
    evaluator = ModelEvaluator(model, device)

    # Print evaluation report
    print("\n" + "="*60)
    print("Test Set Evaluation")
    print("="*60)
    metrics = evaluator.print_evaluation_report(test_loader)

    # Generate plots
    print("\n" + "="*60)
    print("Generating Visualizations")
    print("="*60)

    print("Creating confusion matrix...")
    evaluator.plot_confusion_matrix(
        test_loader,
        save_path=str(save_dir / 'confusion_matrix.png')
    )

    print("Creating normalized confusion matrix...")
    evaluator.plot_confusion_matrix(
        test_loader,
        save_path=str(save_dir / 'confusion_matrix_normalized.png'),
        normalize=True
    )

    print("Creating ROC curve...")
    evaluator.plot_roc_curve(
        test_loader,
        save_path=str(save_dir / 'roc_curve.png')
    )

    # Analyze errors
    print("\n" + "="*60)
    print("Error Analysis")
    print("="*60)
    error_analysis = evaluator.analyze_errors(test_loader)

    # Save metrics to file
    metrics_file = save_dir / 'metrics.txt'
    with open(metrics_file, 'w') as f:
        f.write("="*60 + "\n")
        f.write("MODEL EVALUATION METRICS\n")
        f.write("="*60 + "\n\n")
        f.write(f"Checkpoint: {args.checkpoint}\n\n")
        for metric_name, metric_value in metrics.items():
            f.write(f"{metric_name}: {metric_value:.4f}\n")

    print(f"\nMetrics saved to {metrics_file}")
    print(f"Visualizations saved to {save_dir}")
    print("\nEvaluation completed successfully!")


if __name__ == '__main__':
    main()
