"""
Main training script for pneumonia detection
"""
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

from src.data import create_dataloaders
from src.models import create_baseline_model, create_transfer_model
from src.training import Trainer
from src.evaluation import ModelEvaluator
from src.utils import set_seed, get_device, count_parameters, save_config

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def parse_args():
    parser = argparse.ArgumentParser(description='Train pneumonia detection model')

    # Data parameters
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to dataset directory')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Image size for training')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--augmentation', type=str, default='medium',
                        choices=['light', 'medium', 'heavy'],
                        help='Data augmentation level')

    # Model parameters
    parser.add_argument('--model_type', type=str, default='transfer',
                        choices=['baseline', 'transfer'],
                        help='Type of model to train')
    parser.add_argument('--model_name', type=str, default='resnet50',
                        help='Model architecture name')
    parser.add_argument('--pretrained', action='store_true', default=True,
                        help='Use pretrained weights')
    parser.add_argument('--freeze_backbone', action='store_true',
                        help='Freeze backbone weights')

    # Training parameters
    parser.add_argument('--num_epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--optimizer', type=str, default='adam',
                        choices=['adam', 'sgd', 'adamw'],
                        help='Optimizer')
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['none', 'step', 'cosine', 'plateau'],
                        help='Learning rate scheduler')
    parser.add_argument('--early_stopping', type=int, default=10,
                        help='Early stopping patience')
    parser.add_argument('--gradient_clipping', type=float, default=None,
                        help='Gradient clipping value')

    # Loss parameters
    parser.add_argument('--use_class_weights', action='store_true',
                        help='Use class weights for imbalanced data')

    # Experiment parameters
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help='Name of the experiment')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='./logs',
                        help='Directory to save logs')
    parser.add_argument('--use_wandb', action='store_true',
                        help='Use Weights & Biases for logging')
    parser.add_argument('--wandb_project', type=str, default='pneumonia-detection',
                        help='W&B project name')

    # Other parameters
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=int, default=0,
                        help='GPU device ID')

    return parser.parse_args()


def create_optimizer(model, args):
    """Create optimizer"""
    if args.optimizer == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    elif args.optimizer == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    else:  # sgd
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=args.weight_decay
        )
    return optimizer


def create_scheduler(optimizer, args, steps_per_epoch):
    """Create learning rate scheduler"""
    if args.scheduler == 'none':
        return None
    elif args.scheduler == 'step':
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=10,
            gamma=0.1
        )
    elif args.scheduler == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.num_epochs
        )
    else:  # plateau
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.1,
            patience=5,
            verbose=True
        )


def main():
    args = parse_args()

    # Set random seed
    set_seed(args.seed)

    # Get device
    device = get_device(args.device)

    # Initialize W&B if requested
    if args.use_wandb and WANDB_AVAILABLE:
        wandb.init(
            project=args.wandb_project,
            name=args.experiment_name,
            config=vars(args)
        )

    # Create data loaders
    print("\n" + "="*60)
    print("Loading Data")
    print("="*60)
    dataloaders_dict = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        augmentation_level=args.augmentation
    )

    train_loader = dataloaders_dict['train']
    val_loader = dataloaders_dict['val']
    test_loader = dataloaders_dict['test']
    class_weights = dataloaders_dict['class_weights']

    # Create model
    print("\n" + "="*60)
    print("Creating Model")
    print("="*60)
    if args.model_type == 'baseline':
        model = create_baseline_model(model_type=args.model_name, num_classes=2)
    else:  # transfer learning
        model = create_transfer_model(
            model_name=args.model_name,
            num_classes=2,
            pretrained=args.pretrained,
            freeze_backbone=args.freeze_backbone
        )

    print(f"Model: {args.model_name}")
    count_parameters(model)

    # Create loss function
    if args.use_class_weights:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        print(f"Using class weights: {class_weights}")
    else:
        criterion = nn.CrossEntropyLoss()

    # Create optimizer
    optimizer = create_optimizer(model, args)
    print(f"Optimizer: {args.optimizer}, LR: {args.lr}")

    # Create scheduler
    scheduler = create_scheduler(optimizer, args, len(train_loader))
    if scheduler:
        print(f"Scheduler: {args.scheduler}")

    # Save configuration
    config_path = Path(args.checkpoint_dir) / f"{args.experiment_name}_config.json"
    save_config(vars(args), str(config_path))

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler,
        num_epochs=args.num_epochs,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        experiment_name=args.experiment_name,
        use_wandb=args.use_wandb and WANDB_AVAILABLE,
        early_stopping_patience=args.early_stopping,
        gradient_clipping=args.gradient_clipping
    )

    # Train model
    history = trainer.train()

    # Load best model for evaluation
    print("\n" + "="*60)
    print("Evaluating Best Model")
    print("="*60)
    best_checkpoint = Path(args.checkpoint_dir) / f"{args.experiment_name}_best.pth"
    if best_checkpoint.exists():
        checkpoint = torch.load(best_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded best model from {best_checkpoint}")

    # Evaluate on test set
    evaluator = ModelEvaluator(model, device)
    print("\nTest Set Evaluation:")
    test_metrics = evaluator.print_evaluation_report(test_loader)

    # Plot confusion matrix and ROC curve
    print("\nGenerating evaluation plots...")
    plots_dir = Path(args.log_dir) / args.experiment_name / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)

    evaluator.plot_confusion_matrix(
        test_loader,
        save_path=str(plots_dir / 'confusion_matrix.png')
    )

    evaluator.plot_roc_curve(
        test_loader,
        save_path=str(plots_dir / 'roc_curve.png')
    )

    evaluator.plot_training_history(
        history,
        save_path=str(plots_dir / 'training_history.png')
    )

    # Log final metrics to W&B
    if args.use_wandb and WANDB_AVAILABLE:
        wandb.log({
            'test_accuracy': test_metrics['accuracy'],
            'test_precision': test_metrics['precision'],
            'test_recall': test_metrics['recall'],
            'test_f1': test_metrics['f1_score'],
            'test_auc': test_metrics['auc_roc']
        })
        wandb.finish()

    print("\nTraining completed successfully!")


if __name__ == '__main__':
    main()
