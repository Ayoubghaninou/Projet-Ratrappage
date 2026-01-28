"""
Transfer Learning models using pre-trained architectures
"""
import torch
import torch.nn as nn
import torchvision.models as models
import timm


class TransferLearningModel(nn.Module):
    """
    Generic transfer learning model wrapper

    Args:
        model_name: Name of the pre-trained model
        num_classes: Number of output classes
        pretrained: Whether to use pre-trained weights
        freeze_backbone: Whether to freeze the backbone weights
    """

    def __init__(
        self,
        model_name: str,
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False
    ):
        super(TransferLearningModel, self).__init__()

        self.model_name = model_name
        self.num_classes = num_classes

        # Create the base model
        if model_name.startswith('resnet'):
            self.model = self._create_resnet(model_name, pretrained, num_classes)
        elif model_name.startswith('efficientnet'):
            self.model = self._create_efficientnet(model_name, pretrained, num_classes)
        elif model_name.startswith('densenet'):
            self.model = self._create_densenet(model_name, pretrained, num_classes)
        elif model_name.startswith('vit'):
            self.model = self._create_vit(model_name, pretrained, num_classes)
        else:
            # Use timm library for other models
            self.model = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=num_classes
            )

        # Freeze backbone if requested
        if freeze_backbone:
            self._freeze_backbone()

    def _create_resnet(self, model_name, pretrained, num_classes):
        """Create ResNet model"""
        if model_name == 'resnet18':
            model = models.resnet18(pretrained=pretrained)
        elif model_name == 'resnet34':
            model = models.resnet34(pretrained=pretrained)
        elif model_name == 'resnet50':
            model = models.resnet50(pretrained=pretrained)
        elif model_name == 'resnet101':
            model = models.resnet101(pretrained=pretrained)
        else:
            raise ValueError(f"Unknown ResNet model: {model_name}")

        # Replace the final layer
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)

        return model

    def _create_efficientnet(self, model_name, pretrained, num_classes):
        """Create EfficientNet model using timm"""
        model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes
        )
        return model

    def _create_densenet(self, model_name, pretrained, num_classes):
        """Create DenseNet model"""
        if model_name == 'densenet121':
            model = models.densenet121(pretrained=pretrained)
        elif model_name == 'densenet169':
            model = models.densenet169(pretrained=pretrained)
        elif model_name == 'densenet201':
            model = models.densenet201(pretrained=pretrained)
        else:
            raise ValueError(f"Unknown DenseNet model: {model_name}")

        # Replace the final layer
        num_features = model.classifier.in_features
        model.classifier = nn.Linear(num_features, num_classes)

        return model

    def _create_vit(self, model_name, pretrained, num_classes):
        """Create Vision Transformer model using timm"""
        model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes
        )
        return model

    def _freeze_backbone(self):
        """Freeze all layers except the final classification layer"""
        for name, param in self.model.named_parameters():
            if 'fc' not in name and 'classifier' not in name and 'head' not in name:
                param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze all layers for fine-tuning"""
        for param in self.model.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.model(x)


class EnsembleModel(nn.Module):
    """
    Ensemble of multiple models for improved performance

    Args:
        models_list: List of model instances
        weights: Optional weights for each model (if None, uses equal weights)
    """

    def __init__(self, models_list, weights=None):
        super(EnsembleModel, self).__init__()

        self.models = nn.ModuleList(models_list)

        if weights is None:
            self.weights = [1.0 / len(models_list)] * len(models_list)
        else:
            self.weights = weights

    def forward(self, x):
        outputs = []
        for model in self.models:
            outputs.append(model(x))

        # Weighted average of predictions
        weighted_output = torch.zeros_like(outputs[0])
        for i, output in enumerate(outputs):
            weighted_output += self.weights[i] * output

        return weighted_output


def create_transfer_model(
    model_name: str,
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_backbone: bool = False
):
    """
    Factory function to create transfer learning models

    Args:
        model_name: Name of the pre-trained model
        num_classes: Number of output classes
        pretrained: Whether to use pre-trained weights
        freeze_backbone: Whether to freeze the backbone

    Returns:
        Transfer learning model

    Supported models:
        - ResNet: resnet18, resnet34, resnet50, resnet101
        - EfficientNet: efficientnet_b0 to efficientnet_b7
        - DenseNet: densenet121, densenet169, densenet201
        - Vision Transformer: vit_base_patch16_224, vit_large_patch16_224
    """
    return TransferLearningModel(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )


if __name__ == "__main__":
    # Test different models
    models_to_test = [
        'resnet50',
        'efficientnet_b0',
        'densenet121'
    ]

    x = torch.randn(2, 3, 224, 224)

    for model_name in models_to_test:
        try:
            model = create_transfer_model(model_name, num_classes=2, pretrained=False)
            output = model(x)
            print(f"{model_name} output shape: {output.shape}")
        except Exception as e:
            print(f"Error with {model_name}: {e}")
