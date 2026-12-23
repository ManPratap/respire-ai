import torch.nn as nn
import torchvision.models as models


def get_model(pretrained=True):
    """DenseNet-121 with 14 outputs. Use pretrained=False when loading our own weights."""
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, 14)
    return model
