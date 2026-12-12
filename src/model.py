"""ResNet18 CNN model and transfer learning strategy for Deepfake Audio Detection.

Phase 4 (ResNet18 CNN Model Development):
Implements the primary deep learning classifier using a pretrained ResNet18
architecture from Torchvision (``ResNet18_Weights.DEFAULT``):
- Input: 3-channel 224 x 224 log Mel-spectrogram tensor ``(B, 3, 224, 224)``.
- Backbone: Pretrained ResNet18 convolutional residual blocks (conv1..layer4).
- Classifier head: Replaces the original 512 -> 1000 layer with ``nn.Linear(512, 2)``.
- Output classes: Class 0 -> REAL, Class 1 -> FAKE.
- Training loss: ``nn.CrossEntropyLoss`` on raw logits.
- Prediction probabilities: ``torch.softmax(logits, dim=1)``.
- Configurable transfer learning:
    * Stage 1 (``frozen_backbone``): Freeze backbone, train ``fc`` only.
    * Stage 2 (``unfreeze_layer4``): Keep earlier layers frozen, unfreeze ``layer4`` + ``fc``.
    * Optional (``unfreeze_all``): Fine-tune all ResNet18 layers.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

CLASS_NAMES: Tuple[str, str] = ("REAL", "FAKE")
NUM_CLASSES: int = 2
RESNET18_FC_IN_FEATURES: int = 512

VALID_FINETUNE_STRATEGIES: Tuple[str, ...] = (
    "frozen_backbone",
    "unfreeze_layer4",
    "unfreeze_all",
)


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Detect CUDA availability and automatically select CPU or CUDA GPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass(frozen=True)
class FineTuneConfig:
    """Configurable transfer learning & fine-tuning settings for ResNet18."""

    pretrained: bool = True
    strategy: str = "frozen_backbone"
    unfreeze_blocks: Tuple[str, ...] = ("fc",)

    def __post_init__(self) -> None:
        if self.strategy not in VALID_FINETUNE_STRATEGIES:
            raise ValueError(
                f"Invalid strategy {self.strategy!r}. "
                f"Choose from {VALID_FINETUNE_STRATEGIES}."
            )


class DeepfakeResNet18(nn.Module):
    """Pretrained ResNet18 CNN adapted via transfer learning for REAL vs. FAKE audio."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        strategy: str = "frozen_backbone",
    ) -> None:
        super().__init__()
        if num_classes != 2:
            raise ValueError(
                f"DeepfakeResNet18 is configured for binary classification (2 classes); got {num_classes}."
            )

        self.num_classes = num_classes
        self.pretrained = pretrained
        self.weights: Optional[ResNet18_Weights] = (
            ResNet18_Weights.DEFAULT if pretrained else None
        )

        # Load official ResNet18 backbone from torchvision.models
        self.backbone = resnet18(weights=self.weights)

        # Verify ResNet18 final FC input dimension (512) and replace with nn.Linear(512, 2)
        in_features = self.backbone.fc.in_features
        if in_features != RESNET18_FC_IN_FEATURES:
            raise RuntimeError(
                f"Expected ResNet18 fc.in_features={RESNET18_FC_IN_FEATURES}, got {in_features}."
            )
        self.backbone.fc = nn.Linear(512, 2)

        self.strategy = strategy
        self.set_finetuning_strategy(strategy)

    def freeze_backbone(self) -> None:
        """Freeze all pretrained convolutional layers and keep only ``fc`` trainable."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.fc.parameters():
            param.requires_grad = True
        self.strategy = "frozen_backbone"

    def unfreeze_layer4(self) -> None:
        """Keep earlier layers (conv1, bn1, layer1-3) frozen; unfreeze layer4 + fc."""
        self.freeze_backbone()
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True
        self.strategy = "unfreeze_layer4"

    def unfreeze_all(self) -> None:
        """Unfreeze the entire ResNet18 network for end-to-end fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        self.strategy = "unfreeze_all"

    def unfreeze_blocks(self, block_names: Iterable[str]) -> None:
        """Selectively unfreeze named top-level ResNet18 submodules (plus fc)."""
        self.freeze_backbone()
        valid_blocks = {"conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"}
        for name in block_names:
            if name not in valid_blocks:
                raise ValueError(f"Unknown ResNet18 block {name!r}; valid: {sorted(valid_blocks)}")
            submodule = getattr(self.backbone, name)
            for param in submodule.parameters():
                param.requires_grad = True

    def set_finetuning_strategy(self, strategy: str) -> None:
        """Apply a named transfer-learning strategy cleanly."""
        if strategy == "frozen_backbone":
            self.freeze_backbone()
        elif strategy == "unfreeze_layer4":
            self.unfreeze_layer4()
        elif strategy == "unfreeze_all":
            self.unfreeze_all()
        else:
            raise ValueError(
                f"Unsupported fine-tuning strategy {strategy!r}. "
                f"Expected one of {VALID_FINETUNE_STRATEGIES}."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw class logits of shape ``(B, 2)`` for CrossEntropyLoss."""
        if x.ndim != 4 or x.shape[1] != 3 or x.shape[2] != 224 or x.shape[3] != 224:
            raise ValueError(
                f"Expected input shape (B, 3, 224, 224), got {tuple(x.shape)}."
            )
        return self.backbone(x)

    @torch.no_grad()
    def predict_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Compute Softmax class probabilities [P(REAL), P(FAKE)] of shape ``(B, 2)``."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)


def get_loss_function(
    class_weights: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
) -> nn.CrossEntropyLoss:
    """Create the CrossEntropyLoss criterion (optionally weighted for class imbalance)."""
    if class_weights is not None and device is not None:
        class_weights = class_weights.to(device)
    return nn.CrossEntropyLoss(weight=class_weights)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total, trainable, and frozen parameter counts."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    return {
        "total": total_params,
        "trainable": trainable_params,
        "frozen": frozen_params,
    }


def print_model_summary(model: DeepfakeResNet18) -> Dict[str, int]:
    """Print the full ResNet18 architecture and parameter breakdown."""
    print("=== ResNet18 Architecture ===")
    print(model)
    counts = count_parameters(model)
    print("\n=== Parameter Summary ===")
    print(f"Strategy:             {model.strategy}")
    print(f"Total parameters:     {counts['total']:,}")
    print(f"Trainable parameters: {counts['trainable']:,}")
    print(f"Frozen parameters:    {counts['frozen']:,}")
    return counts


def build_model(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    strategy: str = "frozen_backbone",
    device: Optional[torch.device] = None,
) -> DeepfakeResNet18:
    """Instantiate DeepfakeResNet18 on the selected compute device (CPU or CUDA)."""
    selected_device = device if device is not None else get_device()
    model = DeepfakeResNet18(
        num_classes=num_classes,
        pretrained=pretrained,
        strategy=strategy,
    )
    return model.to(selected_device)


if __name__ == "__main__":
    active_device = get_device()
    print(f"[INFO] Active compute device: {active_device}")

    # Stage 1: Frozen pretrained ResNet18 backbone, train newly added nn.Linear(512, 2)
    resnet_model = build_model(
        pretrained=True,
        strategy="frozen_backbone",
        device=active_device,
    )
    print_model_summary(resnet_model)

    # Stage 2: Selectively unfreeze layer4 + fc for fine-tuning
    print("\n--- Switching to Stage 2 Fine-Tuning (unfreezing layer4 + fc) ---")
    resnet_model.unfreeze_layer4()
    stage2_counts = count_parameters(resnet_model)
    print(f"Strategy:             {resnet_model.strategy}")
    print(f"Total parameters:     {stage2_counts['total']:,}")
    print(f"Trainable parameters: {stage2_counts['trainable']:,}")
    print(f"Frozen parameters:    {stage2_counts['frozen']:,}")

    # Smoke-test forward pass & Softmax probabilities on dummy 3-channel 224x224 input
    resnet_model.eval()
    dummy_input = torch.randn(2, 3, 224, 224, device=active_device)
    logits = resnet_model(dummy_input)
    probs = resnet_model.predict_probabilities(dummy_input)
    print(f"\n[INFO] Logits shape:        {tuple(logits.shape)}")
    print(f"[INFO] Probabilities shape: {tuple(probs.shape)}")
    print(f"[INFO] Sample Softmax probs: {probs[0].tolist()}")
