import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    """
    Multiclass Dice Loss.
    Calculates Dice Loss per class and averages across classes.
    """
    def __init__(self, smooth: float = 1e-6, ignore_index: int = -100):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (B, C, H, W)
        # targets: (B, H, W) with class indices
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        
        # Convert targets to one-hot encoding: (B, C, H, W)
        targets_one_hot = F.one_hot(torch.clamp(targets, 0, num_classes - 1), num_classes)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()
        
        # Mask out ignore index if needed
        if self.ignore_index >= 0:
            mask = (targets != self.ignore_index).float().unsqueeze(1) # (B, 1, H, W)
            probs = probs * mask
            targets_one_hot = targets_one_hot * mask
            
        # Flatten spatial dimensions
        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_one_hot, dim=dims)
        cardinality = torch.sum(probs + targets_one_hot, dim=dims)
        
        dice_score = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        
        # Return 1 - mean dice
        return 1.0 - torch.mean(dice_score)


class CombinedLoss(nn.Module):
    """
    Combined Loss: Weighted sum of CrossEntropy and Dice Loss.
    """
    def __init__(self, ce_weight: float = 0.5, dice_weight: float = 0.5, ignore_index: int = -100):
        super(CombinedLoss, self).__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = DiceLoss(ignore_index=ignore_index)
        
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


class DeepSupervisionLoss(nn.Module):
    """
    Wrapper loss for Deep Supervision.
    Computes CombinedLoss for the main prediction and recursively computes discounted losses
    for auxiliary intermediate predictions.
    """
    def __init__(self, base_loss: nn.Module, weights: list = None):
        super(DeepSupervisionLoss, self).__init__()
        self.base_loss = base_loss
        # Default weights for main + auxiliary decoders: main=1.0, aux1=0.4, aux2=0.2, aux3=0.1
        self.weights = weights if weights is not None else [1.0, 0.4, 0.2, 0.1]
        
    def forward(self, outputs: torch.Tensor or list, targets: torch.Tensor) -> torch.Tensor:
        if isinstance(outputs, list):
            # Compute weighted sum of losses
            total_loss = 0.0
            for i, out in enumerate(outputs):
                if i < len(self.weights):
                    total_loss += self.weights[i] * self.base_loss(out, targets)
            return total_loss
        else:
            # Standard single output forward pass
            return self.base_loss(outputs, targets)
