import torch
import numpy as np

class SegmentationMetricTracker:
    """
    Accumulates confusion matrix batch-by-batch and calculates semantic segmentation metrics:
    IoU, mIoU, Dice, Precision, Recall, and Confusion Matrix.
    Supports GPU/CPU PyTorch Tensors.
    """
    def __init__(self, num_classes: int = 24, ignore_index: int = -100):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()
        
    def reset(self):
        """Resets the accumulated confusion matrix."""
        self.confusion_matrix = torch.zeros(
            (self.num_classes, self.num_classes), 
            dtype=torch.int64
        )
        
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        Updates the confusion matrix with predictions and targets from a batch.
        Args:
            preds: Tensor of shape (B, H, W) or (B, C, H, W) with class predictions (indices or logits)
            targets: Tensor of shape (B, H, W) with ground truth indices
        """
        # If preds has 4 dimensions, apply argmax to get class index
        if preds.ndim == 4:
            preds = torch.argmax(preds, dim=1)
            
        preds = preds.detach().cpu().view(-1)
        targets = targets.detach().cpu().view(-1)
        
        # Filter out ignore index and invalid class labels
        valid_mask = (targets >= 0) & (targets < self.num_classes) & (targets != self.ignore_index)
        preds = preds[valid_mask]
        targets = targets[valid_mask]
        
        # Compute 2D histogram of (target, prediction) pairs
        flat_indices = targets * self.num_classes + preds
        category_counts = torch.bincount(
            flat_indices, 
            minlength=self.num_classes ** 2
        )
        
        # Reshape to (num_classes, num_classes) and accumulate
        self.confusion_matrix += category_counts.reshape(self.num_classes, self.num_classes)
        
    def get_confusion_matrix(self) -> np.ndarray:
        """Returns the accumulated confusion matrix as a numpy array."""
        return self.confusion_matrix.numpy()
        
    def compute_metrics(self) -> dict:
        """
        Computes IoU, mIoU, Dice, Precision, and Recall based on the accumulated confusion matrix.
        Returns a dictionary containing class-wise and macro-averaged metrics.
        """
        cm = self.confusion_matrix.double() # Convert to double for precision
        
        tp = torch.diag(cm)
        fp = torch.sum(cm, dim=0) - tp
        fn = torch.sum(cm, dim=1) - tp
        
        # Calculate metric vectors (per-class)
        # Add a tiny epsilon to avoid division by zero
        eps = 1e-15
        
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
        iou = tp / (tp + fp + fn + eps)
        
        # Convert to numpy lists
        precision_np = precision.cpu().numpy()
        recall_np = recall.cpu().numpy()
        dice_np = dice.cpu().numpy()
        iou_np = iou.cpu().numpy()
        
        # Compute macro averages (ignoring classes with no ground truth/predictions if desired,
        # but standard is macro average over all classes)
        metrics = {
            "class_precision": precision_np,
            "class_recall": recall_np,
            "class_dice": dice_np,
            "class_iou": iou_np,
            
            "precision": float(torch.mean(precision).item()),
            "recall": float(torch.mean(recall).item()),
            "dice": float(torch.mean(dice).item()),
            "miou": float(torch.mean(iou).item())
        }
        
        return metrics
