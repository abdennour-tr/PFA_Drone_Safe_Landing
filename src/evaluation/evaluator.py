import os
import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from src.training.metrics import SegmentationMetricTracker
from src.utils.colormap import label_to_rgb, CLASS_NAMES
from src.utils.logger import setup_logger

class Evaluator:
    """
    Evaluator class to calculate metrics on test dataset,
    plot confusion matrices, and save side-by-side segmentation predictions.
    """
    def __init__(
        self,
        model: torch.nn.Module,
        test_loader: torch.utils.data.DataLoader,
        device: torch.device = None,
        prediction_dir: str = "outputs/predictions",
        log_dir: str = "outputs/logs"
    ):
        self.model = model
        self.test_loader = test_loader
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.prediction_dir = prediction_dir
        
        self.logger = setup_logger("evaluator", os.path.join(log_dir, "evaluate.log"))
        self.metric_tracker = SegmentationMetricTracker(num_classes=model.num_classes)
        
        os.makedirs(self.prediction_dir, exist_ok=True)

    def evaluate(self) -> dict:
        """
        Runs evaluation on the test loader and prints a detailed per-class report.
        """
        self.model.eval()
        self.metric_tracker.reset()
        
        self.logger.info("Running test set evaluation...")
        
        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(inputs)
                main_pred = outputs[0] if isinstance(outputs, list) else outputs
                
                self.metric_tracker.update(main_pred, targets)
                
        metrics = self.metric_tracker.compute_metrics()
        
        # Format per-class metrics into a DataFrame for clean logging
        class_report = []
        for i, class_name in enumerate(CLASS_NAMES):
            class_report.append({
                "Class ID": i,
                "Class Name": class_name,
                "IoU": metrics["class_iou"][i],
                "Dice (F1)": metrics["class_dice"][i],
                "Precision": metrics["class_precision"][i],
                "Recall": metrics["class_recall"][i]
            })
            
        df = pd.DataFrame(class_report)
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        
        self.logger.info("\n=== Detailed Per-Class Segmentation Report ===\n" + df.to_string(index=False))
        self.logger.info(
            f"\n=== Macro Averages ===\n"
            f"Mean IoU (mIoU): {metrics['miou']:.4f}\n"
            f"Mean Dice Score: {metrics['dice']:.4f}\n"
            f"Mean Precision:  {metrics['precision']:.4f}\n"
            f"Mean Recall:     {metrics['recall']:.4f}\n"
        )
        
        # Save report to CSV
        report_path = os.path.join(self.prediction_dir, "test_metrics_report.csv")
        df.to_csv(report_path, index=False)
        self.logger.info(f"Saved evaluation report to {report_path}")
        
        # Plot and save metrics visualizations
        self.plot_class_metrics(df)
        self.plot_confusion_matrix(self.metric_tracker.get_confusion_matrix())
        
        return metrics

    def plot_class_metrics(self, df: pd.DataFrame):
        """Plots and saves class-wise IoU and Dice scores."""
        plt.figure(figsize=(14, 6))
        x = np.arange(len(CLASS_NAMES))
        width = 0.35
        
        plt.bar(x - width/2, df["IoU"], width, label='IoU', color='#2ca02c')
        plt.bar(x + width/2, df["Dice (F1)"], width, label='Dice (F1)', color='#1f77b4')
        
        plt.xlabel('Classes')
        plt.ylabel('Score')
        plt.title('Per-Class IoU and Dice (F1) Scores')
        plt.xticks(x, CLASS_NAMES, rotation=90)
        plt.legend()
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()
        
        plot_path = os.path.join(self.prediction_dir, "class_wise_scores.png")
        plt.savefig(plot_path)
        plt.close()
        self.logger.info(f"Saved metrics bar chart to {plot_path}")

    def plot_confusion_matrix(self, cm: np.ndarray):
        """Plots and saves the confusion matrix."""
        # Normalize confusion matrix row-wise (recall)
        cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-15)
        
        plt.figure(figsize=(16, 14))
        plt.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Normalized Confusion Matrix')
        plt.colorbar()
        
        tick_marks = np.arange(len(CLASS_NAMES))
        plt.xticks(tick_marks, CLASS_NAMES, rotation=90)
        plt.yticks(tick_marks, CLASS_NAMES)
        
        # Add labels to grid
        fmt = '.2f'
        thresh = cm_norm.max() / 2.
        for i in range(cm_norm.shape[0]):
            for j in range(cm_norm.shape[1]):
                plt.text(j, i, format(cm_norm[i, j], fmt),
                         horizontalalignment="center",
                         color="white" if cm_norm[i, j] > thresh else "black",
                         fontsize=7)
                
        plt.ylabel('True Class')
        plt.xlabel('Predicted Class')
        plt.tight_layout()
        
        plot_path = os.path.join(self.prediction_dir, "confusion_matrix.png")
        plt.savefig(plot_path)
        plt.close()
        self.logger.info(f"Saved confusion matrix plot to {plot_path}")

    def visualize_predictions(self, num_samples: int = 5):
        """
        Runs predictions on a few samples from the test loader and saves
        side-by-side visualizations (Image, Ground Truth, Predicted Mask).
        """
        self.model.eval()
        count = 0
        
        self.logger.info(f"Saving {num_samples} visual prediction overlays...")
        
        # Inverse Image Net Normalization factors
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        
        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs_dev = inputs.to(self.device)
                outputs = self.model(inputs_dev)
                main_pred = outputs[0] if isinstance(outputs, list) else outputs
                preds = torch.argmax(main_pred, dim=1).cpu().numpy()
                
                # Convert batches to numpy arrays
                images = inputs.numpy()
                targets = targets.numpy()
                
                for i in range(len(images)):
                    if count >= num_samples:
                        return
                        
                    # Reconstruct original image from normalized tensor
                    img = images[i].transpose(1, 2, 0)
                    img = (img * std + mean) * 255.0
                    img = np.clip(img, 0, 255).astype(np.uint8)
                    
                    # Get RGB representation of masks
                    gt_rgb = label_to_rgb(targets[i])
                    pred_rgb = label_to_rgb(preds[i])
                    
                    # Create side-by-side plot
                    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                    axes[0].imshow(img)
                    axes[0].set_title("Original Image")
                    axes[0].axis("off")
                    
                    axes[1].imshow(gt_rgb)
                    axes[1].set_title("Ground Truth Mask")
                    axes[1].axis("off")
                    
                    axes[2].imshow(pred_rgb)
                    axes[2].set_title("Predicted Mask")
                    axes[2].axis("off")
                    
                    plt.tight_layout()
                    save_path = os.path.join(self.prediction_dir, f"visual_test_{count}.png")
                    plt.savefig(save_path, bbox_inches='tight')
                    plt.close()
                    
                    count += 1
