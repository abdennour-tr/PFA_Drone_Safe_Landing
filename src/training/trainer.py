import os
import time
import torch
from torch.utils.tensorboard import SummaryWriter
from src.training.metrics import SegmentationMetricTracker
from src.utils.logger import setup_logger

class Trainer:
    """
    Trainer class to handle PyTorch model training and validation loops.
    Supports Mixed Precision (CUDA AMP), Gradient Clipping, Cosine Annealing,
    Early Stopping, and TensorBoard logging.
    """
    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        criterion: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler = None,
        device: torch.device = None,
        epochs: int = 15,
        grad_clip: float = 1.0,
        early_stopping_patience: int = 5,
        checkpoint_dir: str = "outputs/checkpoints",
        log_dir: str = "outputs/logs",
        use_amp: bool = True
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.epochs = epochs
        self.grad_clip = grad_clip
        self.early_stopping_patience = early_stopping_patience
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir
        
        self.logger = setup_logger("trainer", os.path.join(log_dir, "train.log"))
        self.writer = SummaryWriter(log_dir=log_dir)
        
        # Setup AMP scaler if CUDA is available
        self.use_amp = use_amp and (self.device.type == "cuda")
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        
        # Metric Trackers
        self.metric_tracker = SegmentationMetricTracker(num_classes=model.num_classes)
        
        # Create checkpoint dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        self.logger.info(f"Trainer initialized on device: {self.device} (AMP Enabled: {self.use_amp})")

    def train_epoch(self, epoch: int) -> tuple:
        """Runs a single training epoch and returns (mean_loss, metrics_dict)."""
        self.model.train()
        self.metric_tracker.reset()
        epoch_loss = 0.0
        
        start_time = time.time()
        for batch_idx, (inputs, targets) in enumerate(self.train_loader):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision autocast
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
                
                # Scaled backward pass
                self.scaler.scale(loss).backward()
                
                # Unscale gradients for clipping
                if self.grad_clip is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                loss.backward()
                
                if self.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    
                self.optimizer.step()
                
            epoch_loss += loss.item()
            
            # Extract main prediction for metrics (first element if list returned due to deep supervision)
            main_pred = outputs[0] if isinstance(outputs, list) else outputs
            self.metric_tracker.update(main_pred, targets)
            
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(self.train_loader):
                elapsed = time.time() - start_time
                self.logger.info(
                    f"Epoch [{epoch+1}/{self.epochs}] | Batch [{batch_idx+1}/{len(self.train_loader)}] | "
                    f"Batch Loss: {loss.item():.4f} | Time: {elapsed:.2f}s"
                )
                
        mean_loss = epoch_loss / len(self.train_loader)
        metrics = self.metric_tracker.compute_metrics()
        
        return mean_loss, metrics

    def validate(self) -> tuple:
        """Runs validation and returns (mean_loss, metrics_dict)."""
        self.model.eval()
        self.metric_tracker.reset()
        val_loss = 0.0
        
        with torch.no_grad():
            for inputs, targets in self.val_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                val_loss += loss.item()
                
                main_pred = outputs[0] if isinstance(outputs, list) else outputs
                self.metric_tracker.update(main_pred, targets)
                
        mean_loss = val_loss / len(self.val_loader)
        metrics = self.metric_tracker.compute_metrics()
        
        return mean_loss, metrics

    def fit(self):
        """Runs the entire training and validation schedule."""
        best_val_miou = -1.0
        patience_counter = 0
        
        self.logger.info("Starting training run...")
        
        for epoch in range(self.epochs):
            epoch_start = time.time()
            
            # Train step
            train_loss, train_metrics = self.train_epoch(epoch)
            
            # Val step
            val_loss, val_metrics = self.validate()
            
            # Scheduler step
            if self.scheduler is not None:
                self.scheduler.step()
                current_lr = self.scheduler.get_last_lr()[0]
            else:
                current_lr = self.optimizer.param_groups[0]['lr']
                
            epoch_time = time.time() - epoch_start
            
            # Log metrics to console
            self.logger.info(
                f"Epoch [{epoch+1}/{self.epochs}] Finished in {epoch_time:.2f}s | "
                f"Train Loss: {train_loss:.4f} | Train mIoU: {train_metrics['miou']:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val mIoU: {val_metrics['miou']:.4f} | "
                f"LR: {current_lr:.6f}"
            )
            
            # Log to TensorBoard
            self.writer.add_scalar("Loss/Train", train_loss, epoch)
            self.writer.add_scalar("Loss/Val", val_loss, epoch)
            self.writer.add_scalar("mIoU/Train", train_metrics['miou'], epoch)
            self.writer.add_scalar("mIoU/Val", val_metrics['miou'], epoch)
            self.writer.add_scalar("Dice/Train", train_metrics['dice'], epoch)
            self.writer.add_scalar("Dice/Val", val_metrics['dice'], epoch)
            self.writer.add_scalar("LearningRate", current_lr, epoch)
            
            # Save Checkpoint based on best Validation mIoU
            val_miou = val_metrics['miou']
            if val_miou > best_val_miou:
                best_val_miou = val_miou
                patience_counter = 0
                checkpoint_path = os.path.join(self.checkpoint_dir, "best_model.pth")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_miou': val_miou,
                    'val_loss': val_loss
                }, checkpoint_path)
                self.logger.info(f"[*] New best validation mIoU: {val_miou:.4f}. Model checkpoint saved.")
            else:
                patience_counter += 1
                self.logger.info(f"[-] No improvement. Early stopping counter: {patience_counter}/{self.early_stopping_patience}")
                
            # Periodic saving
            periodic_path = os.path.join(self.checkpoint_dir, "latest_model.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
            }, periodic_path)
            
            # Early Stopping check
            if patience_counter >= self.early_stopping_patience:
                self.logger.warning(f"Early stopping triggered after {epoch+1} epochs.")
                break
                
        self.writer.close()
        self.logger.info("Training complete. Best validation mIoU: {:.4f}".format(best_val_miou))
