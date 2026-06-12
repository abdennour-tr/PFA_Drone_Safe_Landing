import os
import yaml
import torch
import torch.optim as optim
from src.data.datamodule import get_dataloaders
from src.models import get_model
from src.training.losses import CombinedLoss, DeepSupervisionLoss
from src.training.trainer import Trainer
from src.evaluation.evaluator import Evaluator
from src.utils.logger import setup_logger

def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Ensure reproducible behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    # Load settings
    config = load_config()
    set_seed(config["dataset"]["seed"])
    
    # Setup directories
    checkpoint_dir = config["outputs"]["checkpoint_dir"]
    log_dir = config["outputs"]["log_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    logger = setup_logger("train_main", os.path.join(log_dir, "train_main.log"))
    logger.info("Starting drone safe landing training pipeline...")
    
    # 1. Prepare Data
    logger.info("Initializing DataLoaders...")
    train_loader, val_loader, test_loader = get_dataloaders(
        image_dir=config["dataset"]["image_dir"],
        mask_dir=config["dataset"]["mask_dir"],
        img_size=tuple(config["dataset"]["img_size"]),
        batch_size=config["dataloader"]["batch_size"],
        val_split=config["dataset"]["val_split"],
        test_split=config["dataset"]["test_split"],
        num_workers=config["dataloader"]["num_workers"],
        seed=config["dataset"]["seed"]
    )
    
    # 2. Build Model
    logger.info(f"Instantiating model: {config['model']['architecture']} with encoder {config['model']['encoder_name']}...")
    model = get_model(
        model_name=config["model"]["architecture"],
        encoder_name=config["model"]["encoder_name"],
        encoder_weights=config["model"]["encoder_weights"],
        num_classes=config["model"]["num_classes"],
        deep_supervision=config["model"]["deep_supervision"]
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # 3. Setup Loss, Optimizer, and Scheduler
    ignore_index = -100 # Standard PyTorch ignore label
    base_loss = CombinedLoss(
        ce_weight=config["training"]["loss"]["ce_weight"],
        dice_weight=config["training"]["loss"]["dice_weight"],
        ignore_index=ignore_index
    )
    
    if config["model"]["deep_supervision"]:
        # Assign weights to deep supervision aux heads: main, dec2_aux, dec3_aux, dec4_aux
        criterion = DeepSupervisionLoss(base_loss=base_loss, weights=[1.0, 0.4, 0.2, 0.1])
    else:
        criterion = base_loss
        
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"]
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["training"]["epochs"],
        eta_min=1e-6
    )
    
    # 4. Train Loop
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=config["training"]["epochs"],
        grad_clip=config["training"]["gradient_clipping"],
        early_stopping_patience=config["training"]["early_stopping_patience"],
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir,
        use_amp=config["training"]["mixed_precision"]
    )
    
    # Run training
    trainer.fit()
    
    # 5. Evaluate on Test Dataset
    logger.info("Training complete. Starting final evaluation on test dataset...")
    # Load best checkpoint
    best_checkpoint_path = os.path.join(checkpoint_dir, "best_model.pth")
    if os.path.exists(best_checkpoint_path):
        checkpoint = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Loaded best model from epoch {checkpoint['epoch']+1} for evaluation.")
    
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        device=device,
        prediction_dir=config["outputs"]["prediction_dir"],
        log_dir=log_dir
    )
    
    # Run evaluations & generate prediction overlay visual plots
    test_metrics = evaluator.evaluate()
    evaluator.visualize_predictions(num_samples=5)
    
    logger.info("Training and final evaluation runs finished successfully!")

if __name__ == "__main__":
    main()
