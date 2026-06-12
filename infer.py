import os
import argparse
import yaml
import cv2
import numpy as np
import torch
from src.models import get_model
from src.deployment.landing_zone import identify_safe_landing_zone, draw_landing_zone
from src.utils.colormap import label_to_rgb
from src.utils.logger import setup_logger

def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def preprocess_image(image_path: str, img_size: tuple) -> tuple:
    """
    Loads and preprocesses an image for PyTorch model inference.
    Returns: (preprocessed_tensor, original_bgr_image)
    """
    orig_img = cv2.imread(image_path)
    if orig_img is None:
        raise IOError(f"Failed to load image: {image_path}")
        
    # Preprocess
    img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (img_size[1], img_size[0]), interpolation=cv2.INTER_LINEAR)
    
    # Normalize (ImageNet standard)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_norm = (img_resized.astype(np.float32) / 255.0 - mean) / std
    
    # Convert to Tensor (1, C, H, W)
    tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).float()
    return tensor, orig_img

def main():
    parser = argparse.ArgumentParser(description="Drone Safe Landing Zone Inference")
    parser.add_argument("--image", type=str, default=None, help="Path to input drone image")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    args = parser.parse_args()
    
    config = load_config(args.config)
    log_dir = config["outputs"]["log_dir"]
    checkpoint_dir = config["outputs"]["checkpoint_dir"]
    prediction_dir = config["outputs"]["prediction_dir"]
    img_size = tuple(config["dataset"]["img_size"])
    
    logger = setup_logger("inference", os.path.join(log_dir, "inference.log"))
    logger.info("Initializing drone landing zone inference...")
    
    # Select default image if none provided
    img_path = args.image
    if img_path is None:
        image_dir = config["dataset"]["image_dir"]
        all_imgs = sorted([f for f in os.listdir(image_dir) if f.endswith('.jpg')])
        if len(all_imgs) == 0:
            logger.error(f"No JPG images found in {image_dir}!")
            return
        img_path = os.path.join(image_dir, all_imgs[0])
        
    logger.info(f"Loading input image: {img_path}")
    inputs, orig_img = preprocess_image(img_path, img_size)
    
    # 1. Build Model
    model = get_model(
        model_name=config["model"]["architecture"],
        encoder_name=config["model"]["encoder_name"],
        encoder_weights=config["model"]["encoder_weights"],
        num_classes=config["model"]["num_classes"],
        deep_supervision=config["model"]["deep_supervision"]
    )
    
    # Load weights
    best_model_path = os.path.join(checkpoint_dir, "best_model.pth")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if os.path.exists(best_model_path):
        logger.info(f"Loading trained weights from {best_model_path}...")
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info("[*] Successfully loaded best model weights.")
    else:
        logger.warning(f"[-] No checkpoint found at {best_model_path}. Using random weights.")
        
    model = model.to(device)
    model.eval()
    inputs = inputs.to(device)
    
    # 2. Run Segmentation Inference
    logger.info("Running model forward pass...")
    with torch.no_grad():
        outputs = model(inputs)
        # Deep supervision output is a list, main prediction is at index 0
        main_pred = outputs[0] if isinstance(outputs, list) else outputs
        # Remove batch dim: (C, H, W)
        pred_logits = main_pred.squeeze(0)
        
    # 3. Identify Safe Landing Zone
    logger.info("Running landing zone search algorithm (Distance Transform)...")
    lz_info = identify_safe_landing_zone(pred_logits, config)
    
    # Map landing coordinates back to original image scale
    orig_h, orig_w = orig_img.shape[:2]
    scale_y = orig_h / img_size[0]
    scale_x = orig_w / img_size[1]
    
    orig_center_x = lz_info["center_x"] * scale_x
    orig_center_y = lz_info["center_y"] * scale_y
    orig_radius = lz_info["radius"] * min(scale_x, scale_y)
    
    logger.info(
        f"\n" + "="*40 + "\n" + " LANDING ZONE LOGS ".center(40, "=") + "\n" + "="*40 + "\n"
        f"Landing Center (X, Y): ({orig_center_x:.1f}, {orig_center_y:.1f})\n"
        f"Available Radius:      {orig_radius:.1f} px\n"
        f"Safety Score:          {lz_info['safe_score']:.1f}\n"
        f"Confidence Level:      {lz_info['confidence'] * 100:.1f}%\n"
        + "="*40
    )
    
    # 4. Render and Save Outputs
    annotated_img = draw_landing_zone(
        orig_img,
        orig_center_x,
        orig_center_y,
        orig_radius,
        lz_info["safe_score"],
        lz_info["confidence"]
    )
    
    os.makedirs(prediction_dir, exist_ok=True)
    save_path = os.path.join(prediction_dir, "landing_zone_result.png")
    cv2.imwrite(save_path, annotated_img)
    logger.info(f"[*] Saved annotated landing zone visual to {save_path}")
    
    # Optional: Save segmented mask overlay
    pred_mask = torch.argmax(pred_logits, dim=0).cpu().numpy()
    pred_rgb = label_to_rgb(pred_mask)
    # Scale up prediction mask to original size
    pred_rgb_resized = cv2.resize(pred_rgb, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    pred_rgb_resized_bgr = cv2.cvtColor(pred_rgb_resized, cv2.COLOR_RGB2BGR)
    
    overlay_img = cv2.addWeighted(orig_img, 0.6, pred_rgb_resized_bgr, 0.4, 0)
    overlay_save_path = os.path.join(prediction_dir, "segmentation_overlay.png")
    cv2.imwrite(overlay_save_path, overlay_img)
    logger.info(f"[*] Saved color-coded segmentation overlay to {overlay_save_path}")

if __name__ == "__main__":
    main()
