import numpy as np
import cv2
import torch
import torch.nn.functional as F
from src.utils.colormap import CLASS_NAMES, COLOR_PALETTE

def identify_safe_landing_zone(
    pred_logits: np.ndarray or torch.Tensor,
    config: dict
) -> dict:
    """
    Identifies the safest emergency landing zone from the predicted segmentation logits.
    
    Algorithm:
    1. Segregates classes into Safe (e.g. paved-area, grass) and Obstacles (all others).
    2. Performs Distance Transform to find the largest obstacle-free circle.
    3. Calculates SafeScore = free_area - obstacle_penalty (where penalty scales with proximity to critical obstacles).
    4. Computes landing confidence level from logits.
    
    Args:
        pred_logits: Model outputs (numpy array or PyTorch Tensor) of shape (C, H, W).
        config: Loaded project configuration dictionary.
        
    Returns:
        dict: {
            "center_x": float,
            "center_y": float,
            "radius": float,
            "safe_score": float,
            "confidence": float,
            "safe_mask": np.ndarray (H, W),
            "critical_mask": np.ndarray (H, W)
        }
    """
    # If it's a PyTorch Tensor, convert to numpy
    if isinstance(pred_logits, torch.Tensor):
        # Apply softmax to get probabilities
        probs = F.softmax(pred_logits, dim=0).detach().cpu().numpy()
        pred_mask = np.argmax(probs, axis=0)
    else:
        # Assume it's a probability map already
        probs = pred_logits
        pred_mask = np.argmax(probs, axis=0)
        
    H, W = pred_mask.shape
    
    # Read parameters from config
    lz_config = config.get("landing_zone", {})
    safe_classes = lz_config.get("safe_classes", ["paved-area", "grass"])
    critical_obstacles = lz_config.get("critical_obstacles", ["person", "dog", "car", "bicycle", "water", "pool"])
    min_radius = lz_config.get("min_radius_px", 30)
    penalty_weight = lz_config.get("obstacle_penalty_weight", 5.0)
    
    # Map class names to indices
    safe_indices = [CLASS_NAMES.index(c) for c in safe_classes if c in CLASS_NAMES]
    critical_indices = [CLASS_NAMES.index(c) for c in critical_obstacles if c in CLASS_NAMES]
    
    # 1. Create binary masks
    # safe_mask: 1 where pixel belongs to a safe class, 0 otherwise
    safe_mask = np.isin(pred_mask, safe_indices).astype(np.uint8) * 255
    # critical_mask: 1 where critical obstacles are present, 0 otherwise
    critical_mask = np.isin(pred_mask, critical_indices).astype(np.uint8) * 255
    
    # 2. Distance Transform for safe landing areas (distance to nearest obstacle)
    dist_transform = cv2.distanceTransform(safe_mask, cv2.DIST_L2, 5)
    
    # Find the pixel with maximum distance from obstacles
    min_val, max_dist, min_loc, max_loc = cv2.minMaxLoc(dist_transform)
    center_x, center_y = max_loc
    radius = max_dist
    
    # 3. Calculate Obstacle Penalty based on proximity of center to critical obstacles
    # Invert critical mask to calculate distance of all points to critical obstacles
    non_critical_mask = (critical_mask == 0).astype(np.uint8) * 255
    critical_dist_transform = cv2.distanceTransform(non_critical_mask, cv2.DIST_L2, 5)
    
    # Get distance from proposed landing center to nearest critical obstacle
    dist_to_critical = critical_dist_transform[center_y, center_x]
    
    # Avoid division by zero
    eps = 1.0
    image_diagonal = np.sqrt(H**2 + W**2)
    
    # If a critical obstacle is extremely far or absent, penalty is 0
    if np.all(critical_mask == 0):
        obstacle_penalty = 0.0
    else:
        # Penalty is higher if critical obstacle is close (dist_to_critical is small)
        obstacle_penalty = penalty_weight * (image_diagonal / (dist_to_critical + eps))
        
    # Free area is proportional to the circle area: pi * r^2
    free_area = np.pi * (radius ** 2)
    
    # SafeScore = free_area - obstacle_penalty
    safe_score = free_area - obstacle_penalty
    
    # 4. Confidence level: average model probability of the safe class at the center circle
    # We create a circular mask at the landing zone and compute average probability
    circle_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.circle(circle_mask, (int(center_x), int(center_y)), int(max(radius, 1)), 1, -1)
    
    # Sum probabilities of safe classes
    safe_probs = np.sum(probs[safe_indices, :, :], axis=0) # (H, W)
    mean_safe_prob = np.mean(safe_probs[circle_mask == 1]) if np.any(circle_mask == 1) else 0.0
    
    # Overall confidence: combination of class probability and whether it meets the size constraint
    size_factor = min(radius / min_radius, 1.0) # 1.0 if radius >= min_radius
    confidence = float(mean_safe_prob * size_factor)
    
    return {
        "center_x": float(center_x),
        "center_y": float(center_y),
        "radius": float(radius),
        "safe_score": float(safe_score),
        "confidence": float(confidence),
        "safe_mask": safe_mask,
        "critical_mask": critical_mask
    }

def draw_landing_zone(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    radius: float,
    safe_score: float,
    confidence: float
) -> np.ndarray:
    """
    Draws the landing circle and overlays metrics onto the image.
    """
    annotated = image.copy()
    c_x, c_y, r = int(center_x), int(center_y), int(radius)
    
    # Draw green circle for landing boundary
    cv2.circle(annotated, (c_x, c_y), r, (0, 255, 0), 3)
    # Draw center point
    cv2.circle(annotated, (c_x, c_y), 5, (0, 0, 255), -1)
    
    # Add text banner
    overlay = annotated.copy()
    cv2.rectangle(overlay, (10, 10), (320, 110), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0, annotated)
    
    cv2.putText(annotated, f"SAFE LANDING ZONE", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(annotated, f"Center: ({c_x}, {c_y})", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(annotated, f"Radius: {r} px", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(annotated, f"SafeScore: {safe_score:.1f}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(annotated, f"Confidence: {confidence * 100:.1f}%", (20, 120) if confidence else (20,100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    return annotated
