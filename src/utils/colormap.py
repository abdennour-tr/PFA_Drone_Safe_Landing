import numpy as np

# Official Graz Semantic Drone Dataset 24 Class Names
CLASS_NAMES = [
    "unlabeled",
    "paved-area",
    "dirt",
    "grass",
    "gravel",
    "water",
    "rocks",
    "pool",
    "vegetation",
    "roof",
    "wall",
    "window",
    "door",
    "fence",
    "fence-pole",
    "person",
    "dog",
    "car",
    "bicycle",
    "tree",
    "bald-tree",
    "ar-marker",
    "obstacle",
    "conflicting"
]

# Official RGB values for each class
COLOR_PALETTE = np.array([
    [0, 0, 0],         # 0: unlabeled
    [128, 64, 128],    # 1: paved-area
    [130, 76, 0],      # 2: dirt
    [0, 102, 0],       # 3: grass
    [112, 103, 87],    # 4: gravel
    [28, 42, 168],     # 5: water
    [48, 41, 30],      # 6: rocks
    [0, 50, 89],       # 7: pool
    [107, 142, 35],    # 8: vegetation
    [70, 70, 70],      # 9: roof
    [102, 102, 156],   # 10: wall
    [254, 228, 12],    # 11: window
    [254, 148, 12],    # 12: door
    [190, 153, 153],   # 13: fence
    [153, 153, 153],   # 14: fence-pole
    [255, 22, 96],     # 15: person
    [102, 51, 0],      # 16: dog
    [9, 143, 150],     # 17: car
    [119, 11, 32],     # 18: bicycle
    [51, 51, 0],       # 19: tree
    [190, 250, 190],   # 20: bald-tree
    [112, 150, 146],   # 21: ar-marker
    [2, 135, 115],     # 22: obstacle
    [255, 0, 0]        # 23: conflicting
], dtype=np.uint8)

# Precompute 1D color hash mapping using Lookup Table (LUT)
# Hash: R << 16 + G << 8 + B (Max hash = 16,777,215)
LUT_SIZE = 256 * 256 * 256
_rgb_to_idx_lut = np.zeros(LUT_SIZE, dtype=np.uint8)

# Build Lookup Table (lut)
for idx, rgb in enumerate(COLOR_PALETTE):
    hash_val = (int(rgb[0]) << 16) + (int(rgb[1]) << 8) + int(rgb[2])
    _rgb_to_idx_lut[hash_val] = idx

def rgb_to_label(rgb_mask: np.ndarray) -> np.ndarray:
    """
    Convert an RGB mask of shape (H, W, 3) to a class index mask of shape (H, W).
    Utilizes a precomputed Lookup Table for sub-millisecond execution.
    """
    assert rgb_mask.ndim == 3 and rgb_mask.shape[-1] == 3, "Input mask must have shape (H, W, 3)"
    # Compute 1D hash value for each pixel
    hash_mask = (rgb_mask[..., 0].astype(np.int32) << 16) + \
                (rgb_mask[..., 1].astype(np.int32) << 8) + \
                rgb_mask[..., 2].astype(np.int32)
    return _rgb_to_idx_lut[hash_mask]

def label_to_rgb(label_mask: np.ndarray) -> np.ndarray:
    """
    Convert a class index mask of shape (H, W) to an RGB mask of shape (H, W, 3)
    for visual evaluation or plotting.
    """
    assert label_mask.ndim == 2, "Input mask must have shape (H, W)"
    # Handle values outside [0, 23] by clipping or wrapping
    clipped_labels = np.clip(label_mask, 0, len(COLOR_PALETTE) - 1).astype(np.int64)
    return COLOR_PALETTE[clipped_labels]
