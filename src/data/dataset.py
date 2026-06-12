import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.utils.colormap import rgb_to_label

class DroneDataset(Dataset):
    """
    Custom PyTorch Dataset for Graz Semantic Drone Dataset.
    Validates image-mask alignment, loads images/masks, maps RGB mask colors to class indices,
    and applies Albumentations transforms.
    """
    def __init__(
        self,
        image_dir: str,
        mask_dir: str,
        filenames: list,
        img_size: tuple = (512, 512),
        transform: A.Compose = None,
        is_train: bool = True
    ):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.filenames = filenames
        self.img_size = img_size
        self.is_train = is_train
        
        # Verify dataset coherence
        self.valid_files = self._validate_coherence()
        
        # Default transforms if none provided
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._get_default_transforms()
            
    def _validate_coherence(self) -> list:
        """
        Validates that each image file has a corresponding mask file.
        Returns a list of valid filenames.
        """
        valid_filenames = []
        for name in self.filenames:
            # Basename without extension (e.g. '000')
            base_name, _ = os.path.splitext(name)
            img_path = os.path.join(self.image_dir, f"{base_name}.jpg")
            mask_path = os.path.join(self.mask_dir, f"{base_name}.png")
            
            if os.path.exists(img_path) and os.path.exists(mask_path):
                valid_filenames.append(base_name)
            else:
                # Log warning or skip
                print(f"Warning: Missing pair for {base_name}. Image exists: {os.path.exists(img_path)}, Mask exists: {os.path.exists(mask_path)}")
                
        if len(valid_filenames) == 0:
            raise RuntimeError(f"No coherent image-mask pairs found between {self.image_dir} and {self.mask_dir}!")
            
        return valid_filenames

    def _get_default_transforms(self) -> A.Compose:
        """
        Returns basic resize and tensor conversion transforms.
        """
        return A.Compose([
            A.Resize(height=self.img_size[0], width=self.img_size[1], interpolation=cv2.INTER_LINEAR),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])

    def __len__(self) -> int:
        return len(self.valid_files)

    def __getitem__(self, idx: int) -> tuple:
        base_name = self.valid_files[idx]
        
        img_path = os.path.join(self.image_dir, f"{base_name}.jpg")
        mask_path = os.path.join(self.mask_dir, f"{base_name}.png")
        
        # Load image (OpenCV loads BGR, convert to RGB)
        image = cv2.imread(img_path)
        if image is None:
            raise IOError(f"Could not load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load mask
        mask_rgb = cv2.imread(mask_path)
        if mask_rgb is None:
            raise IOError(f"Could not load mask: {mask_path}")
        mask_rgb = cv2.cvtColor(mask_rgb, cv2.COLOR_BGR2RGB)
        
        # Fast vector mapping RGB to Class Index (0-23)
        mask_idx = rgb_to_label(mask_rgb)
        
        # Apply albumentations transforms
        augmented = self.transform(image=image, mask=mask_idx)
        image_tensor = augmented['image']
        mask_tensor = augmented['mask'].long() # Convert to PyTorch LongTensor for CE Loss
        
        return image_tensor, mask_tensor
