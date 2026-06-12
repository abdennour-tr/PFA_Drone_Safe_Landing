import os
import cv2
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.data.dataset import DroneDataset

def get_train_transforms(img_size: tuple) -> A.Compose:
    """
    Returns data augmentation pipeline for training.
    """
    return A.Compose([
        A.Resize(height=img_size[0], width=img_size[1], interpolation=cv2.INTER_LINEAR),
        # Spatial Augmentations
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=30, border_mode=cv2.BORDER_CONSTANT, value=0, p=0.5),
        # Pixel-level Augmentations
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.9),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.9),
        ], p=0.3),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=0.9),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.9),
        ], p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

def get_val_transforms(img_size: tuple) -> A.Compose:
    """
    Returns basic validation/test transforms (resize and normalize only).
    """
    return A.Compose([
        A.Resize(height=img_size[0], width=img_size[1], interpolation=cv2.INTER_LINEAR),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

def get_dataloaders(
    image_dir: str,
    mask_dir: str,
    img_size: tuple = (512, 512),
    batch_size: int = 4,
    val_split: float = 0.15,
    test_split: float = 0.15,
    num_workers: int = 2,
    seed: int = 42
) -> tuple:
    """
    Splits the dataset and prepares PyTorch DataLoaders for train, val, and test splits.
    Returns: (train_loader, val_loader, test_loader)
    """
    # Get all image filenames (match .jpg extensions)
    all_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.jpg')])
    
    # First split off test set
    train_val_files, test_files = train_test_split(
        all_files, 
        test_size=test_split, 
        random_state=seed
    )
    
    # Calculate adjusted validation split size for the remaining files
    adjusted_val_split = val_split / (1.0 - test_split)
    
    # Split training and validation set
    train_files, val_files = train_test_split(
        train_val_files, 
        test_size=adjusted_val_split, 
        random_state=seed
    )
    
    print(f"[Dataset] Train samples: {len(train_files)}, Val samples: {len(val_files)}, Test samples: {len(test_files)}")
    
    # Instantiate custom datasets
    train_dataset = DroneDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        filenames=train_files,
        img_size=img_size,
        transform=get_train_transforms(img_size)
    )
    
    val_dataset = DroneDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        filenames=val_files,
        img_size=img_size,
        transform=get_val_transforms(img_size)
    )
    
    test_dataset = DroneDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        filenames=test_files,
        img_size=img_size,
        transform=get_val_transforms(img_size)
    )
    
    # Build DataLoaders
    # Note: pin_memory=True is beneficial when transferring tensors to GPU.
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )
    
    return train_loader, val_loader, test_loader
