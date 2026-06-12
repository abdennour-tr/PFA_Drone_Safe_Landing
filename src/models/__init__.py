import torch.nn as nn
from src.models.attention_unet import AttentionUNet
from src.models.unet_plusplus import UNetPlusPlus

def get_model(
    model_name: str,
    encoder_name: str = "efficientnet_b0",
    encoder_weights: str = "imagenet",
    num_classes: int = 24,
    deep_supervision: bool = True
) -> nn.Module:
    """
    Model factory function to build the requested segmentation model.
    """
    model_name_lower = model_name.lower().replace("-", "").replace("_", "")
    
    if model_name_lower == "attentionunet":
        return AttentionUNet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            num_classes=num_classes,
            deep_supervision=deep_supervision
        )
    elif model_name_lower == "unetplusplus":
        return UNetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            num_classes=num_classes,
            deep_supervision=deep_supervision
        )
    else:
        raise ValueError(f"Unknown model architecture: '{model_name}'. Available: 'attention_unet', 'unet_plusplus'")
