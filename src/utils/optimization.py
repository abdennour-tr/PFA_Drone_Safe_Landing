import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from src.utils.logger import setup_logger

logger = setup_logger("optimization", "outputs/logs/optimization.log")

def apply_dynamic_quantization(model: nn.Module) -> nn.Module:
    """
    Applies PyTorch Dynamic Quantization to the model.
    Converts floating-point weights to 8-bit integers (INT8) for faster CPU inference.
    """
    logger.info("Applying dynamic quantization to model...")
    try:
        # Dynamic quantization is supported out of the box on CPU
        quantized_model = torch.quantization.quantize_dynamic(
            model,
            {nn.Linear, nn.Conv2d}, # Quantize linear and conv layers if supported by the backend
            dtype=torch.qint8
        )
        logger.info("[*] Dynamic quantization completed successfully.")
        return quantized_model
    except Exception as e:
        logger.warning(f"[-] Dynamic quantization encountered issues: {e}. Returning original model.")
        return model

def apply_l1_pruning(model: nn.Module, amount: float = 0.2) -> nn.Module:
    """
    Applies L1 Unstructured Pruning to all Conv2d weights.
    Prunes the specified fraction (amount) of lowest-magnitude connections.
    Makes the pruning permanent by removing the masks.
    """
    logger.info(f"Applying L1 Unstructured Pruning (Fraction: {amount})...")
    pruned_count = 0
    try:
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                # Apply L1 unstructured pruning to the 'weight' parameter
                prune.l1_unstructured(module, name='weight', amount=amount)
                # Remove the pruning hook to make the zeroing-out permanent
                prune.remove(module, 'weight')
                pruned_count += 1
                
        logger.info(f"[*] Pruning applied to {pruned_count} Conv2d layers. Sparsity level: {amount * 100:.1f}%.")
        return model
    except Exception as e:
        logger.error(f"[-] Pruning failed: {e}")
        return model
