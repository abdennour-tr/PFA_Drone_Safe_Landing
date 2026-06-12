import os
import yaml
import torch
from src.models import get_model
from src.deployment.export import export_to_onnx, export_to_tensorrt
from src.deployment.benchmark import run_benchmark_comparison
from src.utils.optimization import apply_dynamic_quantization
from src.utils.logger import setup_logger

def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    checkpoint_dir = config["outputs"]["checkpoint_dir"]
    log_dir = config["outputs"]["log_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    logger = setup_logger("export_main", os.path.join(log_dir, "export_main.log"))
    logger.info("Initializing Edge-AI optimization & export pipeline...")
    
    # 1. Build Model
    model = get_model(
        model_name=config["model"]["architecture"],
        encoder_name=config["model"]["encoder_name"],
        encoder_weights=config["model"]["encoder_weights"],
        num_classes=config["model"]["num_classes"],
        deep_supervision=config["model"]["deep_supervision"]
    )
    
    # Load weights if best_model checkpoint exists
    best_model_path = os.path.join(checkpoint_dir, "best_model.pth")
    if os.path.exists(best_model_path):
        logger.info(f"Loading trained weights from {best_model_path}...")
        checkpoint = torch.load(best_model_path, map_location="cpu")
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info("[*] Successfully loaded best model weights.")
    else:
        logger.warning(
            f"[-] No checkpoint found at {best_model_path}.\n"
            "Proceeding with random weights for demonstration and pipeline export verification."
        )
        
    model.eval()
    
    # 2. Export to ONNX
    onnx_path = "outputs/model.onnx"
    img_size = tuple(config["dataset"]["img_size"])
    export_to_onnx(model, onnx_path, img_size=img_size)
    
    # 3. Export to TensorRT Engine
    engine_path = "outputs/model.engine"
    export_to_tensorrt(onnx_path, engine_path)
    
    # 4. Apply INT8 Dynamic Quantization
    quantized_model = apply_dynamic_quantization(model)
    quantized_path = os.path.join(checkpoint_dir, "quantized_model.pth")
    try:
        torch.save(quantized_model.state_dict(), quantized_path)
        logger.info(f"[*] Saved quantized model weights to: {quantized_path}")
    except Exception as e:
        logger.warning(f"Could not save quantized model state: {e}")
        
    # 5. Run Latency and FPS Benchmark Comparison
    logger.info("Running inference latency and FPS benchmarks...")
    run_benchmark_comparison(
        model=model,
        quantized_model=quantized_model,
        onnx_path=onnx_path,
        img_size=img_size,
        num_runs=50 # Use 50 runs for standard benchmarking
    )
    
    logger.info("Edge-AI optimization and export run completed successfully.")

if __name__ == "__main__":
    main()
