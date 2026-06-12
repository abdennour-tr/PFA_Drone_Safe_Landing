import os
import torch
import subprocess
from src.utils.logger import setup_logger

logger = setup_logger("export", "outputs/logs/export.log")

def export_to_onnx(
    model: torch.nn.Module,
    output_path: str = "outputs/model.onnx",
    img_size: tuple = (512, 512)
) -> str:
    """
    Exports the PyTorch model to ONNX format.
    Ensures model is in eval mode, disabling deep supervision heads automatically.
    Uses dynamic axes for deployment flexibility.
    """
    logger.info("Starting ONNX export...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    model.eval()
    
    # Create dummy input matching the expected shape: (B, C, H, W)
    dummy_input = torch.randn(1, 3, img_size[0], img_size[1], device="cpu")
    
    try:
        # Export the model
        torch.onnx.export(
            model.to("cpu"), # Export on CPU for portability
            dummy_input,
            output_path,
            export_params=True,
            opset_version=15,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch_size", 2: "height", 3: "width"},
                "output": {0: "batch_size", 2: "height", 3: "width"}
            }
        )
        logger.info(f"[*] ONNX model successfully saved to: {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"[-] ONNX export failed: {e}")
        raise e

def export_to_tensorrt(
    onnx_path: str,
    output_path: str = "outputs/model.engine"
) -> str:
    """
    Builds a TensorRT Engine from the exported ONNX file.
    Runs trtexec if it is available in the system PATH.
    """
    logger.info("Starting TensorRT Engine build...")
    
    # Check if trtexec exists
    trtexec_found = False
    try:
        # Running 'where trtexec' or 'trtexec --help'
        result = subprocess.run(["where", "trtexec"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode == 0:
            trtexec_found = True
    except FileNotFoundError:
        pass
        
    if not trtexec_found:
        logger.warning(
            "[-] 'trtexec' executable was not found in the system PATH.\n"
            "TensorRT export requires an NVIDIA GPU and TensorRT installed on the system.\n"
            "To build the engine on a Jetson or CUDA system, execute the following command:\n"
            f"  trtexec --onnx={onnx_path} --saveEngine={output_path} --fp16"
        )
        return ""
        
    try:
        logger.info("Running trtexec compilation...")
        cmd = [
            "trtexec",
            f"--onnx={onnx_path}",
            f"--saveEngine={output_path}",
            "--fp16" # Enable FP16 precision
        ]
        
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode == 0:
            logger.info(f"[*] TensorRT Engine successfully saved to: {output_path}")
            return output_path
        else:
            logger.error(f"[-] trtexec failed with output:\n{result.stderr}")
            return ""
    except Exception as e:
        logger.error(f"[-] TensorRT building failed: {e}")
        return ""
