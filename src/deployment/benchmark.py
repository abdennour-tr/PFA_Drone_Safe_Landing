import time
import numpy as np
import torch
import os
from src.utils.logger import setup_logger

logger = setup_logger("benchmark", "outputs/logs/benchmark.log")

def benchmark_pytorch(model: torch.nn.Module, img_size: tuple = (512, 512), num_runs: int = 100) -> tuple:
    """
    Benchmarks standard PyTorch FP32 inference latency and FPS on CPU.
    """
    model.eval()
    dummy_input = torch.randn(1, 3, img_size[0], img_size[1])
    
    # Warmup
    logger.info("Running PyTorch FP32 Warmup...")
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
            
    # Measure
    logger.info(f"Running PyTorch FP32 Benchmark ({num_runs} iterations)...")
    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            _ = model(dummy_input)
            end = time.perf_counter()
            latencies.append((end - start) * 1000.0) # in ms
            
    mean_lat = np.mean(latencies)
    std_lat = np.std(latencies)
    fps = 1000.0 / mean_lat
    
    logger.info(f"[*] PyTorch FP32 - Latency: {mean_lat:.2f}ms ± {std_lat:.2f}ms | FPS: {fps:.2f}")
    return mean_lat, fps

def benchmark_onnx(onnx_path: str, img_size: tuple = (512, 512), num_runs: int = 100) -> tuple:
    """
    Benchmarks ONNX Runtime inference latency and FPS on CPU.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        logger.warning("[-] onnxruntime is not installed. Skipping ONNX benchmark.")
        return 0.0, 0.0
        
    if not os.path.exists(onnx_path):
        logger.warning(f"[-] ONNX model file not found at {onnx_path}. Skipping ONNX benchmark.")
        return 0.0, 0.0
        
    # Initialize ONNX Session on CPU
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    dummy_input = np.random.randn(1, 3, img_size[0], img_size[1]).astype(np.float32)
    
    # Warmup
    logger.info("Running ONNX Warmup...")
    for _ in range(10):
        _ = session.run(None, {input_name: dummy_input})
        
    # Measure
    logger.info(f"Running ONNX Benchmark ({num_runs} iterations)...")
    latencies = []
    for _ in range(num_runs):
        start = time.perf_counter()
        _ = session.run(None, {input_name: dummy_input})
        end = time.perf_counter()
        latencies.append((end - start) * 1000.0) # in ms
        
    mean_lat = np.mean(latencies)
    std_lat = np.std(latencies)
    fps = 1000.0 / mean_lat
    
    logger.info(f"[*] ONNX Runtime - Latency: {mean_lat:.2f}ms ± {std_lat:.2f}ms | FPS: {fps:.2f}")
    return mean_lat, fps

def run_benchmark_comparison(
    model: torch.nn.Module,
    quantized_model: torch.nn.Module,
    onnx_path: str,
    img_size: tuple = (512, 512),
    num_runs: int = 100
) -> dict:
    """
    Runs and prints comparison for PyTorch FP32, PyTorch INT8, and ONNX Runtime CPU.
    """
    results = {}
    
    # 1. PyTorch FP32
    mean_fp32, fps_fp32 = benchmark_pytorch(model, img_size, num_runs)
    results["PyTorch FP32"] = {"latency": mean_fp32, "fps": fps_fp32}
    
    # 2. PyTorch INT8 (Quantized)
    if quantized_model is not None:
        mean_int8, fps_int8 = benchmark_pytorch(quantized_model, img_size, num_runs)
        results["PyTorch INT8 (Quantized)"] = {"latency": mean_int8, "fps": fps_int8}
        
    # 3. ONNX CPU
    mean_onnx, fps_onnx = benchmark_onnx(onnx_path, img_size, num_runs)
    results["ONNX Runtime"] = {"latency": mean_onnx, "fps": fps_onnx}
    
    # Pretty print summary table
    logger.info("\n" + "="*50 + "\n" + " BENCHMARK LATENCY & FPS COMPARISON (CPU) ".center(50, "=") + "\n" + "="*50)
    logger.info(f"{'Backend':<30} | {'Latency (ms)':<12} | {'FPS':<8}")
    logger.info("-" * 56)
    for backend, val in results.items():
        logger.info(f"{backend:<30} | {val['latency']:>12.2f} | {val['fps']:>8.2f}")
    logger.info("=" * 56)
    
    return results
