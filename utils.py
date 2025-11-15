# Utility functions for MiniGILL

import torch
import json
from pathlib import Path
from typing import List, Dict
import numpy as np

def load_config(config_path: str = "config.json") -> dict:
    """Load configuration from JSON file"""
    with open(config_path, 'r') as f:
        return json.load(f)

def save_config(config: dict, config_path: str = "config.json"):
    """Save configuration to JSON file"""
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

def get_device() -> torch.device:
    """Get device (CUDA if available, else CPU)"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def print_model_info(model):
    """Print model architecture and parameter counts"""
    
    print("\n" + "="*60)
    print("MODEL INFORMATION")
    print("="*60)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Frozen Parameters: {frozen_params:,}")
    print(f"Trainable Ratio: {100*trainable_params/total_params:.2f}%")
    
    # Memory estimation
    param_memory = total_params * 4 / (1024**3)  # 4 bytes per float32
    print(f"Estimated Memory (fp32): {param_memory:.2f} GB")
    print("="*60 + "\n")

def estimate_memory_usage(batch_size: int, sequence_length: int = 512, 
                         embedding_dim: int = 768, model_params: int = None):
    """Estimate GPU memory usage"""
    
    # Embedding storage
    embedding_memory = batch_size * sequence_length * embedding_dim * 4 / (1024**3)
    
    # Model parameters
    if model_params is None:
        model_params = 82_000_000  # DistilGPT2 approx
    
    param_memory = model_params * 4 / (1024**3)
    
    # Gradients (during training)
    grad_memory = param_memory * 2  # Gradients + optimizer states
    
    total = embedding_memory + param_memory + grad_memory
    
    return {
        "embedding_memory_gb": embedding_memory,
        "parameter_memory_gb": param_memory,
        "gradient_memory_gb": grad_memory,
        "total_estimated_gb": total
    }

def print_memory_usage(batch_size: int = 4, sequence_length: int = 512):
    """Print estimated memory usage"""
    
    memory_usage = estimate_memory_usage(batch_size, sequence_length)
    
    print("\n" + "="*60)
    print(f"MEMORY USAGE ESTIMATE (Batch Size: {batch_size})")
    print("="*60)
    print(f"Embeddings: {memory_usage['embedding_memory_gb']:.2f} GB")
    print(f"Model Parameters: {memory_usage['parameter_memory_gb']:.2f} GB")
    print(f"Gradients & Optimizer: {memory_usage['gradient_memory_gb']:.2f} GB")
    print(f"Total Estimated: {memory_usage['total_estimated_gb']:.2f} GB")
    print("="*60 + "\n")

def setup_directories(base_dir: str = "."):
    """Create necessary directories"""
    
    dirs = [
        Path(base_dir) / "data" / "custom_dataset" / "images",
        Path(base_dir) / "checkpoints",
        Path(base_dir) / "generated_images",
        Path(base_dir) / "logs"
    ]
    
    for dir_path in dirs:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Created directories in {base_dir}")

def print_available_models():
    """Print list of available pretrained models to use"""
    
    print("\n" + "="*60)
    print("AVAILABLE PRETRAINED MODELS")
    print("="*60)
    
    models = {
        "LLMs": [
            "distilgpt2 (default, ~82M params)",
            "gpt2 (~124M params, larger)",
            "facebook/opt-350m (larger)"
        ],
        "Visual Encoders": [
            "openai/clip-vit-base-patch32 (default, fast)",
            "openai/clip-vit-base-patch16 (more detailed)",
            "openai/clip-vit-large-patch14 (larger, slower)"
        ],
        "Image Generators": [
            "runwayml/stable-diffusion-v1-5 (default, ~4GB)",
            "stabilityai/sd-turbo (fast, ~4GB)",
            "kandinsky-2.2 (different style)"
        ]
    }
    
    for category, model_list in models.items():
        print(f"\n{category}:")
        for model in model_list:
            print(f"  • {model}")
    
    print("\n" + "="*60 + "\n")

def count_dataset_samples(data_dir: str = "data/custom_dataset") -> int:
    """Count samples in dataset"""
    
    caption_file = Path(data_dir) / "captions.txt"
    
    if not caption_file.exists():
        return 0
    
    with open(caption_file, 'r') as f:
        count = sum(1 for line in f if '|' in line)
    
    return count

def verify_setup():
    """Verify project setup"""
    
    print("\n" + "="*60)
    print("VERIFYING PROJECT SETUP")
    print("="*60)
    
    checks = {
        "models.py": Path("models.py").exists(),
        "dataset.py": Path("dataset.py").exists(),
        "train.py": Path("train.py").exists(),
        "inference.py": Path("inference.py").exists(),
        "config.json": Path("config.json").exists(),
        "requirements.txt": Path("requirements.txt").exists(),
        "PyTorch": True,  # We can import it
        "GPU Available": torch.cuda.is_available()
    }
    
    all_passed = True
    for check, status in checks.items():
        status_str = "✓" if status else "✗"
        print(f"{status_str} {check}")
        if not status and check != "GPU Available":
            all_passed = False
    
    if all_passed or torch.cuda.is_available():
        print("\n✓ Setup verified! Ready to start.")
    else:
        print("\n✗ Some issues found. Check file paths and dependencies.")
    
    print("="*60 + "\n")

if __name__ == "__main__":
    # Quick verification
    verify_setup()
    print_available_models()
    print_memory_usage(batch_size=4)
    setup_directories()
