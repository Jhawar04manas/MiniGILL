#!/usr/bin/env python3
"""
MiniGILL Quick Start Script
Run this to verify installation and run demo
"""

import sys
import os
from pathlib import Path

def print_banner():
    print("\n" + "="*70)
    print("         🐟 MiniGILL - Lightweight Text-to-Image Generation 🐟")
    print("="*70 + "\n")

def check_requirements():
    """Check if all required packages are installed"""
    
    print("📋 Checking requirements...\n")
    
    required = {
        'torch': 'torch',
        'torchvision': 'torchvision',
        'transformers': 'transformers',
        'diffusers': 'diffusers',
        'PIL': 'Pillow'
    }
    
    missing = []
    for name, package in required.items():
        try:
            __import__(name)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} (MISSING)")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print(f"\nInstall with: pip install {' '.join(missing)}")
        return False
    
    print("\n✓ All requirements met!\n")
    return True

def setup_directories():
    """Create necessary project directories"""
    
    print("📁 Setting up directories...\n")
    
    dirs = [
        "data/custom_dataset/images",
        "checkpoints",
        "generated_images",
        "logs"
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"  ✓ Created {dir_path}/")
    
    print()

def create_sample_dataset():
    """Create sample dataset for quick testing"""
    
    print("🖼️  Creating sample dataset...\n")
    
    try:
        from dataset import create_sample_dataset
        create_sample_dataset("./data/custom_dataset")
        print("  ✓ Sample dataset created\n")
        return True
    except Exception as e:
        print(f"  ✗ Error creating dataset: {e}\n")
        return False

def check_gpu():
    """Check GPU availability"""
    
    print("🎮 Checking GPU...\n")
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✓ GPU Available: {torch.cuda.get_device_name(0)}")
            print(f"  ✓ CUDA Version: {torch.version.cuda}")
            print(f"  ✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")
            return True
        else:
            print("  ⚠ GPU NOT available - will use CPU (slower)\n")
            return False
    except Exception as e:
        print(f"  ✗ Error checking GPU: {e}\n")
        return False

def run_demo():
    """Run quick demo"""
    
    print("🎬 Running demo...\n")
    
    try:
        import torch
        from models import MiniGILL
        import json
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load config
        with open("config.json", 'r') as f:
            config = json.load(f)
        
        print(f"  Loading model on {device}...")
        model = MiniGILL(config['model_config']).to(device)
        
        print("  Model loaded!")
        
        # Test text encoding
        test_text = "A cat sitting on a couch"
        print(f"\n  Testing text encoding: '{test_text}'")
        
        with torch.no_grad():
            embedding = model.encode_text(test_text)
            print(f"  ✓ Text embedding shape: {embedding.shape}")
            print(f"  ✓ Embedding mean: {embedding.mean().item():.4f}")
        
        print("\n  ✓ Demo completed successfully!\n")
        return True
        
    except Exception as e:
        print(f"  ✗ Error running demo: {e}\n")
        import traceback
        traceback.print_exc()
        return False

def print_next_steps():
    """Print next steps"""
    
    print("="*70)
    print("🚀 NEXT STEPS")
    print("="*70)
    print("""
1. TRAIN THE MODEL:
   python train.py
   
2. GENERATE IMAGES:
   python inference.py --interactive
   
3. USE CUSTOM DATASET:
   - Place images in: data/custom_dataset/images/
   - Update captions in: data/custom_dataset/captions.txt
   - Modify config.json (increase max_samples)
   - Run: python train.py
   
4. EXPLORE THE CODE:
   - models.py          → Model architecture
   - dataset.py         → Data loading
   - train.py          → Training loop
   - inference.py      → Image generation
   - config.json       → Configuration options
   - README.md         → Full documentation
   
5. CUSTOMIZE:
   - Change image generator: "image_generator" in config.json
   - Increase model capacity: "hidden_dim" in config.json
   - Use larger dataset: "max_samples" in config.json
   - Fine-tune LLM: Modify models.py (requires GPU)

6. DEPLOY:
   - Convert mapper to ONNX for edge devices
   - Create API endpoint with FastAPI
   - Package with Docker for distribution

📚 Documentation: See README.md for detailed information
💬 Questions: Check inference.py for usage examples
""")
    print("="*70 + "\n")

def main():
    """Main setup routine"""
    
    print_banner()
    
    # Check requirements
    if not check_requirements():
        print("\n❌ Please install missing packages and try again.")
        sys.exit(1)
    
    # Setup
    setup_directories()
    create_sample_dataset()
    check_gpu()
    
    # Run demo
    print("="*70)
    print("VERIFICATION")
    print("="*70 + "\n")
    
    if run_demo():
        print("✓ All checks passed! System is ready.\n")
    else:
        print("⚠ Demo had issues. Check error messages above.\n")
    
    # Next steps
    print_next_steps()

if __name__ == "__main__":
    main()
