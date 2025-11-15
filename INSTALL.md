# MiniGILL Installation & Setup Guide

Complete step-by-step guide to get MiniGILL working on your system.

## Prerequisites

- **Python**: 3.8 or higher
- **GPU**: NVIDIA GPU with CUDA support (recommended, CPU possible but slow)
- **RAM**: 8GB+ (16GB recommended)
- **Storage**: ~15GB for models (automatic download on first run)

---

## Step 1: Clone/Download the Project

```bash
# Option A: Clone from GitHub (if available)
git clone https://github.com/your-repo/minigill.git
cd minigill

# Option B: Download files to a directory
mkdir minigill
cd minigill
# Place all .py files and .json files here
```

---

## Step 2: Create Virtual Environment

```bash
# Create venv
python -m venv venv

# Activate on Linux/Mac
source venv/bin/activate

# Activate on Windows
venv\Scripts\activate
```

---

## Step 3: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install all requirements
pip install -r requirements.txt
```

**If you encounter issues:**

```bash
# Try installing PyTorch separately (with CUDA support)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Then install other packages
pip install transformers diffusers Pillow numpy opencv-python accelerate safetensors
```

---

## Step 4: Verify Installation

Run the quick start verification:

```bash
python quickstart.py
```

**Expected output:**
```
✓ torch
✓ torchvision
✓ transformers
✓ diffusers
✓ Pillow
✓ GPU Available: NVIDIA GeForce RTX 3080 (or CPU if no GPU)
✓ All checks passed! System is ready.
```

---

## Step 5: Create Sample Dataset (Optional)

The system auto-creates a sample dataset, but you can also do it manually:

```bash
python dataset.py
```

This creates:
- `data/custom_dataset/images/` - 10 sample images
- `data/custom_dataset/captions.txt` - Image-caption pairs

---

## Step 6: First Run - Quick Demo

```bash
# Option 1: Automatic setup and demo
python quickstart.py

# Option 2: Manual demo
python inference.py
```

This will:
1. Download pretrained models (~8GB first time only)
2. Generate sample images
3. Save outputs to `generated_images/`

---

## Step 7: Train the Model

```bash
# Train with default config
python train.py

# Train with custom config
python train.py --config config.json --output checkpoints/
```

**Training output:**
```
Epoch 1 - Average Loss: 0.5342
Epoch 2 - Average Loss: 0.4823
...
Training complete! Final model saved to checkpoints/final_model.pth
```

---

## Step 8: Generate Images

```bash
# Interactive mode
python inference.py --interactive

# Single image
python inference.py --prompt "A cat sitting on a couch" --output cat.png

# Batch from file
echo "A red car" > prompts.txt
echo "A blue house" >> prompts.txt
python inference.py --batch prompts.txt --output generated_images/
```

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'torch'"

**Solution:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Issue: "CUDA out of memory"

**Solution 1:** Reduce batch size in `config.json`:
```json
"batch_size": 2
```

**Solution 2:** Use CPU (slower but works):
```json
"device": "cpu"
```

### Issue: "Models downloading very slowly"

**Normal behavior** - First run downloads ~8GB of models from Hugging Face. This is one-time.
You can check download progress in your home directory:
- Linux/Mac: `~/.cache/huggingface/`
- Windows: `%USERPROFILE%\.cache\huggingface\`

### Issue: "AttributeError: module 'diffusers' has no attribute 'StableDiffusionPipeline'"

**Solution:** Update diffusers:
```bash
pip install --upgrade diffusers
```

### Issue: "No GPU detected"

**Solution 1:** Check NVIDIA drivers:
```bash
nvidia-smi
```

**Solution 2:** Verify CUDA compatibility:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

**Solution 3:** Use CPU mode (edit `config.json`):
```json
"device": "cpu"
```

---

## Environment Variables (Advanced)

```bash
# Disable GPU (force CPU)
export CUDA_VISIBLE_DEVICES=""

# Set HF cache directory
export HF_HOME=/path/to/cache

# Disable analytics
export DISABLE_TELEMETRY=1
```

---

## File Checklist

After setup, you should have:

```
minigill/
├── ✓ models.py           # Core architecture
├── ✓ dataset.py          # Data loading
├── ✓ train.py            # Training script
├── ✓ inference.py        # Generation script
├── ✓ utils.py            # Utilities
├── ✓ quickstart.py       # Quick start
├── ✓ config.json         # Configuration
├── ✓ requirements.txt    # Dependencies
├── ✓ README.md           # Documentation
├── ✓ INSTALL.md          # This file
├── data/
│   └── custom_dataset/   # Dataset directory
├── checkpoints/          # Model weights (after training)
└── generated_images/     # Output images
```

---

## Quick Command Reference

```bash
# Setup
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Verify
python quickstart.py

# Train
python train.py

# Generate
python inference.py --interactive

# Batch generate
python inference.py --batch prompts.txt
```

---

## Performance Tips

| Task | Recommendation |
|------|-----------------|
| **Limited VRAM** | Reduce batch_size to 1-2 |
| **Faster training** | Reduce max_samples to 100 |
| **Better quality** | Increase epochs to 10+ |
| **Faster inference** | Use sd-turbo as generator |
| **Better quality** | Use ViT-L encoder (slower) |

---

## Next Steps

1. ✓ Installation complete - move to README.md for usage
2. Customize dataset - replace sample data with your own
3. Experiment with config.json settings
4. Fine-tune for your specific use case
5. Deploy as API or edge application

---

## Getting Help

1. Check `README.md` for detailed documentation
2. Review `inference.py` examples
3. Check config.json comments
4. Look at error messages (usually helpful!)
5. See "Troubleshooting" section above

---

**Status Check:**
Run `python utils.py` anytime to verify setup is correct!
