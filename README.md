# MiniGILL - Lightweight Version of GILL

A downsampled, GPU-efficient implementation of the GILL (Generating Images with Large Language Models) for text-to-image generation on constrained hardware.

## 📁 Project Structure

```
minigill/
├── models.py              # Core MiniGILL architecture
├── dataset.py             # Custom dataset loader with sample creation
├── train.py               # Training script with contrastive loss
├── inference.py           # Inference and demo script
├── config.json            # Configuration file (tune this!)
├── requirements.txt       # Dependencies
├── README.md              # This file
├── checkpoints/           # Saved model weights (generated during training)
│   ├── best_model.pth
│   └── final_model.pth
├── data/                  # Dataset directory (generated or add custom)
│   └── custom_dataset/
│       ├── images/        # Image files
│       └── captions.txt   # Image-caption pairs
└── generated_images/      # Output generated images
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Create/Prepare Dataset

The project auto-creates a sample dataset, but you can add your own:

```bash
# Auto-create sample dataset (10 dummy images)
python dataset.py
```

**Custom Dataset Format:**
```
data/custom_dataset/
├── images/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
└── captions.txt
```

**captions.txt format** (pipe-separated):
```
img1.jpg | A red car on a sunny day
img2.jpg | A blue house with white windows
img3.jpg | A cat sleeping on a couch
...
```

### 3. Configure Model (Optional)

Edit `config.json` to tune:

```json
{
  "model_config": {
    "hidden_dim": 512,          // Mapper hidden dimension (↓ for faster)
    "embed_dim": 768            // Embedding dimension (CLIP standard)
  },
  "training_config": {
    "batch_size": 4,            // ↓ if OOM (out of memory)
    "learning_rate": 0.0001,
    "epochs": 5
  },
  "data_config": {
    "max_samples": 500          // ↓ for faster prototyping
  }
}
```

### 4. Train the Model

```bash
# Default training with sample dataset
python train.py

# With custom config
python train.py --config config.json --output checkpoints/
```

**Training Notes:**
- Only the **mapper network** is trained (frozen CLIP + DistilGPT2)
- Uses **contrastive loss** to align text↔image embeddings
- Checkpoints saved every epoch
- Training takes ~5-10 minutes on GPU with sample dataset

### 5. Generate Images (Inference)

```bash
# Interactive demo
python inference.py --interactive

# Single image generation
python inference.py --prompt "A red car on a sunny day" --output car.png

# Batch generation from file
echo "A red car" > prompts.txt
echo "A blue house" >> prompts.txt
python inference.py --batch prompts.txt --output generated_images/

# Demo with default prompts
python inference.py
```

## 🧠 Architecture Overview

### MiniGILL Components

| Component | Model | Role | Status |
|-----------|-------|------|--------|
| **LLM** | DistilGPT2 | Encode text → embeddings | Frozen |
| **Visual Encoder** | CLIP ViT-B/32 | Encode images → embeddings | Frozen |
| **Mapper** | 2-layer MLP | Map text embedding → visual space | **Trained** |
| **Image Generator** | Stable Diffusion 1.5 | Generate images from visual embedding | Frozen |

### Data Flow

```
Text Input
    ↓
[DistilGPT2] → Text Embedding (768-dim)
    ↓
[2-layer MLP Mapper] → Visual Embedding (768-dim)
    ↓
[Stable Diffusion] → Generated Image
```

## 📊 Key Differences from Original GILL

| Aspect | Original GILL | MiniGILL |
|--------|---------------|----------|
| LLM | OPT-6.7B | DistilGPT2 (lightweight) |
| Visual Encoder | CLIP ViT-L (big) | CLIP ViT-B/32 (small) |
| Mapper | 4-layer Transformer | 2-layer MLP |
| Dataset Size | 3.3M (CC3M) | 500 (custom) |
| Training Time | 48 hours (2×A6000) | ~10 mins (1×GPU) |
| Model Size | ~500MB | ~96MB (mapper only) |

## 💾 Model Weights

- **Mapper weights**: ~3MB (saved in checkpoints/)
- **Full frozen models**: Auto-downloaded from Hugging Face on first run
- **Total disk space**: ~8-10GB (first run includes downloading models)

## 🔧 Customization

### Use Different Image Generator

```python
# In config.json, change:
"image_generator": "Kandinsky-2.2"  # or "sd-turbo"
```

### Increase Model Capacity

```python
# In config.json:
"hidden_dim": 1024,     # ↑ for better performance
"mapper_type": "4layer_transformer"  # ↑ for more capacity
```

### Use Larger Dataset

- Prepare dataset following the format above
- Update `data_config.max_samples` in config.json
- Set `batch_size` lower if GPU runs out of memory

## ⚠️ Troubleshooting

| Issue | Solution |
|-------|----------|
| **CUDA Out of Memory** | Reduce batch_size in config.json (try 2 or 1) |
| **Slow Downloads** | First run downloads models from Hugging Face (~8GB) |
| **No GPU Available** | Change `"device": "cuda"` → `"device": "cpu"` in config.json (much slower) |
| **Generation Quality Poor** | Increase training epochs or dataset size |

## 📚 Resources

- **Original GILL Paper**: https://arxiv.org/abs/2305.17431
- **CLIP**: https://github.com/openai/CLIP
- **Stable Diffusion**: https://huggingface.co/runwayml/stable-diffusion-v1-5
- **DistilGPT2**: https://huggingface.co/distilgpt2

## 🎯 Next Steps

1. **Collect more data**: Replace sample dataset with 500+ real image-caption pairs
2. **Fine-tune components**: Unfreeze and train CLIP encoder with adapter layers (LoRA)
3. **Add retrieval**: Pre-compute CLIP embeddings of a large image corpus for retrieval
4. **Deploy**: Convert to ONNX and deploy on edge devices
5. **Multi-modal dialog**: Add conversation history handling

## 📝 License

Apache 2.0 (matching original GILL repository)

## 🤝 Citation

If you use this code, please cite:

```bibtex
@article{koh2023generating,
  title={Generating Images with Multimodal Language Models},
  author={Koh, Jing Yu and Fried, Daniel and Salakhutdinov, Ruslan},
  journal={NeurIPS},
  year={2023}
}
```

---

**Author's Note**: This is a lightweight research implementation. For production use, consider the official GILL repository.
