# Inference script for MiniGILL

import torch
from pathlib import Path
import json
import argparse
from models import MiniGILL
from PIL import Image

def load_model(config_path: str = "config.json", checkpoint_path: str = None):
    """Load trained MiniGILL model"""
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize model
    model = MiniGILL(config['model_config']).to(device)
    
    # Load checkpoint if provided
    if checkpoint_path and Path(checkpoint_path).exists():
        mapper_state = torch.load(checkpoint_path, map_location=device)
        model.mapper.load_state_dict(mapper_state)
        print(f"Loaded checkpoint from {checkpoint_path}")
    
    model.eval()
    return model, device

def generate_image_from_text(model, device, text: str, output_path: str = "generated_image.png"):
    """Generate image from text prompt"""
    
    print(f"Generating image for prompt: '{text}'")
    
    with torch.no_grad():
        image = model.generate_image(
            text,
            num_inference_steps=25,
            guidance_scale=7.5
        )
    
    image.save(output_path)
    print(f"Image saved to {output_path}")
    return image

def encode_and_visualize(model, device, text: str):
    """Encode text and show embedding"""
    
    print(f"\nEncoding text: '{text}'")
    
    with torch.no_grad():
        text_embedding = model.encode_text(text)
        visual_embedding = model.mapper(text_embedding)
    
    print(f"Text embedding shape: {text_embedding.shape}")
    print(f"Visual embedding shape: {visual_embedding.shape}")
    print(f"Visual embedding (first 10 dims): {visual_embedding[0][:10].cpu().numpy()}")

def interactive_demo(model, device):
    """Interactive demo for text-to-image generation"""
    
    print("\n" + "="*60)
    print("MiniGILL Interactive Demo")
    print("="*60)
    print("Commands:")
    print("  'gen <prompt>' - Generate image from prompt")
    print("  'embed <text>'  - Show text embedding")
    print("  'quit'          - Exit demo")
    print("="*60 + "\n")
    
    counter = 0
    while True:
        user_input = input("Enter command: ").strip()
        
        if user_input.lower() == 'quit':
            print("Exiting...")
            break
        
        elif user_input.lower().startswith('gen '):
            prompt = user_input[4:].strip()
            if prompt:
                output_path = f"generated_{counter:03d}.png"
                generate_image_from_text(model, device, prompt, output_path)
                counter += 1
        
        elif user_input.lower().startswith('embed '):
            text = user_input[6:].strip()
            if text:
                encode_and_visualize(model, device, text)
        
        else:
            print("Invalid command. Try again.")

def batch_generate(model, device, prompts: list, output_dir: str = "generated_images"):
    """Generate multiple images from prompts"""
    
    Path(output_dir).mkdir(exist_ok=True)
    
    print(f"\nGenerating {len(prompts)} images...\n")
    
    for i, prompt in enumerate(prompts):
        output_path = Path(output_dir) / f"image_{i:03d}.png"
        generate_image_from_text(model, device, prompt, str(output_path))
    
    print(f"\nAll images saved to {output_dir}/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniGILL Inference")
    parser.add_argument('--config', default='config.json', help='Path to config file')
    parser.add_argument('--checkpoint', default='checkpoints/best_model.pth', help='Path to model checkpoint')
    parser.add_argument('--prompt', help='Text prompt for generation')
    parser.add_argument('--interactive', action='store_true', help='Launch interactive demo')
    parser.add_argument('--batch', help='Path to file with prompts (one per line)')
    parser.add_argument('--output', default='generated.png', help='Output image path')
    
    args = parser.parse_args()
    
    # Load model
    model, device = load_model(args.config, args.checkpoint)
    
    if args.interactive:
        # Interactive demo
        interactive_demo(model, device)
    
    elif args.batch:
        # Batch generation
        with open(args.batch, 'r') as f:
            prompts = [line.strip() for line in f if line.strip()]
        batch_generate(model, device, prompts)
    
    elif args.prompt:
        # Single generation
        generate_image_from_text(model, device, args.prompt, args.output)
    
    else:
        # Default demo
        test_prompts = [
            "A red car on a sunny day",
            "A blue house with white windows",
            "A cat sleeping on a couch"
        ]
        print("Running demo with sample prompts...\n")
        batch_generate(model, device, test_prompts, "demo_outputs")
