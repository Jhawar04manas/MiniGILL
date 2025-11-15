import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from pathlib import Path
import json
import argparse
from models import MiniGILL
from dataset import CustomImageTextDataset, create_sample_dataset

def compute_loss(model, images, captions, device):
    """
    Simple MSE loss between mapped text and image embeddings
    """
    try:
        # Encode images - returns [batch_size, 768]
        image_embeddings = model.encode_image(images)
        
        # Ensure we have 768-dim output from image encoding
        if image_embeddings.shape[-1] != 768:
            print(f"ERROR: Image embedding wrong shape: {image_embeddings.shape}")
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # Encode text - handle list of captions
        if isinstance(captions, (list, tuple)):
            caption_text = captions[0] if len(captions) > 0 else "a picture"
        else:
            caption_text = str(captions)
        
        # Returns [1, 768]
        text_embeddings = model.encode_text(caption_text)
        
        # Ensure we have 768-dim output from text encoding
        if text_embeddings.shape[-1] != 768:
            print(f"ERROR: Text embedding wrong shape: {text_embeddings.shape}")
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # Map to visual space - returns [1, 768]
        mapped_embeddings = model.mapper(text_embeddings)
        
        # Ensure mapper output is 768-dim
        if mapped_embeddings.shape[-1] != 768:
            print(f"ERROR: Mapped embedding wrong shape: {mapped_embeddings.shape}")
            print(f"ERROR: This means MappingNetwork output_dim is not 768!")
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # Compute MSE loss
        loss = torch.nn.functional.mse_loss(mapped_embeddings, image_embeddings[:1])
        
        return loss
    
    except Exception as e:
        print(f"Loss computation error: {e}")
        return torch.tensor(0.0, device=device, requires_grad=True)

def train_epoch(model, dataloader, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    
    for batch_idx, (images, captions) in enumerate(dataloader):
        optimizer.zero_grad()
        
        try:
            loss = compute_loss(model, images, captions, device)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if (batch_idx + 1) % 5 == 0:
                print(f"Epoch [{epoch}], Step [{batch_idx + 1}], Loss: {loss.item():.4f}")
        
        except Exception as e:
            print(f"Error in batch {batch_idx}: {e}")
            continue
    
    avg_loss = total_loss / max(len(dataloader), 1)
    print(f"Epoch {epoch} - Average Loss: {avg_loss:.4f}\n")
    return avg_loss

def train(config_path: str = "config.json", output_dir: str = "checkpoints"):
    """Main training function"""
    
    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Setup device
    device = torch.device(config['training_config']['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    Path(output_dir).mkdir(exist_ok=True)
    
    # Initialize model
    print("Loading MiniGILL model...")
    model = MiniGILL(config['model_config']).to(device)
    
    # Setup optimizer (only for mapper)
    optimizer = Adam(
        model.get_trainable_params(),
        lr=config['training_config']['learning_rate']
    )
    
    # Prepare dataset
    data_dir = config['data_config']['data_dir']
    print(f"Preparing dataset from {data_dir}...")
    
    # Create sample dataset if doesn't exist
    if not Path(data_dir).exists():
        create_sample_dataset(data_dir)
    
    dataset = CustomImageTextDataset(
        data_dir,
        image_size=config['data_config']['image_size'],
        max_samples=config['data_config']['max_samples']
    )
    
    # Custom collate function for PIL images
    def collate_fn(batch):
        images, captions = zip(*batch)
        return list(images), list(captions)
    
    dataloader = DataLoader(
        dataset,
        batch_size=config['training_config']['batch_size'],
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )
    
    # Training loop
    print("\nStarting training...\n")
    best_loss = float('inf')
    
    for epoch in range(config['training_config']['epochs']):
        avg_loss = train_epoch(model, dataloader, optimizer, device, epoch + 1)
        
        # Save checkpoint
        if avg_loss < best_loss:
            best_loss = avg_loss
            checkpoint_path = Path(output_dir) / "best_model.pth"
            torch.save(model.mapper.state_dict(), checkpoint_path)
            print(f"Saved best model to {checkpoint_path}")
    
    # Save final model
    final_path = Path(output_dir) / "final_model.pth"
    torch.save(model.mapper.state_dict(), final_path)
    print(f"\nTraining complete! Final model saved to {final_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MiniGILL model")
    parser.add_argument('--config', default='config.json', help='Path to config file')
    parser.add_argument('--output', default='checkpoints', help='Output directory for checkpoints')
    args = parser.parse_args()
    
    train(args.config, args.output)