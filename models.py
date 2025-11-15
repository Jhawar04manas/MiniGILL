import torch
import torch.nn as nn
from transformers import GPT2Tokenizer, GPT2Model, CLIPProcessor, CLIPModel
from diffusers import StableDiffusionPipeline
from typing import Optional, Tuple

class MappingNetwork(nn.Module):
    """2-layer MLP to map LLM embeddings to visual space"""
    def __init__(self, input_dim: int = 768, hidden_dim: int = 768, output_dim: int = 768):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x

class MiniGILL(nn.Module):
    """
    Lightweight GILL model combining:
    - DistilGPT2 as LLM
    - CLIP ViT-B/32 as visual encoder
    - 2-layer MLP mapper with 768->768->768 dims (FIXED)
    - Stable Diffusion for generation
    """
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        
        # Load pretrained models (frozen)
        self.tokenizer = GPT2Tokenizer.from_pretrained('distilgpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token  # CRITICAL FIX
        self.llm = GPT2Model.from_pretrained('distilgpt2', output_hidden_states=True).to(self.device)
        self.llm.eval()
        
        # Freeze LLM
        for param in self.llm.parameters():
            param.requires_grad = False
        
        # Load CLIP for visual encoding
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.clip_model.eval()
        
        # Freeze CLIP
        for param in self.clip_model.parameters():
            param.requires_grad = False
        
        # Trainable mapping network - HARDCODED 768x768x768
        self.mapper = MappingNetwork(
            input_dim=768,
            hidden_dim=768,  # HARDCODED - NOT from config
            output_dim=768
        ).to(self.device)
        
        # Load Stable Diffusion pipeline (frozen)
        self.pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=torch.float32
        ).to(self.device)
        self.pipe.enable_attention_slicing()  # Memory optimization
        # Removed xformers - not available on CPU
        
    def encode_text(self, text: str) -> torch.Tensor:
        """Encode text using DistilGPT2"""
        tokens = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            outputs = self.llm(**tokens, output_hidden_states=True)
            hidden_states = outputs.last_hidden_state
            text_embedding = hidden_states.mean(dim=1)  # [1, 768]
        return text_embedding
    
    def encode_image(self, image) -> torch.Tensor:
        """Encode image using CLIP ViT-B/32"""
        inputs = self.clip_processor(images=image, return_tensors='pt').to(self.device)
        with torch.no_grad():
            image_embedding = self.clip_model.get_image_features(**inputs)
        return image_embedding
    
    def forward(self, text: str) -> torch.Tensor:
        """Forward pass: text -> LLM -> Mapper -> visual embedding"""
        text_embedding = self.encode_text(text)
        visual_embedding = self.mapper(text_embedding)
        return visual_embedding
    
    def generate_image(self, text: str, num_inference_steps: int = 25, guidance_scale: float = 7.5):
        """Generate image from text prompt"""
        with torch.no_grad():
            visual_embedding = self.forward(text)
        
        image = self.pipe(
            prompt=text,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=256,
            width=256
        ).images[0]
        
        return image
    
    def get_trainable_params(self):
        """Return only trainable parameters (mapper)"""
        return self.mapper.parameters()
    
    def to(self, device):
        """Move model to device"""
        super().to(device)
        self.device = device
        self.llm.to(device)
        self.clip_model.to(device)
        self.mapper.to(device)
        self.pipe.to(device)
        return self