# -*- coding: utf-8 -*-
"""
Created on Sat May 31 02:37:20 2025

@author: Ami
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from einops import rearrange, repeat
from math import sqrt
import matplotlib.pyplot as plt
from datetime import datetime

# Configuration
class Config:
    # Model architecture
    input_channels = 1  # Assuming single band input
    hidden_dim = 128
    num_heads = 8
    num_layers = 6
    diffusion_steps = 1000
    
    # Training
    batch_size = 16
    learning_rate = 1e-4
    epochs = 1 # changed from 1000
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Data
    image_size = 256  # Assuming 256x256 images
    num_timesteps = 2  # 1993 and 2023 inputs
    pred_timestep = 2053  # Target prediction year

config = Config()

# Temporal Transformer Encoder
class TemporalTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Positional embeddings for years
        self.year_embedding = nn.Embedding(200, config.hidden_dim)  # Now covers 1900-2100
        
        # Image patch embedding
        self.patch_embed = nn.Conv2d(config.input_channels, config.hidden_dim, kernel_size=16, stride=16)
        
        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
        
        # Output projection
        self.proj = nn.Linear(config.hidden_dim, config.hidden_dim)
        
    def forward(self, x, years):
        """
        x: (batch, timesteps, channels, height, width)
        years: (batch, timesteps)
        """
        # More detailed shape validation
        if x.size(1) != years.size(1):
            raise ValueError(
                f"Timestep mismatch: got {x.size(1)} images but {years.size(1)} years. "
                f"Shapes - x: {x.shape}, years: {years.shape}\n"
                "Expected matching timesteps in dimension 1"
            )
    
        # Model input validation
        assert x.dim() == 5, f"Expected (B,T,C,H,W), got {x.shape}"
        assert years.dim() == 2, f"Expected (B,T), got {years.shape}"
        assert x.size(1) == years.size(1), "Timestep mismatch"

        batch_size, timesteps = x.shape[0], x.shape[1]
        
        # Embed each image
        patches = []
        for t in range(timesteps):
            img = x[:, t]
            patch = self.patch_embed(img)  # (batch, hidden_dim, h', w')
            patch = rearrange(patch, 'b c h w -> b (h w) c')
            patches.append(patch)
        
        # Combine patches and add year embeddings
        year_emb = self.year_embedding(years - 1900)  # (batch, timesteps, hidden_dim)
        year_emb = repeat(year_emb, 'b t c -> b t (h w) c', h=16, w=16)  # Match patch dimensions
        
        patches = torch.stack(patches, dim=1)  # (batch, timesteps, num_patches, hidden_dim)
        patches = patches + year_emb
        
        # Flatten for transformer
        patches = rearrange(patches, 'b t p c -> (b p) t c')
        
        # Transformer encoding
        encoded = self.transformer(patches)
        encoded = rearrange(encoded, '(b p) t c -> b t p c', b=batch_size)
        
        # Average over time
        encoded = encoded.mean(dim=1)  # (batch, num_patches, hidden_dim)
        encoded = self.proj(encoded)
        
        return encoded

# Diffusion Model
class DiffusionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Timestep embedding
        self.timestep_embed = nn.Sequential(
            nn.Linear(1, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim)
        )
        
        # Conditional projection
        self.cond_proj = nn.Linear(config.hidden_dim * 16*16, config.hidden_dim)
        
        # U-Net for diffusion
        self.unet = UNet(config)
        
    def forward(self, x, t, cond):
        """
        x: noisy image (batch, channels, height, width)
        t: timestep (batch,)
        cond: conditioning from transformer (batch, num_patches, hidden_dim)
        """
        batch_size = x.shape[0]
        
        # Process conditioning
        cond = rearrange(cond, 'b (h w) c -> b c h w', h=16, w=16)
        cond = rearrange(cond, 'b c h w -> b (c h w)')
        cond = self.cond_proj(cond)
        
        # Timestep embedding
        t = t.float() / self.config.diffusion_steps
        t = t.unsqueeze(1)  # (batch, 1)
        t_emb = self.timestep_embed(t)  # (batch, hidden_dim)
        
        # Combine conditioning
        context = cond + t_emb
        
        # Predict noise
        noise_pred = self.unet(x, context)
        
        return noise_pred

# Simplified U-Net for diffusion
class UNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Down blocks
        self.down1 = nn.Sequential(
            nn.Conv2d(config.input_channels, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        # Middle block with attention
        self.mid = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.GroupNorm(8, 256),
            nn.SiLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.GroupNorm(8, 256),
            nn.SiLU()
        )
        
        # Up blocks
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU()
        )
        
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, config.input_channels, 3, padding=1)
        )
        
        # Context projection
        self.context_proj = nn.Linear(config.hidden_dim, 256)
        
    def forward(self, x, context):
        # Project context
        context = self.context_proj(context)
        context = context.unsqueeze(-1).unsqueeze(-1)  # (batch, 256, 1, 1)
        
        # Downsample
        x1 = self.down1(x)
        x2 = self.down2(x1)
        
        # Middle with context
        x_mid = self.mid(x2)
        x_mid = x_mid * context
        
        # Upsample
        x_up = self.up1(x_mid)
        x_up = x_up + x2[:, :, :x_up.shape[2], :x_up.shape[3]]
        out = self.up2(x_up)
        
        return out

# Dataset
class LCDataset(Dataset):
    def __init__(self, image_paths, years, image_size=256):
        """
        image_paths: list of lists, each sublist contains paths for one sample's timesteps
        years: list of lists, corresponding years for each image
        """
        self.image_paths = r"D:\SUS\DCP\lc_1\outputs"
        self.years = years
        self.image_size = image_size
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Input validation
        assert 0 <= idx < len(self), f"Index {idx} out of range"
        # Load images (in practice you'd use a proper image loading library)
        # Load images (2 timesteps)
        img_1993 = np.load(f"1993_rae_knn6_band1-m_{idx}.npy").astype(np.float32)  # example
        img_2023 = np.load(f"2023_rae_knn6_band1-m_{idx}.npy").astype(np.float32)
        images = np.stack([img_1993, img_2023])  # Shape (2, H, W)
        
        # Corresponding years
        years = np.array([1993, 2023], dtype=np.int64)

        # Add channel dimension if needed
        if images.ndim == 3:
            images = images[:, np.newaxis, :, :]  # Shape (2, 1, H, W)
            
        return torch.from_numpy(images), torch.from_numpy(years)
    
        images = []
        for path in self.image_paths[idx]:
            
            # Actual image loading
            img = np.random.randn(1, self.image_size, self.image_size).astype(np.float32)
            # Normalize to [-1, 1] range
            img = (img - img.min()) / (img.max() - img.min())  # First to [0,1]
            img = img * 2 - 1  # Then to [-1,1]
            
            images.append(img.astype(np.float32))
        
        images = np.stack(images)  # (timesteps, channels, height, width)
               
        # Validate years
        years = np.array(self.years[idx], dtype=np.int64)
        assert years.shape == (2,), f"Expected 2 years, got {years.shape}"
        assert 1900 <= years.min() and years.max() <= 2099, f"Invalid year range {years}"

        # return torch.from_numpy(images), torch.from_numpy(years)
        return torch.from_numpy(images).float(), torch.from_numpy(years).long()

# Diffusion process utilities
def linear_beta_schedule(timesteps):
    scale = 1000 / timesteps
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)

def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

# Training loop
def train(model, diffusion, loader, optimizer, device):
    for images, years in loader:
        # Batch validation
        assert isinstance(images, torch.Tensor), f"Expected tensor, got {type(images)}"
        assert images.dtype == torch.float32, f"Expected float32, got {images.dtype}"
        assert images.min() >= -1 and images.max() <= 1, "Pixel values out of [-1,1] range"
        assert years.dtype == torch.int64, f"Expected int64, got {years.dtype}"
        
        # Move to device
        images, years = images.to(device), years.to(device)
    model.train()
    diffusion.train()  
    
    total_loss = 0
    for batch_idx, (images, years) in enumerate(loader):
    # Convert to correct types and move to device
        # Ensure correct types
        images = images.float().to(device)  # Explicit float32
        years = years.long().to(device)     # Explicit long
        
        batch_size = images.shape[0]
        
        # Forward pass
        # Encode historical sequence
        cond = model(images, years)
        
        # Sample random timestep
        t = torch.randint(0, config.diffusion_steps, (batch_size,), device=device)
        # Sample random noise
        noise = torch.randn_like(images[:, -1])  # Predict last image in sequence

        # Add noise to images
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)
        
        # Noise schedule
        sqrt_alphas_cumprod_t = extract(sqrt_alphas_cumprod, t, images[:, -1].shape)
        sqrt_one_minus_alphas_cumprod_t = extract(sqrt_one_minus_alphas_cumprod, t, images[:, -1].shape)
        noisy_image = sqrt_alphas_cumprod_t * images[:, -1] + sqrt_one_minus_alphas_cumprod_t * noise
        
        # Predict noise
        noise_pred = diffusion(noisy_image.float(), t, cond)  # Ensure float32

        # Compute loss
        loss = F.mse_loss(noise_pred, noise)
        
        # Backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)

# Sampling function
@torch.no_grad()
def sample(model, diffusion, cond_years, device, image_size=256):
    """
    cond_years: years for conditioning (e.g., [1993, 2023])
    """
    model.eval()
    diffusion.eval()
    
    # For demo purposes, we'll create fake conditioning data
    # In practice, you'd load real historical images
    batch_size = 1
    cond_images = torch.randn(batch_size, len(cond_years), 1, image_size, image_size).to(device)
    years = torch.tensor([cond_years], dtype=torch.long).to(device)
    
    # Encode conditioning
    cond = model(cond_images, years)
    
    # Sample from diffusion model
    img = torch.randn(batch_size, 1, image_size, image_size).to(device)
    
    for i in reversed(range(0, config.diffusion_steps)):
        t = torch.full((batch_size,), i, dtype=torch.long, device=device)
        
        # Predict noise
        noise_pred = diffusion(img, t, cond)
        
        # Reverse diffusion step
        sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        sqrt_recipm1_alphas = torch.sqrt(1.0 / alphas - 1)
        
        sqrt_recip_alphas_t = extract(sqrt_recip_alphas, t, img.shape)
        sqrt_recipm1_alphas_t = extract(sqrt_recipm1_alphas, t, img.shape)
        
        # x0 = (img - sqrt_recipm1_alphas_t * noise_pred) / sqrt_recip_alphas_t
        # Direction pointing to x_t
        model_mean = sqrt_recip_alphas_t * (img - sqrt_recipm1_alphas_t * noise_pred)
        
        if i == 0:
            img = model_mean
        else:
            posterior_variance_t = extract(posterior_variance, t, img.shape)
            noise = torch.randn_like(img)
            img = model_mean + torch.sqrt(posterior_variance_t) * noise
    
    return img

# Prepare diffusion schedule
timesteps = config.diffusion_steps
betas = linear_beta_schedule(timesteps)
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

# Initialize models
# After defining config
config = Config()
temporal_transformer = TemporalTransformer(config).to(config.device)
diffusion_model = DiffusionModel(config).to(config.device)
optimizer = torch.optim.AdamW(
    list(temporal_transformer.parameters()) + list(diffusion_model.parameters()),
    lr=config.learning_rate
)

'''
# After defining config
config = Config()
temporal_transformer = TemporalTransformer(config).float().to(config.device)
diffusion_model = DiffusionModel(config).float().to(config.device)
optimizer = torch.optim.AdamW(
    list(temporal_transformer.parameters()) + list(diffusion_model.parameters()),
    lr=config.learning_rate
)

'''
# Example dataset - replace with your actual data
# In practice, you'd load your 1993 and 2023 land cover images
image_paths = [
    [f"1993_rae_knn6_band1-m.tif", f"2023_rae_knn6_band1-m.tif"] for _ in range(100)
]
years = [[1993, 2023] for _ in range(100)]
dataset = LCDataset(image_paths, years, config.image_size)
loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)

# Training
for epoch in range(config.epochs):
    loss = train(temporal_transformer, diffusion_model, loader, optimizer, config.device)
    print(f"Epoch {epoch+1}/{config.epochs}, Loss: {loss:.4f}")
    
    if (epoch + 1) % 100 == 0:
        # Sample a prediction for 2053
        sampled_image = sample(temporal_transformer, diffusion_model, [1993, 2023], config.device)
        
        # Visualize (in practice you'd save or process this properly)
        plt.imshow(sampled_image[0, 0].cpu().numpy(), cmap='viridis')
        plt.title(f"Predicted LC for 2053 (Epoch {epoch+1})")
        plt.colorbar()
        plt.show()

# Save models
torch.save({
    'temporal_transformer': temporal_transformer.state_dict(),
    'diffusion_model': diffusion_model.state_dict(),
    'optimizer': optimizer.state_dict(),
}, 'lc_diffusion_model.pth')