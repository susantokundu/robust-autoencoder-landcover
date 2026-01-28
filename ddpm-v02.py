
"""
Multi-Temporal DDPM for Land Cover Prediction

v01
- Uses RobAE+KMeans+GMM outputs (k=5) from 1993, 2003, 2013, 2023
- Predicts land cover for 2053 (+30 years from 2023)
- Includes temporal attention and uncertainty quantification

v02
ValueError: could not broadcast input array from shape (1173,2068) into shape (128,128)
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import rasterio
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from diffusers import DDPMScheduler
import matplotlib.pyplot as plt
from tqdm import tqdm
import time

import cv2

# --------------------------
# 1. CONFIGURATION
# --------------------------
class Config:
    # Interactive parameters
    PREDICTION_YEAR = int(input("Enter prediction year (e.g., 2053): "))
    K = int(input("Enter cluster count (k): "))
    BASE_DIR = "D:/SUS/DCP/lc_1/outputs"
    
    # Fixed parameters
    HISTORICAL_YEARS = [1993, 2003, 2013, 2023]
    IMG_SIZE = 128
    NUM_CLASSES = 5  # For k=5 clustering
    OUTPUT_DIR = f"{BASE_DIR}/ddpm_results/{PREDICTION_YEAR}_k{K}"
    
    # Training hyperparameters
    BATCH_SIZE = 8
    NUM_EPOCHS = 50
    NUM_TIMESTEPS = 1000
    LEARNING_RATE = 1e-4
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------
# 2. DATA HANDLING
# --------------------------
class LandCoverDataset(Dataset):
    def __init__(self, years, k):
        self.years = years
        self.k = k
        self.samples = self._prepare_samples()
        
    def _load_raster(self, year):
        path = f"{Config.BASE_DIR}/{year}_rae_knn-gmm{self.k}_band1.tif"
        with rasterio.open(path) as src:
            data = src.read(1)
            profile = src.profile.copy()
            nodata = profile.get('nodata', -9999)
            
            # Convert NoData to 255 and scale to [0,1]
            data = np.where(data == nodata, 255, data)
            
            # fix v02 starts
            # Resize to target size
            data_resized = cv2.resize(data.astype(np.float32), 
                                     (Config.IMG_SIZE, Config.IMG_SIZE), 
                                     interpolation=cv2.INTER_NEAREST)
            # fix v02 ends
            
            normalized = data.astype(np.float32) / (Config.NUM_CLASSES - 1)
            return normalized, profile

    def _prepare_samples(self):
        samples = []
        # Load all historical data
        historical_data = {}
        for year in self.years:
            data, profile = self._load_raster(year)
            historical_data[year] = {
                'data': data,
                'profile': profile
            }

        # Create training triplets: (past_sequence, time_delta, target)
        for i in range(len(self.years) - 1):
            for j in range(i + 1, len(self.years)):
                past_years = self.years[i:j]
                target_year = self.years[j]
                time_delta = target_year - self.years[j-1]  # Years since last observation
                
                past_sequence = [historical_data[y]['data'] for y in past_years]
                target = historical_data[target_year]['data']
                
                samples.append({
                    'past_sequence': past_sequence,
                    'time_delta': time_delta,
                    'target': target,
                    'profile': historical_data[target_year]['profile']
                })
                
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Pad sequence to max 4 time steps
        padded_sequence = np.zeros((4, Config.IMG_SIZE, Config.IMG_SIZE))
        past_sequence = sample['past_sequence']
        for i in range(min(len(past_sequence), 4)):
            padded_sequence[i] = past_sequence[i]
            
        # Convert to tensors
        padded_sequence = torch.tensor(padded_sequence, dtype=torch.float32)
        target = torch.tensor(sample['target'], dtype=torch.float32)
        time_delta = torch.tensor([sample['time_delta']], dtype=torch.float32)
        
        return padded_sequence, time_delta, target

# --------------------------
# 3. TEMPORAL FUSION MODEL
# --------------------------
class TemporalAttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.time_proj = nn.Linear(1, channels)
        self.query = nn.Conv2d(channels, channels, 1)
        self.key = nn.Conv2d(channels, channels, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.out_conv = nn.Conv2d(channels, channels, 1)
        
    def forward(self, x, time_delta):
        B, C, H, W = x.shape
        
        # Time embedding
        time_emb = F.relu(self.time_proj(time_delta))  # [B, C]
        time_emb = time_emb.view(B, C, 1, 1).expand(-1, -1, H, W)
        
        # Attention mechanism
        q = self.query(x + time_emb)
        k = self.key(x)
        v = self.value(x)
        
        attn = torch.sigmoid(q * k)
        out = x + attn * v
        return self.out_conv(out)

class TemporalFusionUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial_conv = nn.Conv2d(5, 64, kernel_size=3, padding=1)
        
        # Downsample blocks
        self.down1 = self._make_down_block(64, 128)
        self.down2 = self._make_down_block(128, 256)
        self.down3 = self._make_down_block(256, 512)
        
        # Middle blocks
        self.mid_conv1 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.mid_attn = TemporalAttentionBlock(512)
        self.mid_conv2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        
        # Upsample blocks
        self.up1 = self._make_up_block(1024, 256)  # 512 skip + 512
        self.up2 = self._make_up_block(512, 128)   # 256 skip + 256
        self.up3 = self._make_up_block(256, 64)    # 128 skip + 128
        
        # Final output
        self.final_conv = nn.Conv2d(64, 1, kernel_size=1)
        
    def _make_down_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.ReLU()
        )
    
    def _make_up_block(self, in_c, out_c):
        return nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.ReLU()
        )
    
    def forward(self, x, time_delta):
        # x: [B, 5, H, W] (4 temporal + 1 noise)
        x0 = F.relu(self.initial_conv(x))
        
        # Downsample path
        d1 = self.down1(x0)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        
        # Middle processing
        m = F.relu(self.mid_conv1(d3))
        m = self.mid_attn(m, time_delta)
        m = F.relu(self.mid_conv2(m))
        
        # Upsample path with skips
        u1 = self.up1(torch.cat([m, d3], dim=1))
        u2 = self.up2(torch.cat([u1, d2], dim=1))
        u3 = self.up3(torch.cat([u2, d1], dim=1))
        
        return self.final_conv(u3)

# --------------------------
# 4. DDPM TRAINING
# --------------------------
def train_ddpm():
    print("\n=== PREPARING TRAINING ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize dataset and loader
    dataset = LandCoverDataset(Config.HISTORICAL_YEARS, Config.K)
    dataloader = DataLoader(
        dataset, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=True,
        num_workers=4
    )
    print(f"Loaded {len(dataset)} training samples")
    
    # Initialize model and scheduler
    model = TemporalFusionUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE)
    scheduler = DDPMScheduler(num_train_timesteps=Config.NUM_TIMESTEPS)
    
    # Training loop
    print("\n=== STARTING TRAINING ===")
    for epoch in range(Config.NUM_EPOCHS):
        epoch_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{Config.NUM_EPOCHS}")
        
        for past_seq, time_delta, target in progress_bar:
            # Move data to device
            past_seq = past_seq.to(device)
            time_delta = time_delta.to(device)
            target = target.unsqueeze(1).to(device)  # Add channel dim
            
            # Random timestep
            timesteps = torch.randint(
                0, Config.NUM_TIMESTEPS, 
                (target.shape[0],), device=device
            )
            
            # Add noise to target
            noise = torch.randn_like(target)
            noisy_target = scheduler.add_noise(target, noise, timesteps)
            
            # Model input: past sequence + noisy target
            model_input = torch.cat([past_seq, noisy_target], dim=1)
            
            # Predict noise
            pred_noise = model(model_input, time_delta)
            
            # Compute loss
            loss = F.mse_loss(pred_noise, noise)
            
            # Optimization step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")
        
        # End of epoch
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} Complete | Avg Loss: {avg_loss:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % 10 == 0:
            ckpt_path = f"{Config.OUTPUT_DIR}/model_epoch{epoch+1}.pth"
            torch.save(model.state_dict(), ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")
    
    # Save final model
    final_path = f"{Config.OUTPUT_DIR}/temporal_ddpm_final.pth"
    torch.save(model.state_dict(), final_path)
    print(f"\nTraining complete! Model saved to {final_path}")

# --------------------------
# 5. PREDICTION
# --------------------------
def predict_future():
    print("\n=== PREPARING PREDICTION ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load historical data
    historical_data = {}
    for year in Config.HISTORICAL_YEARS:
        path = f"{Config.BASE_DIR}/{year}_rae_knn-gmm{Config.K}_band1.tif"
        with rasterio.open(path) as src:
            data = src.read(1)
            profile = src.profile.copy()
            nodata = profile.get('nodata', -9999)
            
            # Process data
            data = np.where(data == nodata, 255, data)
            
            # v02 fix on resize starts
            
            # RESIZE DATA TO TARGET SIZE
            data_resized = cv2.resize(data.astype(np.float32), 
                                     (Config.IMG_SIZE, Config.IMG_SIZE), 
                                     interpolation=cv2.INTER_NEAREST)
            # v02 fix on resize ends

            # Normalize            
            normalized = data.astype(np.float32) / (Config.NUM_CLASSES - 1)
            historical_data[year] = {
                'data': normalized,
                'profile': profile
            }

    # Prepare input sequence
    past_sequence = [historical_data[y]['data'] for y in Config.HISTORICAL_YEARS]
    time_delta = Config.PREDICTION_YEAR - Config.HISTORICAL_YEARS[-1]
    
    # Pad sequence to 4 time steps
    padded_sequence = np.zeros((4, Config.IMG_SIZE, Config.IMG_SIZE))
    for i in range(min(len(past_sequence), 4)):
        padded_sequence[i] = past_sequence[i]
    
    # Convert to tensor
    past_seq_tensor = torch.tensor(padded_sequence, dtype=torch.float32).unsqueeze(0).to(device)
    time_delta_tensor = torch.tensor([[time_delta]], dtype=torch.float32).to(device)
    
    # Initialize model
    model = TemporalFusionUNet().to(device)
    model_path = f"{Config.OUTPUT_DIR}/temporal_ddpm_final.pth"
    model.load_state_dict(torch.load(model_path))
    model.eval()
    print(f"Loaded trained model from {model_path}")
    
    # Initialize scheduler
    scheduler = DDPMScheduler(num_train_timesteps=Config.NUM_TIMESTEPS)
    
    # Generate multiple predictions for uncertainty
    num_ensemble = 5
    all_predictions = []
    
    print(f"\nGenerating {num_ensemble} predictions for uncertainty...")
    for i in range(num_ensemble):
        print(f"Prediction {i+1}/{num_ensemble}")
        # Start from random noise
        noisy_future = torch.randn((1, 1, Config.IMG_SIZE, Config.IMG_SIZE), device=device)
        
        # Denoising loop
        for t in tqdm(reversed(range(Config.NUM_TIMESTEPS)), desc="Denoising"):
            # Prepare model input
            model_input = torch.cat([past_seq_tensor, noisy_future], dim=1)
            
            # Predict noise
            with torch.no_grad():
                pred_noise = model(model_input, time_delta_tensor)
            
            # Update sample
            noisy_future = scheduler.step(pred_noise, t, noisy_future).prev_sample
        
        # Post-process
        future_pred = noisy_future.squeeze().cpu().numpy()
        future_pred = (future_pred * (Config.NUM_CLASSES - 1)).clip(0, Config.NUM_CLASSES - 1)
        all_predictions.append(future_pred)
    
    # Compute ensemble results
    stacked = np.stack(all_predictions)
    mean_pred = np.mean(stacked, axis=0).round().astype(np.uint8)
    std_pred = np.std(stacked, axis=0)
    
    # v02 fix on resize starts
    
    # RESIZE BACK TO ORIGINAL SIZE FOR SAVING
    original_profile = historical_data[2023]['profile']
    original_height, original_width = original_profile['height'], original_profile['width']
    
    # Resize predictions back to original size
    mean_pred_full = cv2.resize(mean_pred, (original_width, original_height), 
                               interpolation=cv2.INTER_NEAREST)
    std_pred_full = cv2.resize(std_pred, (original_width, original_height), 
                              interpolation=cv2.INTER_LINEAR)
    # v02 fix on resize ends
    
    # Save results
    def save_raster(data, path, profile):
        profile.update(
            dtype=rasterio.uint8,
            count=1,
            height=data.shape[0],
            width=data.shape[1],
            nodata=255
        )
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(data, 1)
    
    # Save mean prediction
    pred_path = f"{Config.OUTPUT_DIR}/{Config.PREDICTION_YEAR}_prediction_k{Config.K}.tif"
    save_raster(mean_pred, pred_path, historical_data[2023]['profile'])
    print(f"Saved prediction: {pred_path}")
    
    # Save uncertainty map
    uncertainty_path = f"{Config.OUTPUT_DIR}/{Config.PREDICTION_YEAR}_uncertainty_k{Config.K}.tif"
    save_raster((std_pred * 100).astype(np.uint8), uncertainty_path, historical_data[2023]['profile'])
    print(f"Saved uncertainty: {uncertainty_path}")
    
    # Visualize (using 128x128 for display)
    plt.figure(figsize=(15, 5))
    
    # v02 fix on resize starts
    
    # Display 2023 data (resized for comparison)
    data_2023_resized = cv2.resize(historical_data[2023]['data'], 
                                  (Config.IMG_SIZE, Config.IMG_SIZE), 
                                  interpolation=cv2.INTER_NEAREST)
    # v02 fix on resize ends    

    plt.subplot(131)
    plt.imshow(historical_data[2023]['data'] * (Config.NUM_CLASSES - 1), cmap='viridis')
    plt.title("2023 Land Cover")
    plt.colorbar()
    
    plt.subplot(132)
    plt.imshow(mean_pred, cmap='viridis', vmin=0, vmax=Config.NUM_CLASSES-1)
    plt.title(f"{Config.PREDICTION_YEAR} Prediction")
    plt.colorbar()
    
    plt.subplot(133)
    plt.imshow(std_pred, cmap='hot')
    plt.title("Uncertainty (Std Dev)")
    plt.colorbar()
    
    plt.savefig(f"{Config.OUTPUT_DIR}/prediction_comparison.png")
    print("Saved visualization: prediction_comparison.png")
    
    print("\n=== PREDICTION COMPLETE ===")

# --------------------------
# 6. MAIN EXECUTION
# --------------------------
if __name__ == "__main__":
    print("\n===== MULTI-TEMPORAL LAND COVER PREDICTION =====")
    print(f"Historical Years: {Config.HISTORICAL_YEARS}")
    print(f"Prediction Year: {Config.PREDICTION_YEAR}")
    print(f"Cluster Count: k={Config.K}")
    
    # Ask user for mode
    mode = input("\nSelect mode (train/predict): ").strip().lower()
    
    if mode == "train":
        train_ddpm()
    elif mode == "predict":
        predict_future()
    else:
        print("Invalid mode selected. Use 'train' or 'predict'")