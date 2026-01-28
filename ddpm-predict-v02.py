# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 07:21:43 2025
ddpm-oredict-v01

Enhanced DDPM for Land Cover Prediction with RobAE Input Integration
- Interactive selection of RobAE+KMeans+GMM outputs
- Predicts future land cover (e.g., 2053)
- Generates GeoTIFF outputs with spatial validation
- Integrated from RobAE: NoData handling, spatial validation, progress monitoring

v02
    Geospatial Metadata Preservation
    Correct Output Dimensions
    GeoTIFF Profile Updates
    Visualization Alignment

Timestep 500 (Start)
┌────────────┬────────────┬────────────┐
│  1993 LC   │  2023 LC   │ Random     │
│ (Known)    │ (Known)    │ Noise      │
└────────────┴────────────┴────────────┘

↓ Denoising Steps (500→0) ↓

Timestep 250
┌────────────┬────────────┬────────────┐
│  1993 LC   │  2023 LC   │ Blurry     │
│ (Known)    │ (Known)    │ Future LC  │
└────────────┴────────────┴────────────┘

Timestep 0 (Final)
┌────────────┬────────────┬────────────┐
│  1993 LC   │  2023 LC   │ 2053 Pred  │
│ (Known)    │ (Known)    │ (Output)   │
└────────────┴────────────┴────────────┘

"""

import torch
import numpy as np
import rasterio
import glob
import os
from torchvision import transforms
from diffusers import DDPMScheduler, UNet2DModel
import matplotlib.pyplot as plt
import time
from tqdm import tqdm
import torch.nn.functional as F

# --------------------------
# 1. INTERACTIVE CONFIGURATION
# --------------------------
def get_user_config():
    """Get user inputs and locate RobAE files"""
    print("\n===== DDPM LAND COVER PREDICTION =====")
    
    # Base directory for RobAE outputs
    base_dir = "D:/SUS/DCP/lc_1/outputs"
    
    # List available RobAE files
    robae_files = glob.glob(f"{base_dir}/*_rae_knn-gmm*_band1.tif")
    if not robae_files:
        raise FileNotFoundError("No RobAE output files found. Run RobAE first.")
    
    # Extract available years and k values
    available_data = {}
    for file in robae_files:
        filename = os.path.basename(file)
        year = filename.split('_')[0]
        k = filename.split('gmm')[1].split('_')[0]
        available_data.setdefault(year, set()).add(k)
    
    # Display available options
    print("\nAvailable RobAE outputs:")
    for year, k_values in sorted(available_data.items()):
        print(f" - Year: {year} | Cluster counts: {', '.join(sorted(k_values))}")
    
    # Get user inputs
    past_year = input("\nEnter past reference year (YYYY): ")
    recent_year = input("Enter recent reference year (YYYY): ")
    prediction_year = input("Enter prediction year (YYYY): ")
    k = input("Enter cluster count (k): ")
    
    # Verify inputs
    for year in [past_year, recent_year]:
        if year not in available_data:
            raise ValueError(f"No RobAE output found for year: {year}")
        if k not in available_data[year]:
            raise ValueError(f"No RobAE output with k={k} for year: {year}")
    
    # Create output directory
    output_dir = f"{base_dir}/ddpm_results/{prediction_year}_k{k}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Build file paths
    return {
        'past_path': f"{base_dir}/{past_year}_rae_knn-gmm{k}_band1.tif",
        'recent_path': f"{base_dir}/{recent_year}_rae_knn-gmm{k}_band1.tif",
        'prediction_path': f"{output_dir}/{prediction_year}_prediction_k{k}.tif",
        'visualization_path': f"{output_dir}/{prediction_year}_visualization_k{k}.png",
        'k': k,
        'prediction_year': prediction_year,
        'base_dir': base_dir,
        'output_dir': output_dir
    }

# --------------------------
# 2. ROBUST DATA PROCESSING
# --------------------------
def load_and_prepare_data(config):
    """Load and prepare RobAE outputs with NoData handling"""
    def load_tiff(path):
        with rasterio.open(path) as src:
            data = src.read(1)
            profile = src.profile.copy()
            nodata = src.nodata if src.nodata is not None else 255
            return data, profile, nodata
    
    print("\n[1/4] Loading and preprocessing RobAE outputs...")
    start_time = time.time()
    
    # Load both past and recent data
    lc_past, profile_past, nodata_past = load_tiff(config['past_path'])
    lc_recent, profile_recent, nodata_recent = load_tiff(config['recent_path'])
    
    # Verify spatial consistency
    if lc_past.shape != lc_recent.shape:
        raise ValueError(f"Shape mismatch: Past {lc_past.shape} vs Recent {lc_recent.shape}")
    
    # Create unified NoData mask
    valid_mask = (lc_past != nodata_past) & (lc_recent != nodata_recent)
    lc_past[~valid_mask] = nodata_past
    lc_recent[~valid_mask] = nodata_recent
    
    # Print data statistics
    print(f" - Past data: {past_year} | Min: {np.min(lc_past)}, Max: {np.max(lc_past)}")
    print(f" - Recent data: {recent_year} | Min: {np.min(lc_recent)}, Max: {np.max(lc_recent)}")
    print(f" - Valid pixels: {np.sum(valid_mask)}/{valid_mask.size} "
          f"({np.sum(valid_mask)/valid_mask.size:.1%})")

    # Resize with nearest neighbor interpolation
    def resize_nearest(img, size):
        tensor = torch.tensor(img).unsqueeze(0).unsqueeze(0).float()
        resized = transforms.Resize(size, interpolation=transforms.InterpolationMode.NEAREST)(tensor)
        return resized.squeeze().numpy()
    
    # Resize both to 128x128
    img_size = 128
    lc_past_resized = resize_nearest(lc_past, (img_size, img_size))
    lc_recent_resized = resize_nearest(lc_recent, (img_size, img_size))
    
    # Normalize to [0, 1] range
    num_classes = 5  # For k=5 clustering
    lc_past_norm = lc_past_resized / (num_classes - 1)
    lc_recent_norm = lc_recent_resized / (num_classes - 1)
    
    # Prepare conditioning tensor
    x_cond = torch.tensor(np.stack([lc_past_norm, lc_recent_norm], axis=0)).unsqueeze(0)
    
    print(f"Data processed in {time.time()-start_time:.2f}s")
    return x_cond, profile_past, valid_mask, num_classes

# --------------------------
# 3. ENHANCED DDPM PREDICTION
# --------------------------
def run_ddpm_prediction(x_cond, num_classes, num_timesteps=500):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[2/4] Initializing DDPM model on {device}")
    
    # Initialize model
    model = UNet2DModel(
        sample_size=128,
        in_channels=3,  # 2 condition + 1 noise
        out_channels=1,
        layers_per_block=2,
        block_out_channels=(32, 64, 128, 256),
        down_block_types=(
            "DownBlock2D", 
            "DownBlock2D", 
            "AttnDownBlock2D", 
            "DownBlock2D"
        ),
        up_block_types=(
            "UpBlock2D", 
            "AttnUpBlock2D", 
            "UpBlock2D", 
            "UpBlock2D"
        )
    ).to(device)
    
    # Initialize scheduler
    scheduler = DDPMScheduler(
        num_train_timesteps=num_timesteps,
        beta_start=0.0001,
        beta_end=0.02,
        prediction_type="epsilon"
    )
    
    # Prepare inputs
    x_cond = x_cond.to(device)
    noisy_sample = torch.randn((1, 1, 128, 128), device=device)
    
    print(f"[3/4] Predicting {config['prediction_year']} land cover...")
    model.eval()
    start_time = time.time()
    
    # Denoising loop
    for t in tqdm(reversed(range(num_timesteps)), desc="Denoising"):
        # Prepare model input
        model_input = torch.cat([x_cond, noisy_sample], dim=1)
        
        # Predict noise
        with torch.no_grad():
            pred_noise = model(model_input, t).sample
        
        # Update sample
        noisy_sample = scheduler.step(pred_noise, t, noisy_sample).prev_sample
    
    # Post-process prediction
    output = noisy_sample.squeeze().cpu().numpy()
    output = np.clip(output, 0, 1)
    prediction = (output * (num_classes - 1)).round().astype(np.uint8)
    
    print(f"Prediction completed in {time.time()-start_time:.2f}s")
    return prediction

# --------------------------
# 4. OUTPUT HANDLING
# --------------------------

def save_geotiff(data, profile, output_path, valid_mask, orig_size):
    """Save prediction as GeoTIFF with spatial validation"""
    # Resize prediction to ORIGINAL dimensions
    def resize_to_original(array):
        tensor = torch.tensor(array).unsqueeze(0).unsqueeze(0).float()
        resized = transforms.Resize(
            orig_size, 
            interpolation=transforms.InterpolationMode.NEAREST
        )(tensor)
        return resized.squeeze().numpy().astype(np.uint8)

    # Resize prediction and apply NoData mask
    data_original_size = resize_to_original(data)
    data_original_size[~valid_mask] = 255  # Apply NoData

    # Update profile with ORIGINAL geospatial properties
    profile.update(
        dtype=rasterio.uint8,
        count=1,
        height=orig_size[0],
        width=orig_size[1],
        nodata=255,
        compress='lzw',  # Add compression
        crs='EPSG:4326'  # Explicitly set CRS
    )

    # Save with correct georeferencing
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(data_original_size, 1)
    
    print(f"Saved GeoTIFF with CRS:{profile['crs']} | Size:{orig_size}")
    return output_path


def visualize_results(past_data, recent_data, prediction, config, valid_mask):
    """Generate masked comparison visualization"""
    # Apply consistent NoData masking
    mask_value = 255
    past_masked = np.ma.masked_where((past_data == mask_value) | (~valid_mask), past_data)
    recent_masked = np.ma.masked_where((recent_data == mask_value) | (~valid_mask), recent_data)
    pred_masked = np.ma.masked_where((prediction == mask_value) | (~valid_mask), prediction)

    plt.figure(figsize=(15, 5))
    
    # Plot historical data
    plt.subplot(131)
    plt.imshow(past_masked, vmin=0, vmax=4, cmap='viridis')
    plt.title(f"{config['past_year']} Land Cover")
    
    plt.subplot(132)
    plt.imshow(recent_masked, vmin=0, vmax=4, cmap='viridis')
    plt.title(f"{config['recent_year']} Land Cover")
    
    plt.subplot(133)
    plt.imshow(pred_masked, vmin=0, vmax=4, cmap='viridis')
    plt.title(f"{config['prediction_year']} Prediction")
    
    # Save visualization
    
    plt.tight_layout()
    plt.savefig(config['visualization_path'], bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved visualization: {config['visualization_path']}")
    
# --------------------------
# 5. MAIN EXECUTION
# --------------------------
if __name__ == "__main__":
    # Get user configuration
    config = get_user_config()
    start_time = time.time()
    
    try:
        # Extract years for readability
        past_year = os.path.basename(config['past_path']).split('_')[0]
        recent_year = os.path.basename(config['recent_path']).split('_')[0]
        config['past_year'] = past_year
        config['recent_year'] = recent_year
        
        print(f"\nStarting prediction: {past_year} + {recent_year} → {config['prediction_year']}")
        
        # 1. Load and prepare data
        x_cond, profile, valid_mask, num_classes = load_and_prepare_data(config)
        
        # 2. Run prediction
        prediction = run_ddpm_prediction(x_cond, num_classes)
        
        # 3. Load original data for visualization
        with rasterio.open(config['past_path']) as src:
            past_data = src.read(1)
        with rasterio.open(config['recent_path']) as src:
            recent_data = src.read(1)
        
        # 4. Save prediction
        save_geotiff(
            prediction, profile, 
            config['prediction_path'],
            valid_mask, orig_size=past_data.shape
        )
        
        # 5. Generate visualization
        visualize_results(
            past_data, recent_data, prediction, config
        )
        
        print("\n=== PROCESSING COMPLETE ===")
        print(f"Prediction saved to: {config['prediction_path']}")
        print(f"Total time: {time.time()-start_time:.2f} seconds")
        
    except Exception as e:
        print(f"\n!!! ERROR: {str(e)}")
        import traceback
        traceback.print_exc()