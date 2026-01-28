# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 10:30:16 2025

Patch-based DDPM for LC Prediction

v01
    Maintain original resolution and spatial detail
    Process image in overlapping patches
    Handle edge artifacts and seamless stitching

v02
    Original high resolution (1173×2068)
    Seamless blending between patches
    Proper geographic alignment
    Efficient processing of edge cases

"""

# ... [previous imports] ...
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
from rasterio.windows import Window
import math

import torch.nn.functional as F # added in v02

# --------------------------
# 1. PATCH-BASED PROCESSING PARAMETERS
# --------------------------
PATCH_SIZE = 128  # Model input size
OVERLAP = 32      # Overlap between patches to reduce edge artifacts

# --------------------------
# 2. INTERACTIVE CONFIGURATION (UNCHANGED)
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
# 3. PATCH-BASED DDPM PREDICTION
# --------------------------
def run_ddpm_prediction(x_cond, num_classes, num_timesteps=500):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize model
    model = UNet2DModel(
        sample_size=PATCH_SIZE,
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
    
    # Get current patch size - fix for v02
    
    _, _, h, w = x_cond.shape
    
    # Pad if smaller than PATCH_SIZE, fix for v02
    pad_bottom = PATCH_SIZE - h
    pad_right = PATCH_SIZE - w
    if pad_bottom > 0 or pad_right > 0:
        padding = (0, pad_right, 0, pad_bottom)  # (left, right, top, bottom)
        x_cond = F.pad(x_cond, padding, mode='constant', value=0)    
    
    # Prepare inputs
    x_cond = x_cond.to(device)
    noisy_sample = torch.randn((1, 1, PATCH_SIZE, PATCH_SIZE), device=device)
    
    model.eval()
    
    # Denoising loop
    for t in tqdm(reversed(range(num_timesteps)), desc="Denoising", leave=False):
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
        
    # Crop back to original size if padded
    if pad_bottom > 0 or pad_right > 0:
        prediction = prediction[:h, :w]
    
    return prediction

# --------------------------
# 4. PATCH PROCESSING ENGINE
# --------------------------

# Fix the blending operation in process_image_patches

def process_image_patches(config, spatial_metadata):
    print("\n[3/4] Patch-based prediction...")
    start_time = time.time()
    
    # Get spatial metadata
    rows, cols = spatial_metadata['original_shape']
    num_classes = int(config['k'])
    
    # Initialize prediction array
    full_prediction = np.zeros((rows, cols), dtype=np.uint8) + spatial_metadata['nodata']
    weight_map = np.zeros((rows, cols), dtype=np.float32)
    
    # Calculate patch grid
    num_patches_x = math.ceil((cols - OVERLAP) / (PATCH_SIZE - OVERLAP))
    num_patches_y = math.ceil((rows - OVERLAP) / (PATCH_SIZE - OVERLAP))
    total_patches = num_patches_x * num_patches_y
    
    print(f" - Processing {total_patches} patches ({PATCH_SIZE}x{PATCH_SIZE} with {OVERLAP}px overlap)")
    
    # Open input files
    with rasterio.open(config['past_path']) as past_src, \
         rasterio.open(config['recent_path']) as recent_src:
        
        pbar = tqdm(total=total_patches, desc="Processing patches")
        
        for i in range(num_patches_y):
            for j in range(num_patches_x):
                # Calculate patch position with overlap
                y_offset = max(0, i * (PATCH_SIZE - OVERLAP))
                x_offset = max(0, j * (PATCH_SIZE - OVERLAP))
                
                # Handle edge cases
                y_size = min(PATCH_SIZE, rows - y_offset)
                x_size = min(PATCH_SIZE, cols - x_offset)
                
                # Read data
                past_patch = past_src.read(1, window=Window(x_offset, y_offset, x_size, y_size))
                recent_patch = recent_src.read(1, window=Window(x_offset, y_offset, x_size, y_size))
                
                # Create mask
                patch_mask = spatial_metadata['valid_mask'][y_offset:y_offset+y_size, x_offset:x_offset+x_size]
                
                # Prepare input tensor
                past_norm = past_patch.astype(np.float32) / (num_classes - 1)
                recent_norm = recent_patch.astype(np.float32) / (num_classes - 1)
                x_cond = torch.tensor(np.stack([past_norm, recent_norm], axis=0)).unsqueeze(0)
                
                # Run DDPM prediction
                pred_patch = run_ddpm_prediction(x_cond, num_classes)
                
                # Create weighting (triangular weighting for overlap areas)
                weight = np.ones((y_size, x_size), dtype=np.float32)
                if i > 0:
                    weight[:OVERLAP, :] *= np.linspace(0, 1, OVERLAP)[:, None]
                if i < num_patches_y - 1:
                    weight[-OVERLAP:, :] *= np.linspace(1, 0, OVERLAP)[:, None]
                if j > 0:
                    weight[:, :OVERLAP] *= np.linspace(0, 1, OVERLAP)
                if j < num_patches_x - 1:
                    weight[:, -OVERLAP:] *= np.linspace(1, 0, OVERLAP)
                    
                # Extract current values
                current_pred = full_prediction[y_offset:y_offset+y_size, x_offset:x_offset+x_size]
                current_weight = weight_map[y_offset:y_offset+y_size, x_offset:x_offset+x_size]                    

                # Handle initial case
                new_pred = np.where(
                    current_weight == 0,
                    pred_patch,
                    (current_pred * current_weight + pred_patch * weight) / (current_weight + weight)
                )
   
                # Apply mask and update prediction
                valid_pred = np.where(patch_mask, pred_patch[:y_size, :x_size], spatial_metadata['nodata'])
                
                # Update arrays
                full_prediction[y_offset:y_offset+y_size, x_offset:x_offset+x_size] = new_pred
                
                """
                full_prediction[y_offset:y_offset+y_size, x_offset:x_offset+x_size] = np.where(
                    weight_map[y_offset:y_offset+y_size, x_offset:x_offset+x_size] == 0,
                    valid_pred,
                    (full_prediction[y_offset:y_offset+y_size, x_offset:x_offset+x_size] * 
                     weight_map[y_offset:y_offset+y_size, x_offset:x_offset+x_size] + 
                     valid_pred * weight) / 
                    (weight_map[y_offset:y_offset+y_size, x_offset:x_offset+x_size] + weight)
                )
                """
                
                # Update weight map
                weight_map[y_offset:y_offset+y_size, x_offset:x_offset+x_size] += weight
                
                pbar.update(1)
        
        pbar.close()
    
    print(f"Patch processing completed in {time.time()-start_time:.2f}s")
    return full_prediction

# --------------------------
# 5. DATA LOADING (MODIFIED FOR PATCH PROCESSING)
# --------------------------
def load_spatial_metadata(config):
    """Load spatial metadata without resizing"""
    def load_tiff(path):
        with rasterio.open(path) as src:
            data = src.read(1)
            profile = src.profile.copy()
            transform = src.transform
            crs = src.crs
            nodata = src.nodata if src.nodata is not None else 255
            return data, profile, transform, crs, nodata
    
    print("\n[1/4] Loading spatial metadata...")
    start_time = time.time()
    
    # Load both past and recent data
    lc_past, profile_past, transform_past, crs_past, nodata_past = load_tiff(config['past_path'])
    lc_recent, profile_recent, transform_recent, crs_recent, nodata_recent = load_tiff(config['recent_path'])
    
    # Verify spatial consistency
    if lc_past.shape != lc_recent.shape:
        raise ValueError(f"Shape mismatch: Past {lc_past.shape} vs Recent {lc_recent.shape}")
    if transform_past != transform_recent:
        print("Warning: Different geotransforms found. Using recent image transform.")
    if crs_past != crs_recent:
        raise ValueError(f"CRS mismatch: Past {crs_past} vs Recent {crs_recent}")
    
    # Create unified NoData mask
    valid_mask = (lc_past != nodata_past) & (lc_recent != nodata_recent)
    lc_past[~valid_mask] = nodata_past
    lc_recent[~valid_mask] = nodata_recent
    
    # Print spatial metadata
    print(f" - Dimensions: {lc_past.shape}")
    print(f" - Resolution: {transform_past[0]} x {-transform_past[4]}")
    print(f" - CRS: {crs_past}")
    print(f" - Valid pixels: {np.sum(valid_mask)}/{valid_mask.size} ({np.sum(valid_mask)/valid_mask.size:.1%})")
    
    # Return spatial metadata
    spatial_metadata = {
        'profile': profile_recent,
        'transform': transform_recent,
        'crs': crs_recent,
        'valid_mask': valid_mask,
        'original_shape': lc_past.shape,
        'nodata': nodata_recent,
        'past_data': lc_past,
        'recent_data': lc_recent
    }
    
    print(f"Spatial metadata loaded in {time.time()-start_time:.2f}s")
    return spatial_metadata

# --------------------------
# 6. OUTPUT HANDLING (UNCHANGED)
# --------------------------
def save_prediction_as_geotiff(prediction, spatial_metadata, output_path):
    """Save prediction with original spatial properties"""
    # Prepare output profile
    profile = spatial_metadata['profile'].copy()
    profile.update({
        'driver': 'GTiff',
        'height': prediction.shape[0],
        'width': prediction.shape[1],
        'count': 1,
        'dtype': rasterio.uint8,
        'nodata': spatial_metadata['nodata'],
        'transform': spatial_metadata['transform'],
        'crs': spatial_metadata['crs'],
        'compress': 'lzw',
        'tiled': False,
        'blockysize': min(256, prediction.shape[0]),
        'blockxsize': min(256, prediction.shape[1])
    })
    
    # Save GeoTIFF
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(prediction, 1)
    
    print(f"Saved GeoTIFF: {output_path}")
    print(f"Dimensions: {prediction.shape}")
    print(f"Resolution: {profile['transform'][0]} x {-profile['transform'][4]}")
    return prediction

def visualize_results(spatial_metadata, prediction, config):
    """Generate masked comparison visualization"""
    mask_value = spatial_metadata['nodata']
    valid_mask = spatial_metadata['valid_mask']
    
    past_masked = np.ma.masked_where(
        (spatial_metadata['past_data'] == mask_value) | (~valid_mask),
        spatial_metadata['past_data']
    )
    recent_masked = np.ma.masked_where(
        (spatial_metadata['recent_data'] == mask_value) | (~valid_mask),
        spatial_metadata['recent_data']
    )
    pred_masked = np.ma.masked_where(
        (prediction == mask_value) | (~valid_mask),
        prediction
    )
    
    # Create figure
    plt.figure(figsize=(15, 5))
    
    # Plot historical data
    plt.subplot(131)
    plt.imshow(past_masked, vmin=0, vmax=int(config['k'])-1, cmap='viridis')
    plt.title(f"{config['past_year']} Land Cover")
    plt.colorbar()
    
    plt.subplot(132)
    plt.imshow(recent_masked, vmin=0, vmax=int(config['k'])-1, cmap='viridis')
    plt.title(f"{config['recent_year']} Land Cover")
    plt.colorbar()
    
    plt.subplot(133)
    plt.imshow(pred_masked, vmin=0, vmax=int(config['k'])-1, cmap='viridis')
    plt.title(f"{config['prediction_year']} Prediction")
    plt.colorbar()
    
    # Save visualization
    plt.tight_layout()
    plt.savefig(config['visualization_path'], bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved visualization: {config['visualization_path']}")

# --------------------------
# 7. MAIN EXECUTION (UPDATED FOR PATCH PROCESSING)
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
        print(f"Cluster count: k={config['k']}")
        
        # 1. Load spatial metadata
        spatial_metadata = load_spatial_metadata(config)
        
        # 2. Run patch-based prediction
        print("\n[2/4] Initializing DDPM model...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f" - Using device: {device}")
        
        prediction = process_image_patches(config, spatial_metadata)
        
        # 3. Apply final NoData mask
        prediction[~spatial_metadata['valid_mask']] = spatial_metadata['nodata']
        
        # 4. Save prediction
        save_prediction_as_geotiff(
            prediction, 
            spatial_metadata,
            config['prediction_path']
        )
        
        # 5. Generate visualization
        visualize_results(
            spatial_metadata,
            prediction,
            config
        )
        
        print("\n=== PROCESSING COMPLETE ===")
        print(f"Prediction saved to: {config['prediction_path']}")
        print(f"Total time: {time.time()-start_time:.2f} seconds")
        
    except Exception as e:
        print(f"\n!!! ERROR: {str(e)}")
        import traceback
        traceback.print_exc()