# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 07:21:43 2025
ddpm-oredict-v01

Enhanced DDPM for Land Cover Prediction with RobAE Input Integration
    Interactive selection of RobAE+KMeans+GMM outputs
    Predicts future land cover (e.g., 2053)
    Generates GeoTIFF outputs with spatial validation
    Integrated from RobAE: NoData handling, spatial validation, progress monitoring

v02
    Geospatial Metadata Preservation
    Correct Output Dimensions
    GeoTIFF Profile Updates
    Visualization Alignment
    
v03
    Maintains original spatial properties (dimensions, resolution, CRS)
    Ensures QGIS compatibility
    Preserves geographic alignment

v04
    Use stripped TIFF format instead of tiled
    Set proper block size parameters
    Ensure compatibility with non-16-multiple dimensions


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

# --------------------------
# 1. INTERACTIVE CONFIGURATION (UNCHANGED)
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
# 2. ROBUST DATA PROCESSING (MODIFIED)
# --------------------------
def load_and_prepare_data(config):
    """Load and prepare RobAE outputs with spatial metadata preservation"""
    def load_tiff(path):
        with rasterio.open(path) as src:
            data = src.read(1)
            profile = src.profile.copy()
            transform = src.transform
            crs = src.crs
            nodata = src.nodata if src.nodata is not None else 255
            return data, profile, transform, crs, nodata
    
    print("\n[1/4] Loading and preprocessing RobAE outputs...")
    start_time = time.time()
    
    # Load both past and recent data with metadata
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
    num_classes = int(config['k'])  # Use user-specified k value
    lc_past_norm = lc_past_resized / (num_classes - 1)
    lc_recent_norm = lc_recent_resized / (num_classes - 1)
    
    # Prepare conditioning tensor
    x_cond = torch.tensor(np.stack([lc_past_norm, lc_recent_norm], axis=0)).unsqueeze(0)
    
    # Return spatial metadata
    spatial_metadata = {
        'profile': profile_recent,  # Use most recent profile
        'transform': transform_recent,
        'crs': crs_recent,
        'valid_mask': valid_mask,
        'original_shape': lc_past.shape,
        'nodata': nodata_recent,
        'past_data': lc_past,
        'recent_data': lc_recent
    }
    
    print(f"Data processed in {time.time()-start_time:.2f}s")
    return x_cond, num_classes, spatial_metadata

# --------------------------
# 3. ENHANCED DDPM PREDICTION (UNCHANGED)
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
# 4. SPATIAL OUTPUT HANDLING
# --------------------------
def save_prediction_as_geotiff(prediction, spatial_metadata, output_path):
    """Save prediction with original spatial properties"""

    # Resize prediction to original dimensions
    
    def resize_to_original(array, target_shape):
        tensor = torch.tensor(array).unsqueeze(0).unsqueeze(0).float()
        resized = transforms.Resize(
            target_shape, 
            interpolation=transforms.InterpolationMode.NEAREST
        )(tensor)
        return resized.squeeze().numpy().astype(np.uint8)
    
    # Resize prediction
    prediction_orig = resize_to_original(prediction, spatial_metadata['original_shape'])
    
    # Apply NoData mask
    prediction_orig[~spatial_metadata['valid_mask']] = spatial_metadata['nodata']
    
    # Prepare output profile
    profile = spatial_metadata['profile'].copy()
    profile.update({
        'driver': 'GTiff',
        'height': prediction_orig.shape[0],
        'width': prediction_orig.shape[1],
        'count': 1,
        'dtype': rasterio.uint8,
        'nodata': spatial_metadata['nodata'],
        'transform': spatial_metadata['transform'],
        'crs': spatial_metadata['crs'],
        'compress': 'lzw',
        'tiled': False,  # KEY FIX v04: Use stripped format instead of tiled
        # Set appropriate block size
        'blockysize': min(256, prediction_orig.shape[0]),
        'blockxsize': min(256, prediction_orig.shape[1])
    })
    
    # Save GeoTIFF
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(prediction_orig, 1)
    
    print(f"Saved GeoTIFF: {output_path}")
    print(f"CRS: {profile['crs']} | Dimensions: {prediction_orig.shape}")
    print(f"Resolution: {profile['transform'][0]} x {-profile['transform'][4]}")
    # return output_path

    return prediction_orig  # Return resized array for visualization

# --------------------------
# 5. VISUALIZATION (FIXED)
# --------------------------
def visualize_results(spatial_metadata, prediction_resized, config):
    """Generate masked comparison visualization with resized prediction"""
    # Create masked arrays for visualization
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
        (prediction_resized == mask_value) | (~valid_mask),
        prediction_resized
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
# 6. MAIN EXECUTION (UPDATED)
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
        
        # 1. Load and prepare data
        x_cond, num_classes, spatial_metadata = load_and_prepare_data(config)
        
        # 2. Run prediction
        prediction = run_ddpm_prediction(x_cond, num_classes)
        
        """
        # 3. Save prediction with spatial metadata
        save_prediction_as_geotiff(
            prediction, 
            spatial_metadata,
            config['prediction_path']
        )
        """
        # 3. Save prediction and get resized version
        prediction_resized = save_prediction_as_geotiff( # v04 change
            prediction, 
            spatial_metadata,
            config['prediction_path']
            )
        
        # 4. Generate visualization
        visualize_results(
            spatial_metadata,
            prediction_resized,  # v04 change,  Use the resized version
            config
        )
        
        print("\n=== PROCESSING COMPLETE ===")
        print(f"Prediction saved to: {config['prediction_path']}")
        print(f"Total time: {time.time()-start_time:.2f} seconds")
        
    except Exception as e:
        print(f"\n!!! ERROR: {str(e)}")
        import traceback
        traceback.print_exc()