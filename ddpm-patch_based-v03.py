# -*- coding: utf-8 -*-
"""
Created on Wed Jul  10 23:42:27 2025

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
    
v03
    Optimized DDPM Land Cover Prediction (CPU Version)
    PATCH_SIZE = 256, OVERLAP = 4, NUM_TIMESTEPS = 50
    Linear blending weights
    Parallel processing
    Memory-efficient implementation
"""

import os
import glob
import time
import gc
import numpy as np
import rasterio
from rasterio.windows import Window
import torch
from torchvision import transforms
from diffusers import DDPMScheduler, UNet2DModel
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, jaccard_score

# --------------------------
# 1. CONSTANTS & CONFIG
# --------------------------
PATCH_SIZE = 256
OVERLAP = 4
NUM_TIMESTEPS = 50
NUM_CLASSES = 5  # Update based on your clustering
CLASS_NAMES = ['Agriculture', 'Forest', 'Urban', 'Water', 'Barren']  # Example
BASE_DIR = "D:/SUS/DCP/lc_1/outputs"
MODEL_PATH = os.path.join(BASE_DIR, "trained_model.pth")  # Update this
OUTPUT_DIR = os.path.join(BASE_DIR, "ddpm_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Configure for CPU efficiency
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_AFFINITY"] = "granularity=fine,compact,1,0"
torch.set_num_threads(1)

# --------------------------
# 2. DATA LOADING UTILITIES
# --------------------------
def find_input_files(year):
    """Find input file by year pattern"""
    pattern = os.path.join(BASE_DIR, f"{year}_*.tif")
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"No file found for year {year}")
    return matches[0]

def load_raster(path):
    """Load raster with metadata"""
    with rasterio.open(path) as src:
        profile = src.profile.copy()
        data = src.read(1)
        nodata = profile.get('nodata', -9999)
        data[data == nodata] = 0  # Handle nodata
    return data, profile

# --------------------------
# 3. PATCH PROCESSING UTILS
# --------------------------
def create_linear_weights():
    """Create linear blending weights for 4px overlap"""
    weights = np.ones((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    
    # Horizontal edges
    for i in range(OVERLAP):
        weight_val = (i + 1) / (OVERLAP + 1)
        weights[:, i] = weight_val
        weights[:, -i-1] = weight_val
    
    # Vertical edges (avoid corners)
    for i in range(OVERLAP):
        weight_val = (i + 1) / (OVERLAP + 1)
        if i < OVERLAP - 1:  # Don't overwrite corner weights
            weights[i, OVERLAP:-OVERLAP] = np.minimum(weights[i, OVERLAP:-OVERLAP], weight_val)
            weights[-i-1, OVERLAP:-OVERLAP] = np.minimum(weights[-i-1, OVERLAP:-OVERLAP], weight_val)
    
    # Corner blending
    for i in range(OVERLAP):
        for j in range(OVERLAP):
            # Top-left corner
            weights[i, j] = min((i+1)/(OVERLAP+1), (j+1)/(OVERLAP+1))
            # Top-right corner
            weights[i, -j-1] = min((i+1)/(OVERLAP+1), (j+1)/(OVERLAP+1))
            # Bottom-left corner
            weights[-i-1, j] = min((i+1)/(OVERLAP+1), (j+1)/(OVERLAP+1))
            # Bottom-right corner
            weights[-i-1, -j-1] = min((i+1)/(OVERLAP+1), (j+1)/(OVERLAP+1))
    
    return weights

def get_patch_coordinates(height, width):
    """Generate patch coordinates with overlap"""
    coords = []
    step = PATCH_SIZE - OVERLAP
    
    for y in range(0, height, step):
        for x in range(0, width, step):
            # Ensure patches stay within image bounds
            y_start = min(y, height - PATCH_SIZE)
            x_start = min(x, width - PATCH_SIZE)
            coords.append((y_start, x_start))
    
    return coords

# --------------------------
# 4. DDPM PREDICTION CORE
# --------------------------
def init_model():
    """Initialize model and scheduler"""
    model = UNet2DModel(
        sample_size=PATCH_SIZE,
        in_channels=3,  # 2 condition + 1 noise
        out_channels=1,
        layers_per_block=2,
        block_out_channels=(64, 128, 256),
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "UpBlock2D", "UpBlock2D")
    )
    
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    else:
        raise FileNotFoundError(f"Model weights not found at {MODEL_PATH}")
    
    model.eval()
    
    scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        prediction_type="epsilon"
    )
    
    return model, scheduler

def predict_single_patch(args):
    """Process a single patch (for parallel execution)"""
    y, x, past_img, recent_img = args
    model, scheduler = init_model()
    
    # Extract patch
    past_patch = past_img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
    recent_patch = recent_img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
    
    # Prepare input tensor
    x_cond = torch.stack([
        torch.tensor(past_patch, dtype=torch.float32),
        torch.tensor(recent_patch, dtype=torch.float32)
    ], dim=0).unsqueeze(0) / (NUM_CLASSES - 1)
    
    # Initialize noise
    noisy_sample = torch.randn((1, 1, PATCH_SIZE, PATCH_SIZE))
    
    # Denoising loop
    with torch.no_grad():
        for t in reversed(range(NUM_TIMESTEPS)):
            timestep = torch.tensor([t])
            
            # Prepare model input
            model_input = torch.cat([x_cond, noisy_sample], dim=1)
            
            # Predict noise
            pred_noise = model(model_input, timestep).sample
            
            # Update sample
            noisy_sample = scheduler.step(pred_noise, t, noisy_sample).prev_sample
    
    # Post-process
    output = noisy_sample.squeeze().numpy()
    output = np.clip(output, 0, 1)
    prediction = (output * (NUM_CLASSES - 1)).round().astype(np.uint8)
    
    return y, x, prediction

# --------------------------
# 5. MAIN PROCESSING PIPELINE
# --------------------------
def run_prediction(past_year, recent_year, pred_year, k):
    """Main prediction pipeline"""
    start_time = time.time()
    
    try:
        # 1. Load input data
        print("\n[1/4] Loading input data...")
        past_path = find_input_files(past_year)
        recent_path = find_input_files(recent_year)
        
        past_img, profile = load_raster(past_path)
        recent_img, _ = load_raster(recent_path)
        
        height, width = past_img.shape
        print(f" - Dimensions: {height}x{width}")
        print(f" - CRS: {profile.get('crs', 'Unknown')}")
        
        # 2. Prepare output structure
        print("\n[2/4] Preparing output maps...")
        output_map = np.zeros((height, width), dtype=np.float32)
        weight_map = np.zeros((height, width), dtype=np.float32)
        linear_weights = create_linear_weights()
        
        # 3. Get patch coordinates
        patch_coords = get_patch_coordinates(height, width)
        print(f" - Total patches: {len(patch_coords)}")
        
        # 4. Parallel processing
        print("\n[3/4] Running patch predictions (parallel)...")
        task_args = [(y, x, past_img, recent_img) for y, x in patch_coords]
        
        # Determine optimal workers (leave 1 core for main process)
        num_workers = max(1, os.cpu_count() - 1)
        
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            results = list(tqdm(
                executor.map(predict_single_patch, task_args),
                total=len(task_args),
                desc="Processing Patches"
            ))
        
        # 5. Blend results
        print("\n[4/4] Blending patches...")
        for y, x, patch_pred in results:
            output_map[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += patch_pred * linear_weights
            weight_map[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += linear_weights
        
        # Final normalization
        weight_map[weight_map == 0] = 1e-6  # Avoid division by zero
        final_output = np.round(output_map / weight_map).astype(np.uint8)
        
        # 6. Save results
        print("\nSaving results...")
        output_path = os.path.join(OUTPUT_DIR, f"{pred_year}_k{k}")
        os.makedirs(output_path, exist_ok=True)
        
        # Save GeoTIFF
        profile.update(dtype=rasterio.uint8, count=1, nodata=255)
        with rasterio.open(
            os.path.join(output_path, f"{pred_year}_prediction_k{k}.tif"),
            "w", **profile
        ) as dst:
            dst.write(final_output, 1)
        
        # Save visualization
        plt.figure(figsize=(12, 10))
        plt.imshow(final_output, cmap='viridis', vmin=0, vmax=NUM_CLASSES-1)
        plt.colorbar(ticks=range(NUM_CLASSES), label='Land Cover Classes')
        plt.title(f"Predicted Land Cover - {pred_year}")
        plt.savefig(os.path.join(output_path, f"{pred_year}_visualization.png"),
                    bbox_inches='tight', dpi=150)
        plt.close()
        
        # Runtime summary
        elapsed = time.time() - start_time
        print(f"\nSuccess! Processing completed in {elapsed/60:.2f} minutes")
        print(f"Results saved to: {output_path}")
        
        return final_output
        
    except Exception as e:
        print(f"\nPrediction failed: {str(e)}")
        raise

# --------------------------
# 6. USER INTERFACE
# --------------------------
def list_available_years():
    """Show available input data"""
    print("\nAvailable RobAE outputs:")
    for year in range(1990, 2031, 10):
        try:
            path = find_input_files(year)
            with rasterio.open(path) as src:
                data = src.read(1)
                unique = np.unique(data)
                print(f" - Year: {year} | Classes: {len(unique)}")
        except:
            continue

def main():
    print("\n===== OPTIMIZED DDPM LAND COVER PREDICTION =====")
    print(f"Configuration: Patch Size={PATCH_SIZE}, Overlap={OVERLAP}, Steps={NUM_TIMESTEPS}\n")
    
    # Show available data
    list_available_years()
    
    # Get user input
    past_year = int(input("\nEnter past reference year (YYYY): "))
    recent_year = int(input("Enter recent reference year (YYYY): "))
    pred_year = int(input("Enter prediction year (YYYY): "))
    k = int(input("Enter cluster count (k): "))
    
    print(f"\nStarting prediction: {past_year} + {recent_year} → {pred_year}")
    print(f"Cluster count: k={k}\n")
    
    # Run prediction
    prediction = run_prediction(past_year, recent_year, pred_year, k)
    
    # Class distribution report
    unique, counts = np.unique(prediction, return_counts=True)
    total_pixels = prediction.size
    print("\nClass Distribution:")
    for class_id, count in zip(unique, counts):
        print(f" - {CLASS_NAMES[class_id]}: {count} pixels ({count/total_pixels:.1%})")

if __name__ == "__main__":
    main()