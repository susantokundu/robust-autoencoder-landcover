# -*- coding: utf-8 -*-
"""
v01 1993_image, 1993_ae_knn-gmm6 as labelled data > dec
v00 1993 spectral transformer + Deep embedded clustering (DEC)
v02
    1. Adding image shape validation before training.
    2. Improving shape checking and debug print statements.
    3. Making sure coords slicing matches the actual batch size during training.
    4. DataLoader prefetch/persistence	~20%
    
v03 - Unsupervised version for 7-band Landsat imagery
Changes:
1. Removed label dependency completely
2. Updated normalization approach
3. Made DEC clusters configurable
4. Adjusted spatial regularization
5. Maintained existing variable names

v04 - visualizations added
1. Band-wise reconstruction quality (scatter plots & histograms)
2. Feature space structure (t-SNE plots)
3. Cluster spatial distribution (overlaid on RGB)
4. Training progress (sample reconstructions)
5. Cluster spectral profiles (add this if you want to see mean spectra per cluster)

"""
# spectraltx_dec_1993v02.py
import os
import time
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from sklearn.cluster import MiniBatchKMeans
import rasterio

import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score, silhouette_samples

import seaborn as sns

import gc

# --------------------------
# 0. System Resource Check
# --------------------------
def check_system_resources():
    """Comprehensive resource check for GPU/CPU and memory"""
    print("\n=== System Resource Check ===")
    
    # 1. Device Information
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")
    
    # 2. Detailed GPU Info (if available)
    if DEVICE.type == 'cuda':
        print(f"\nGPU Details:")
        print(f"- Device Name: {torch.cuda.get_device_name(0)}")
        print(f"- CUDA Version: {torch.version.cuda}")
        
        # Memory stats
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"- Total VRAM: {total_mem:.2f}GB")
        print(f"- Allocated: {allocated:.2f}GB ({allocated/total_mem:.1%})")
        print(f"- Reserved: {reserved:.2f}GB ({reserved/total_mem:.1%})")
    
    # 3. CPU and RAM Info
    import psutil
    print(f"\nCPU/RAM Details:")
    print(f"- Physical Cores: {psutil.cpu_count(logical=False)}")
    print(f"- Logical Cores: {psutil.cpu_count(logical=True)}")
    
    virtual_mem = psutil.virtual_memory()
    print(f"- Total RAM: {virtual_mem.total/1024**3:.2f}GB")
    print(f"- Available RAM: {virtual_mem.available/1024**3:.2f}GB")
    print(f"- Used RAM: {virtual_mem.used/1024**3:.2f}GB ({virtual_mem.percent}%)")
    
    print("==========================\n")

# Initialize device after checking resources
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
check_system_resources()

# --------------------------
# 1. Spectral Transformer
# --------------------------
class SpectralTransformer(nn.Module):
    def __init__(self, input_dim=7, embed_dim=128, num_heads=8, num_layers=3):
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.ReLU(),
            nn.LayerNorm(embed_dim)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.1,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, input_dim)
        )

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        embedded = self.embedding(x)
        transformed = self.transformer(embedded.unsqueeze(1)).squeeze(1)
        return self.output_head(transformed), transformed

# --------------------------
# 2. Updated Data Loader (Unsupervised)
# --------------------------
def load_landsat_data(image_path):
    with rasterio.open(image_path) as src:
        img = src.read()
        meta = src.meta
        h, w = img.shape[1], img.shape[2]
        pixels = img.transpose(1, 2, 0).reshape(-1, 7)
    
    # Improved normalization - clip and scale to [0,1] per band
    pixels = np.clip(pixels, 0, 10000) / 10000.0  # Landsat typical value range
    
    coords = np.indices((h, w)).reshape(2, -1).T
    
    # Create dataset without labels
    dataset = torch.utils.data.TensorDataset(torch.FloatTensor(pixels))
    
    # Use the global DEVICE variable instead of undefined 'device'
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1024 if DEVICE.type == 'cuda' else 512,  # Changed device to DEVICE, 
        # Reduced from 4096/1024
        shuffle=True,
        pin_memory=(DEVICE.type == 'cuda'),  # Changed device to DEVICE,
        num_workers=2,
        # Reduced from 4 to 2, as python kernel crashed at 1927/23699 (81%) after [2:23:07<58:50, 7.99s/it]
        persistent_workers=True
    )
    return loader, coords, h, w, meta

# --------------------------
# 3. Adjusted Spatial Regularizer
# --------------------------
class SpatialRegularizer:
    def __init__(self, sigma=0.8, device='cpu'):
        self.sigma = sigma
        self.device = device

    def __call__(self, features, coords):
        h = int(coords[:, 0].max().item() + 1)
        w = int(coords[:, 1].max().item() + 1)
        feat_dim = features.shape[1]
        
        # Initialize grid with zeros (handling potential CUDA/CPU mismatch)
        grid = torch.zeros((h, w, feat_dim), device=self.device)
        
        # Safely assign features to grid positions
        valid_coords = (coords[:, 0] < h) & (coords[:, 1] < w)
        grid[coords[valid_coords, 0], coords[valid_coords, 1]] = features[valid_coords].detach()
        
        # Convert to numpy for gaussian filtering
        grid_np = grid.cpu().numpy()
        smooth = torch.zeros_like(grid)
        
        # Apply gaussian filter to each feature dimension
        for i in range(feat_dim):
            smooth[:, :, i] = torch.from_numpy(
                gaussian_filter(
                    grid_np[:, :, i],
                    sigma=self.sigma,
                    truncate=2.0
                )
            ).to(self.device)
            
        return smooth[coords[:, 0], coords[:, 1]]

# --------------------------
# 4. Training Function (Optimized)
# --------------------------

def train(model, loader, coords, epochs=1):
    # Initialize components
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    reg = SpatialRegularizer(device=DEVICE)
    coords_tensor = torch.tensor(coords).to(DEVICE)
    
    # Training history
    train_history = {'loss': []}

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        t0 = time.time()
        
        # Memory management prep
        torch.cuda.empty_cache() if DEVICE.type == 'cuda' else None
        gc.collect()

        for batch_idx, (x,) in enumerate(tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")):
            x = x.to(DEVICE, non_blocking=True)
            
            # Skip small batches
            if x.shape[0] < 2:
                continue

            # Forward pass
            out, features = model(x)
            batch_coords = coords_tensor[
                batch_idx * loader.batch_size : 
                (batch_idx + 1) * loader.batch_size
            ]
            
            # Loss calculation
            recon_loss = criterion(out, x)
            reg_loss = 0.05 * criterion(features, reg(features, batch_coords))
            loss = recon_loss + reg_loss

            # Backward pass
            optimizer.zero_grad(set_to_none=True)  # More memory efficient
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Monitoring
            epoch_loss += loss.item()
            
            # Periodic checkpointing (every 500 batches)
            if batch_idx % 500 == 0:
                # Modified checkpoint filename to indicate completion of Step 3 (training)
                # This checkpoint is now more explicitly for restarting from Step 4
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    batch_idx=batch_idx,
                    loss=loss.item(),
                    filename=f'training_checkpoint_step3_complete_epoch{epoch}_batch{batch_idx}.pt'
                )
                
                # Visual check
                if batch_idx == 0:  # Only first batch of each epoch
                    visualize_progress(
                        model=model,
                        loader=loader,
                        epoch=epoch,
                        device=DEVICE
                    )

        # Epoch completion
        avg_loss = epoch_loss / len(loader)
        train_history['loss'].append(avg_loss)
        
        print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f} | "
              f"Time: {time.time()-t0:.2f}s")
        
        # End-of-epoch cleanup
        gc.collect()
        torch.cuda.empty_cache() if DEVICE.type == 'cuda' else None
        
        
        # Save a final checkpoint after training is complete for easier restarting
        final_checkpoint_path = 'final_training_checkpoint_step3_complete.pt'
        save_checkpoint(model, optimizer, epochs, len(loader)-1, avg_loss, filename=final_checkpoint_path)
        print(f"Final training checkpoint saved to {final_checkpoint_path}")

    return train_history

# Helper functions
def save_checkpoint(model, optimizer, epoch, batch_idx, loss, filename='checkpoint.pt'):
    """Save training checkpoint"""
    torch.save({
        'epoch': epoch,
        'batch': batch_idx,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'loss': loss,
    }, filename)
    gc.collect()
    
def load_checkpoint(filepath, model, optimizer=None):
    """Load checkpoint for model and optimizer"""
    if not os.path.exists(filepath):
        print(f"Checkpoint file not found at: {filepath}")
        return None

    print(f"Loading checkpoint from: {filepath}")
    checkpoint = torch.load(filepath, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state'])
    print(f"Checkpoint loaded: Epoch {checkpoint['epoch']}, Batch {checkpoint['batch']}, Loss {checkpoint['loss']:.4f}")
    return checkpoint


def visualize_progress(model, loader, epoch, device, n_samples=5):
    """Visualize training progress"""
    with torch.no_grad():
        sample = next(iter(loader))[0][:n_samples].to(device)
        recon, _ = model(sample)
        
        plt.figure(figsize=(15, 3))
        for i in range(n_samples):
            plt.subplot(2, n_samples, i+1)
            plt.imshow(sample[i].cpu().numpy().reshape(7, 1))
            plt.title('Original')
            plt.axis('off')
            
            plt.subplot(2, n_samples, i+1+n_samples)
            plt.imshow(recon[i].cpu().numpy().reshape(7, 1))
            plt.title('Reconstructed')
            plt.axis('off')
        
        plt.suptitle(f'Epoch {epoch+1} Sample Comparison')
        plt.tight_layout()
        plt.savefig(f'training_check_epoch{epoch+1}.png', bbox_inches='tight')
        plt.close()

# --------------------------
# 5. DEC Implementation
# --------------------------
# --------------------------
# 5. DEC Implementation (Optimized)
# --------------------------
def apply_dec(model, loader, coords, h, w, meta, output_path, input_image_path, n_clusters=5):
    print("\n[Applying DEC for classification]")
    model.eval()
    features = []
    pixel_samples = []  # For storing original pixels for cluster analysis

    # 1. Feature Extraction
    with torch.no_grad():
        for (x,) in tqdm(loader, desc="Extracting Features"):
            _, feat = model(x.to(DEVICE))
            features.append(feat.cpu())
            pixel_samples.append(x.cpu())  # Store original pixels

    # Convert to numpy arrays
    features = torch.cat(features).numpy()
    pixel_samples = torch.cat(pixel_samples).numpy()
    
    # Feature standardization before clustering
    features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8)
    
    # 2. Clustering (Single call - removed duplicate)
    print("\n[Clustering]")
    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=4096,
        n_init=10,
        max_iter=300,
        compute_labels=True,
        random_state=42
    ).fit(features)
    
    preds = km.predict(features).reshape(h, w)
    
    # 3. Cluster Quality Assessment
    print("\n[Cluster Quality Evaluation]")
    
    # Subsample for efficiency (max 10k samples)
    sample_size = min(10000, len(features))
    indices = np.random.choice(len(features), sample_size, replace=False)
    sample_features = features[indices]
    sample_preds = km.labels_[indices]
    
    # Calculate metrics
    silhouette = silhouette_score(sample_features, sample_preds)
    calinski = calinski_harabasz_score(sample_features, sample_preds)
    davies = davies_bouldin_score(sample_features, sample_preds)
    
    print(f"Silhouette Score: {silhouette:.4f} (Higher=better)")
    print(f"Calinski-Harabasz Index: {calinski:.2f} (Higher=better)")
    print(f"Davies-Bouldin Score: {davies:.4f} (Lower=better)")
    
    # 4. Visualization
    visualize_cluster_metrics(
        features=sample_features,
        preds=sample_preds,
        pixel_samples=pixel_samples,
        n_clusters=n_clusters,
        km=km
    )
    
    # 5. Save Results
    with rasterio.open(input_image_path) as src:
        img = src.read()
    plot_cluster_results(img, preds, 'cluster_visualization.png')
    
    with rasterio.open(output_path, 'w', 
                     driver='GTiff',
                     height=h,
                     width=w,
                     count=1,
                     dtype='uint8',
                     crs=meta['crs'],
                     transform=meta['transform']) as dst:
        dst.write(preds.astype(np.uint8), 1)
    
    # Visualize feature space
    visualize_tsne(features)
    
    return {
        'silhouette': silhouette,
        'calinski_harabasz': calinski,
        'davies_bouldin': davies,
        'cluster_distribution': dict(zip(*np.unique(preds, return_counts=True)))
    }

# Visualization helper functions
def visualize_cluster_metrics(features, preds, pixel_samples, n_clusters, km):
    """Generate all cluster quality visualizations"""
    plt.figure(figsize=(15, 5))
    
    # Silhouette Plot
    plt.subplot(1, 3, 1)
    silhouette_vals = silhouette_samples(features, preds)
    y_lower = 10
    for i in range(n_clusters):
        cluster_silhouette = silhouette_vals[preds == i]
        cluster_silhouette.sort()
        y_upper = y_lower + cluster_silhouette.shape[0]
        plt.fill_betweenx(np.arange(y_lower, y_upper),
                        0, cluster_silhouette,
                        alpha=0.7)
        plt.text(-0.05, y_lower + 0.5 * cluster_silhouette.shape[0], str(i))
        y_lower = y_upper + 10
    plt.title("Silhouette Plot")
    plt.xlabel("Silhouette Coefficient")
    plt.ylabel("Cluster")
    
    # Cluster Distribution
    plt.subplot(1, 3, 2)
    unique, counts = np.unique(preds, return_counts=True)
    plt.bar(unique, counts)
    plt.title("Cluster Distribution")
    plt.xlabel("Cluster ID")
    plt.ylabel("Pixel Count")
    
    # Spectral Profiles
    plt.subplot(1, 3, 3)
    for cluster in range(n_clusters):
        cluster_pixels = pixel_samples[km.labels_ == cluster]
        mean_spectrum = cluster_pixels.mean(axis=0)
        plt.plot(mean_spectrum, label=f'Cluster {cluster}')
    plt.title("Mean Spectral Profiles")
    plt.xlabel("Band")
    plt.ylabel("Reflectance")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('cluster_quality_metrics.png')
    plt.close()

def plot_cluster_results(image, clusters, save_path='cluster_results.png'):
    """Visualize clusters overlaid on RGB image"""
    plt.figure(figsize=(15, 8))
    
    # Create RGB preview
    rgb = np.stack([image[3], image[2], image[1]], axis=-1)  # NIR, Red, Green for false color
    rgb = (rgb * 255).astype(np.uint8)
    
    plt.subplot(1, 2, 1)
    plt.imshow(rgb)
    plt.title('False Color Composite (NIR-R-G)')
    
    plt.subplot(1, 2, 2)
    plt.imshow(clusters, cmap='tab20', interpolation='nearest')
    plt.title('DEC Clusters')
    plt.colorbar()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def visualize_tsne(features, n_samples=5000):
    """Visualize high-dim features using t-SNE"""
    if len(features) > n_samples:
        indices = np.random.choice(len(features), n_samples, replace=False)
        features = features[indices]
    
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    embedded = tsne.fit_transform(features)
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=embedded[:, 0], y=embedded[:, 1], alpha=0.6, palette='viridis')
    plt.title('t-SNE of Learned Features')
    plt.savefig('tsne_features.png', dpi=300)
    plt.close()
    
# --------------------------
# 6. save_output_image
# --------------------------

def save_output_image(model, loader, h, w, meta, save_path):
    """Save reconstructed 7-band output image"""
    print("\n[Saving 7-band output image]")
    model.eval()
    output = np.zeros((h * w, 7), dtype=np.float32)

    with torch.no_grad():
        for i in tqdm(range(0, len(loader.dataset), 4096), desc="Generating Output"):
            # Get batch (note the comma since we have no labels)
            x = loader.dataset.tensors[0][i:i+4096].to(DEVICE)  
            out, _ = model(x)
            output[i:i+4096] = out.cpu().numpy()

    # Reshape to original image dimensions
    output = output.reshape(h, w, 7).transpose(2, 0, 1)
    
    # Update metadata for output
    output_meta = meta.copy()
    output_meta.update({
        'count': 7,
        'dtype': 'float32',
        'nodata': None
    })


    # Add before the file saving: /// check and validate code location
    # Passing the original pixels (first tensor in dataset) and the reshaped output for comparison
    plot_band_comparison(
        loader.dataset.tensors[0].cpu().numpy(),
        output, # Pass the flat output array for comparison
        band_idx=3 # Compare NIR band
    )
    
    try:
        with rasterio.open(save_path, 'w', **output_meta) as dst:
            dst.write(output)
        print(f"Successfully saved: {save_path}")
    except Exception as e:
        print(f"Error saving output image: {str(e)}")
        raise
        
# --------------------------
# 7. Band-wise reconstruction quality (scatter plots & histograms)
# --------------------------

def plot_band_comparison(original, reconstructed, band_idx=0, sample_size=1000):
    """Compare original vs reconstructed bands"""
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.scatter(original[:sample_size, band_idx], reconstructed[:sample_size, band_idx], alpha=0.3)
    plt.plot([0, 1], [0, 1], 'r--')
    plt.title(f'Band {band_idx+1} Reconstruction')
    plt.xlabel('Original')
    plt.ylabel('Reconstructed')
    
    plt.subplot(1, 2, 2)
    plt.hist(original[:, band_idx], bins=50, alpha=0.5, label='Original')
    plt.hist(reconstructed[:, band_idx], bins=50, alpha=0.5, label='Reconstructed')
    plt.title(f'Band {band_idx+1} Distribution')
    plt.legend()
    plt.tight_layout()
    plt.savefig('band_comparison.png')
    plt.close()

# --------------------------
# 8. Feature space structure (t-SNE plots)
# --------------------------

def visualize_tsne(features, n_samples=5000):
    """Visualize high-dim features using t-SNE"""
    if len(features) > n_samples:
        indices = np.random.choice(len(features), n_samples, replace=False)
        features = features[indices]
    
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    embedded = tsne.fit_transform(features)
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=embedded[:, 0], y=embedded[:, 1], alpha=0.6)
    plt.title('t-SNE of Learned Features')
    plt.savefig('tsne_features.png')
    plt.close()
    
# --------------------------
# 9. Cluster Visualization - spatial distribution (overlaid on RGB)
# --------------------------

def plot_cluster_results(image, clusters, save_path='cluster_results.png'):
    """Visualize clusters overlaid on RGB image"""
    plt.figure(figsize=(15, 10))
    
    # Create RGB preview (using typical Landsat bands)
    rgb = np.stack([
        image[3],  # Red
        image[2],  # Green
        image[1]   # Blue
    ], axis=-1)
    rgb = (rgb * 255).astype(np.uint8)
    
    plt.subplot(1, 2, 1)
    plt.imshow(rgb)
    plt.title('RGB Preview')
    
    plt.subplot(1, 2, 2)
    plt.imshow(clusters, cmap='tab20')
    plt.title('DEC Clusters')
    plt.colorbar()
    
    plt.savefig(save_path)
    plt.close()
    
# --------------------------
# 10. Main Function
# --------------------------
def main():
    # (1) System time when code starts
    start_time = time.time()
    start_datetime = datetime.datetime.now()
    print("="*60)
    print(f"[CODE START] System Time: {start_datetime.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
    print("="*60)
    
    start = time.time()
    INPUT_IMAGE_PATH = r"c:\SUS\DCP\lc_1\data\images\1993_image.tif"
    OUTPUT_IMAGE_PATH = r"c:\SUS\DCP\lc_1\outputs\1993_spectx_7.tif"
    DEC_CLASS_PATH = r"c:\SUS\DCP\lc_1\outputs\1993_spectx_dec.tif"
    N_CLUSTERS = 6  # Configurable cluster count

    # Define the checkpoint path for resuming from Step 4
    # This should be the path to the checkpoint saved after training (Step 3)
    CHECKPOINT_PATH = 'final_training_checkpoint_step3_complete.pt' # Ensure this matches the save filename in train()


    print("[Step 1] Loading Data")
    loader, coords, h, w, meta = load_landsat_data(INPUT_IMAGE_PATH)
    
    print("[Step 2] Initializing Model")
    model = SpectralTransformer().to(DEVICE)

    # Try to load a checkpoint
    if os.path.exists(CHECKPOINT_PATH):
        print(f"[Step 3/4] Attempting to load model from checkpoint: {CHECKPOINT_PATH}")
        checkpoint = load_checkpoint(CHECKPOINT_PATH, model)
        if checkpoint:
            print("Successfully loaded model from checkpoint. Skipping training.")
        else:
            print("Checkpoint loading failed or file not found. Proceeding with training.")
            print("[Step 3] Training Spectral Transformer")
            train(model, loader, coords)
    else:
        print(f"No checkpoint found at {CHECKPOINT_PATH}. Proceeding with training.")
        print("[Step 3] Training Spectral Transformer")
        train(model, loader, coords)

#    print("[Step 3] Training Spectral Transformer")
#    train(model, loader, coords)

    print("[Step 4] Saving 7-Band Output")
    save_output_image(model, loader, h, w, meta, OUTPUT_IMAGE_PATH)

    print("[Step 5] Performing DEC Classification")
    apply_dec(model, loader, coords, h, w, meta, DEC_CLASS_PATH, n_clusters=N_CLUSTERS)

    print(f"\nTotal time: {time.time()-start:.2f} seconds")

    # (2) System time when code ends
    end_time = time.time()
    end_datetime = datetime.datetime.now()
    
    # (3) Total time taken for code execution
    execution_time = end_time - start_time
    duration_timedelta = end_datetime - start_datetime
    
    print("="*60)
    print(f"[CODE END] System Time: {end_datetime.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
    print(f"[EXECUTION TIME] Total Duration: {execution_time:.2f} seconds")
    print(f"[EXECUTION TIME] Total Duration: {duration_timedelta}")
    print(f"[EXECUTION TIME] Total Duration: {int(execution_time//3600):02d}:{int((execution_time%3600)//60):02d}:{int(execution_time%60):02d}")
    print("="*60)
    
if __name__ == "__main__":
    main()