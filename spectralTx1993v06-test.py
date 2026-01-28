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

import matplotlib.pyplot as plt
import seaborn as sns

import gc

import sys
import traceback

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
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    batch_idx=batch_idx,
                    loss=loss.item()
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

    return train_history

# Helper functions
def save_checkpoint(model, optimizer, epoch, batch_idx, loss):
    """Save training checkpoint"""
    torch.save({
        'epoch': epoch,
        'batch': batch_idx,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'loss': loss,
    }, f'checkpoint_epoch{epoch}_batch{batch_idx}.pt')
    gc.collect()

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

def apply_dec(model, loader, coords, h, w, meta, output_path, input_image_path, n_clusters=5):
    """
    Perform Deep Embedded Clustering and save classification results
    
    Args:
        model: Trained model for feature extraction
        loader: DataLoader containing image data
        coords: Pixel coordinates array
        h: Image height
        w: Image width  
        meta: Image metadata dictionary
        output_path: Path to save classification result
        input_image_path: Path to original input image
        n_clusters: Number of clusters (default=5)
        
    Returns:
        Dictionary containing clustering metrics
    """
    print(f"\n[Applying DEC for classification - Clusters: {n_clusters}]")
    model.eval()
    
    # 1. Feature Extraction
    features = []
    pixel_samples = []
    
    with torch.no_grad():
        for (x,) in tqdm(loader, desc="Extracting Features"):
            x = x.to(DEVICE)
            _, feat = model(x)
            features.append(feat.cpu())
            pixel_samples.append(x.cpu())
    
    # Convert to numpy arrays
    features = torch.cat(features).numpy()
    pixel_samples = torch.cat(pixel_samples).numpy()
    
    # Feature standardization
    features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8)

    # 2. Clustering with improved parameters
    print("\n[Clustering]")
    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=min(4096, len(features)),  # Adaptive batch size
        n_init=10,
        max_iter=300,
        random_state=42,
        compute_labels=True,
        reassignment_ratio=0.1  # Better cluster stability
    ).fit(features)
    
    preds = km.predict(features).reshape(h, w)

    # 3. Cluster Quality Assessment
    print("\n[Cluster Quality Evaluation]")
    
    # Smart sampling preserving cluster distribution
    sample_size = min(10000, len(features))
    indices = cluster_preserving_sample(features, km.labels_, sample_size)
    
    silhouette = silhouette_score(features[indices], km.labels_[indices])
    calinski = calinski_harabasz_score(features[indices], km.labels_[indices]) 
    davies = davies_bouldin_score(features[indices], km.labels_[indices])
    
    print(f"Silhouette Score: {silhouette:.4f} (Higher=better)")
    print(f"Calinski-Harabasz Index: {calinski:.2f} (Higher=better)") 
    print(f"Davies-Bouldin Score: {davies:.4f} (Lower=better)")

    # 4. Visualization
    visualize_cluster_metrics(
        features[indices],
        km.labels_[indices],
        pixel_samples[indices],
        n_clusters,
        km
    )
    
    # 5. Save Results
    try:
        # Load and visualize original image with clusters
        with rasterio.open(input_image_path) as src:
            img = src.read()
        plot_cluster_results(img, preds, 'cluster_visualization.png')
        
        # Save classification result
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
        
    except Exception as e:
        print(f"Error during DEC result saving: {str(e)}")
        if os.path.exists(output_path):
            os.remove(output_path)
        raise

    return {
        'silhouette': silhouette,
        'calinski_harabasz': calinski,
        'davies_bouldin': davies,
        'cluster_distribution': dict(zip(*np.unique(preds, return_counts=True)))
    }

def cluster_preserving_sample(features, labels, sample_size):
    """Stratified sampling that preserves cluster distribution"""
    n_clusters = len(np.unique(labels))
    samples_per_cluster = sample_size // n_clusters
    indices = []
    
    for cluster in range(n_clusters):
        cluster_indices = np.where(labels == cluster)[0]
        if len(cluster_indices) > samples_per_cluster:
            selected = np.random.choice(cluster_indices, samples_per_cluster, replace=False)
            indices.extend(selected)
        else:
            indices.extend(cluster_indices)
    
    return np.array(indices)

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
    """
    Save reconstructed 7-band output image
    Handles any image size including non-standard dimensions
    """
    print(f"\n[Saving 7-band output - Dimensions: {h}x{w} pixels]")
    model.eval()
    
    # Configure output metadata - without tiling for small images
    output_meta = meta.copy()
    output_meta.update({
        'count': 7,
        'dtype': 'float32',
        'nodata': None,
        'compress': 'lzw'
    })
    
    # Only enable tiling for images larger than 256x256
    if h >= 256 and w >= 256:
        output_meta.update({
            'tiled': True,
            'blockxsize': 256,
            'blockysize': 256
        })
    else:
        print("Using non-tiled storage for small image")

    try:
        with rasterio.open(save_path, 'w', **output_meta) as dst:
            # Process one band at a time
            for band in tqdm(range(7), desc="Processing bands"):
                band_data = np.zeros((h, w), dtype=np.float32)
                
                # Process in row batches for memory efficiency
                for row in range(h):
                    start_idx = row * w
                    end_idx = start_idx + w
                    x = loader.dataset.tensors[0][start_idx:end_idx].to(DEVICE)
                    
                    with torch.no_grad():
                        out, _ = model(x)
                        band_data[row] = out[:, band].cpu().numpy()
                
                # Write the completed band
                dst.write(band_data, band + 1)
        
        print(f"Successfully saved: {save_path}")
        
        # Generate quality check plots
        sample_size = min(5000, h*w)
        indices = np.random.choice(h*w, sample_size, replace=False)
        original_sample = loader.dataset.tensors[0].numpy()[indices]
        
        with rasterio.open(save_path) as src:
            recon_sample = np.stack([src.read(b+1).flatten()[indices] for b in range(7)], axis=-1)
        
        plot_band_comparison(original_sample, recon_sample, band_idx=3)
        
    except Exception as e:
        print(f"Error saving output image: {str(e)}")
        if os.path.exists(save_path):
            os.remove(save_path)
        raise RuntimeError(f"Failed to save output image: {str(e)}")
        
# --------------------------
# 7. Band-wise reconstruction quality (scatter plots & histograms)
# --------------------------

def plot_band_comparison(original, reconstructed, band_idx=0, sample_size=10000):
    """Compare original vs reconstructed bands with improved sampling and visualization"""
    # Input validation
    assert original.shape == reconstructed.shape, \
        f"Shape mismatch: original {original.shape} vs reconstructed {reconstructed.shape}"
    assert 0 <= band_idx < original.shape[1], \
        f"band_idx {band_idx} out of range for {original.shape[1]} bands"
    
    # Smart sampling - preserve distribution while reducing points
    if len(original) > sample_size:
        # Stratified sampling by quantiles to maintain distribution
        n_strata = 20
        quantiles = np.linspace(0, 1, n_strata+1)
        bins = np.quantile(original[:, band_idx], quantiles)
        bin_indices = np.digitize(original[:, band_idx], bins[:-1])
        
        samples_per_stratum = sample_size // n_strata
        indices = []
        
        for stratum in range(n_strata):
            stratum_idx = np.where(bin_indices == stratum)[0]
            if len(stratum_idx) > samples_per_stratum:
                selected = np.random.choice(stratum_idx, samples_per_stratum, replace=False)
                indices.extend(selected)
            else:
                indices.extend(stratum_idx)
        
        indices = np.array(indices)
        np.random.shuffle(indices)
    else:
        indices = np.arange(len(original))
    
    # Create figure with constrained layout
    fig = plt.figure(figsize=(14, 6), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1])
    
    # Scatter plot with density coloring
    ax1 = fig.add_subplot(gs[0])
    hb = ax1.hexbin(
        original[indices, band_idx],
        reconstructed[indices, band_idx],
        gridsize=100,
        cmap='viridis',
        bins='log',
        mincnt=1
    )
    plt.colorbar(hb, ax=ax1, label='Point density')
    ax1.plot([0, 1], [0, 1], 'r--', linewidth=1)
    ax1.set_title(f'Band {band_idx+1} Reconstruction\n(Correlation: {np.corrcoef(original[indices, band_idx], reconstructed[indices, band_idx])[0,1]:.3f})')
    ax1.set_xlabel('Original Reflectance')
    ax1.set_ylabel('Reconstructed Reflectance')
    ax1.grid(True, alpha=0.3)
    
    # Enhanced histogram
    ax2 = fig.add_subplot(gs[1])
    ax2.hist(
        original[indices, band_idx],
        bins=50,
        alpha=0.6,
        label='Original',
        density=True,
        color='blue'
    )
    ax2.hist(
        reconstructed[indices, band_idx],
        bins=50,
        alpha=0.6,
        label='Reconstructed',
        density=True,
        color='orange'
    )
    
    # Add KDE plots
    sns.kdeplot(
        original[indices, band_idx],
        ax=ax2,
        color='blue',
        linewidth=2,
        label='Original KDE'
    )
    sns.kdeplot(
        reconstructed[indices, band_idx],
        ax=ax2,
        color='orange',
        linewidth=2,
        label='Reconstructed KDE'
    )
    
    ax2.set_title(f'Band {band_idx+1} Distribution')
    ax2.set_xlabel('Reflectance Value')
    ax2.set_ylabel('Density')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Save high-quality output
    plt.savefig(
        'band_reconstruction_quality.png',
        dpi=300,
        bbox_inches='tight',
        facecolor='white'
    )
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
    
    # Initialize paths and parameters
    INPUT_IMAGE_PATH = r"D:\SUS\DCP\lc_1\data\images\1993_test.tif"
    OUTPUT_IMAGE_PATH = r"D:\SUS\DCP\lc_1\outputs\1993_test_spectx_7.tif"
    DEC_CLASS_PATH = r"D:\SUS\DCP\lc_1\outputs\1993_test_spectx_dec.tif"
    N_CLUSTERS = 6  # Configurable cluster count

    try:
        print("[Step 1] Loading Data")
        loader, coords, h, w, meta = load_landsat_data(INPUT_IMAGE_PATH)
        
        print("[Step 2] Initializing Model")
        model = SpectralTransformer().to(DEVICE)

        print("[Step 3] Training Spectral Transformer")
        train(model, loader, coords)

        print("[Step 4] Saving 7-Band Output")
        save_output_image(model, loader, h, w, meta, OUTPUT_IMAGE_PATH)

        print("[Step 5] Performing DEC Classification")
        apply_dec(
            model=model,
            loader=loader,
            coords=coords,
            h=h,
            w=w,
            meta=meta,
            output_path=DEC_CLASS_PATH,
            input_image_path=INPUT_IMAGE_PATH,  # Added missing argument
            n_clusters=N_CLUSTERS
        )

    except Exception as e:
        print(f"\nError in main execution: {str(e)}")
        traceback.print_exc()
        sys.exit(1)

    finally:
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