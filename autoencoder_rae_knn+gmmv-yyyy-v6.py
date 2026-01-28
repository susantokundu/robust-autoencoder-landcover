'''
Robust Autoencoder with Hybrid Clustering for Land Cover Classification
with Spatial Geometry Validation

v00 for 2023
Basic
    Same input/output file paths and formats
    Latent space visualization (enhanced version)
    Clustering approach (with option for optimal k)
    Identical output GeoTIFF structure
    Progress reporting format

Improvements made:
    Proper GPU/CPU handling
    Fixed early stopping implementation
    Consistent use of improved loss function
    Better organized code structure
    More robust model saving
    Enhanced visualization saving

v01 for 2023

Changes:
1. Reorganized code flow to follow exact sequence requested
2. Added detailed progress printing
3. Modified output filenames as specified
4. Enhanced final report
5. Maintained all original functionality

v02 for 2023

Changes:
1. Added spatial geometry validation for all outputs
2. Maintained all original functionality
3. Enhanced error reporting
4. Kept existing progress monitoring

v03 for 2023

Changes:
1. Added single-band output for all classification methods
2. Maintained all monitoring and progress features
3. Enhanced file naming convention
4. Preserved spatial geometry validation

v04 for 2023

Changes:
1. Added quantitative clustering metrics (Silhouette, Calinski-Harabasz, Davies-Bouldin)
2. Retained all existing code functionality exactly

v05 for 2023
Cluster clount changed to 5 for KNN, GMM and Hybrid

v06 2025-07-08

NoData Handling:
    Properly masks invalid pixels during preprocessing
    Sets NoData values to 255 in classification outputs
    Uses nodata=255 in output metadata
    Added necessary masking logic

QGIS Compatibility:
    Explicit NoData values (255) ensure all pixels render correctly
    Valid pixels get classification labels 0-4
    Invalid pixels are properly excluded

Efficiency:
    Processes only valid pixels during training
    Handles full image in batches for memory efficiency
    Maintains performance metrics and visualizations
    Adding flexible year-based processin

'''

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import rasterio
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import time
import matplotlib.pyplot as plt
from scipy.stats import mode

# Get year interactively
year = input("Enter the year (YYYY format): ")

    
class RobustAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        # Encoder with batch normalization
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 10)  # 10D latent space
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(10, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, input_dim)
        )
    
    def forward(self, x):
        latent = self.encoder(x)
        return self.decoder(latent), latent

def improved_loss_function(recon, original, latent):
    mse = F.mse_loss(recon, original)
    spectral_loss = F.l1_loss(recon[:,:3], original[:,:3])
    latent_l2 = torch.mean(torch.norm(latent, p=2, dim=1))
    latent_l1 = torch.mean(torch.norm(latent, p=1, dim=1))
    return (mse + 0.5*spectral_loss + 0.01*latent_l2 + 0.005*latent_l1)

def plot_latent_space(latent_features, labels, method_name):
    plt.figure(figsize=(15,10))
    plt.suptitle(f"Latent Space Visualization ({method_name})", y=1.02)
    for i in range(5):
        for j in range(i+1,5):
            plt.subplot(4, 4, (i*3)+j)
            plt.scatter(latent_features[:,i], latent_features[:,j], 
                       c=labels, s=1, cmap='viridis')
            plt.colorbar()
            plt.title(f"Dim {i} vs Dim {j}")
    plt.tight_layout()
    output_path = f"D:/SUS/DCP/lc_1/outputs/1993_latent_{method_name.replace(' ','_')}.png"
    output_path = f"D:/SUS/DCP/lc_1/outputs/{year}_latent_{method_name.replace(' ','_')}.png"
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Saved latent visualization to {output_path}")

def verify_spatial_geometry(file_path, expected_shape):
    """Verify spatial dimensions of output file"""
    with rasterio.open(file_path) as src:
        actual_shape = (src.height, src.width, src.count)
        if actual_shape != expected_shape:
            raise ValueError(f"Spatial geometry mismatch in {file_path}\n"
                          f"Expected: {expected_shape}\n"
                          f"Actual: {actual_shape}")
        return actual_shape

def save_classification_output(output_path, labels, meta, h, w, band_count=7):
    """Save classification results with specified band count"""
    meta = meta.copy()
    meta.update(count=band_count, dtype='uint8', nodata=255)
    
    with rasterio.open(output_path, 'w', **meta) as dst:
        cleaned_labels = np.nan_to_num(labels, nan=255).astype(np.uint8)
        for band in range(band_count):
            dst.write(cleaned_labels.reshape(h, w), band+1)
    print(f"Saved {band_count}-band results to {output_path}")

def save_single_band_output(output_path, labels, meta, h, w):
    """Save single-band classification results"""
    meta = meta.copy()
    meta.update(count=1, dtype='uint8', nodata=255)
    
    with rasterio.open(output_path, 'w', **meta) as dst:
        cleaned_labels = np.nan_to_num(labels, nan=255).astype(np.uint8)
        dst.write(cleaned_labels.reshape(h, w), 1)
    print(f"Saved single-band results to {output_path}")

def evaluate_clustering(latent_features, labels, method_name):
    """Calculate quantitative clustering metrics"""
    sample_size = min(5000, len(latent_features))
    sample_idx = np.random.choice(len(latent_features), sample_size, replace=False)
    sample_data = latent_features[sample_idx]
    sample_labels = labels[sample_idx]
    
    silhouette = silhouette_score(sample_data, sample_labels)
    calinski = calinski_harabasz_score(sample_data, sample_labels)
    davies = davies_bouldin_score(sample_data, sample_labels)
    
    print(f"\n{method_name} Clustering Metrics:")
    print(f"- Silhouette Score: {silhouette:.4f} (Higher=Better)")
    print(f"- Calinski-Harabasz Index: {calinski:.2f} (Higher=Better)")
    print(f"- Davies-Bouldin Index: {davies:.4f} (Lower=Better)")
    
    return {
        'method': method_name,
        'silhouette': silhouette,
        'calinski': calinski,
        'davies': davies
    }

def generate_labels():
    k = input("Enter cluster count (k): ")
    print(f"\n=== Starting {year} Land Cover Classification with k={k} ===")
    # Initialize
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_start = time.time()
    print("\n=== Land Cover Classification Pipeline Started ===")
    
    """
    # Get year interactively
    year = input("Enter the year (YYYY format): ")
    print(f"\n=== Starting {year} Land Cover Classification ===")    
    """
    
    # Load and preprocess with NoData handling
    print("\n[1/7] Loading and preprocessing input image...")
    # Input image
    input_path = f"D:/SUS/DCP/lc_1/data/images/{year}_image.tif"

    with rasterio.open(input_path) as src:
        img = src.read()
        meta = src.meta.copy()
        nodata = src.nodata  # Get NoData value
        h, w, n_bands = img.shape[1], img.shape[2], img.shape[0]
    
    print(f"Input dimensions: Height={h}, Width={w}, Bands={n_bands}")
    
    # Step 1: Reshape and create validity mask
    pixels = img.transpose(1, 2, 0).reshape(-1, n_bands)
    mask = np.all(pixels != nodata, axis=1)  # True where valid
    
    # Step 2: Normalize only valid pixels
    valid_pixels = pixels[mask]  # Only valid pixels
    valid_pixels = (valid_pixels - valid_pixels.min(0)) / (valid_pixels.max(0) - valid_pixels.min(0) + 1e-8)
    
    # Step 3: Create full normalized array with NaNs for NoData
    normalized_pixels = np.full_like(pixels, np.nan, dtype=np.float32)
    normalized_pixels[mask] = valid_pixels
    
    # Convert to tensor - keep name 'pixels' but use normalized version
    tensor_data = torch.FloatTensor(normalized_pixels).to(device)
    
    # Create mask tensor for later use
    mask_tensor = torch.BoolTensor(mask).to(device)
    
    # Create dataloader using only valid pixels
    valid_dataset = torch.utils.data.TensorDataset(torch.FloatTensor(valid_pixels).to(device))
    loader = torch.utils.data.DataLoader(valid_dataset, batch_size=1024, shuffle=True)
    
    # Initialize model and optimizer
    print("\n[2/7] Initializing autoencoder model...")
    model = RobustAutoencoder(n_bands).float().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Training setup
    best_loss = float('inf')
    patience = 5
    no_improve = 0
    latent_history = []
    
    print("\n[3/7] Training autoencoder...")
    for epoch in range(50):  # Full training epochs
        epoch_start = time.time()
        model.train()
        total_loss = 0
        
        for batch in loader:
            optimizer.zero_grad()
            recon, latent = model(batch[0])
            loss = improved_loss_function(recon, batch[0], latent)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss/len(loader)
        scheduler.step(avg_loss)
        
        # === EARLY STOPPING IMPLEMENTATION ===
        if avg_loss < best_loss:
            best_loss = avg_loss
            no_improve = 0
            torch.save(model.state_dict(), 'D:/SUS/DCP/lc_1/outputs/best_model.pth')
            print(f"Epoch {epoch+1}: Loss improved to {best_loss:.6f} - Model saved")
        else:
            no_improve += 1
            print(f"Epoch {epoch+1}: No improvement ({no_improve}/{patience})")
            if no_improve >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
        # =====================================        
        
        # Monitoring (using only valid pixels)
        with torch.no_grad():
            model.eval()
            sample_indices = torch.randperm(len(valid_pixels))[:min(5000, len(valid_pixels))]
            sample_data = torch.FloatTensor(valid_pixels[sample_indices.cpu().numpy()]).to(device)
            _, test_latent = model(sample_data)
            latent_history.append(test_latent.cpu().numpy())
            
            print(f"Epoch {epoch+1}/50 | Loss: {avg_loss:.6f} | Time: {time.time()-epoch_start:.2f}s")

        # Early stopping
        if avg_loss < best_loss:
            best_loss = avg_loss
            no_improve = 0
            torch.save(model.state_dict(), 'D:/SUS/DCP/lc_1/outputs/best_model.pth')
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stopping triggered")
                break
    
    # Generate latent features for all pixels (including NoData)
    print("\n[4/7] Generating latent features...")
    with torch.no_grad():
        model.eval()
        # Initialize full latent array with NaNs
        full_latent = torch.full((h*w, 10), float('nan'), device=device)
        
        # Process in batches to save memory
        batch_size = 4096
        for i in range(0, len(tensor_data), batch_size):
            batch = tensor_data[i:i+batch_size]
            _, latent = model(batch)
            full_latent[i:i+batch_size] = latent
        
        # Move to CPU and convert to numpy
        latent_features = full_latent.cpu().numpy()
    
    # Create validity mask for latent space
    latent_mask = mask.copy()
    
    # Save latent space (replace NaNs with -9999)
    # Latent space
    latent_output_path = f"D:/SUS/DCP/lc_1/outputs/{year}_latent.tif"    

    latent_to_save = np.nan_to_num(latent_features, nan=-9999)
    with rasterio.open(latent_output_path, 'w', driver='GTiff', height=h, width=w,
                      count=10, dtype=np.float32, crs=meta['crs'], 
                      transform=meta['transform'], nodata=-9999) as dst:
        dst.write(latent_to_save.T.reshape(10, h, w))
    print(f"Saved latent space to {latent_output_path}")

    # [5/7] Analyzing latent space...
    # Use only valid pixels for clustering
    valid_latent = latent_features[latent_mask]
    
    # Convert k to integer
    try:
        k = int(k)
    except ValueError:
        print(f"Invalid cluster count: {k}. Using default k=5")
        k = 5
    
    # (c) KNN clustering (only on valid pixels)
    print("\nRunning K-Means clustering (k) = ", k)
    kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    kmeans_labels_valid = kmeans.fit_predict(valid_latent)
    
    
    # Create full classification array with NoData (255)
    full_kmeans = np.full((h*w), 255, dtype=np.uint8)
    full_kmeans[latent_mask] = kmeans_labels_valid
    kmeans_metrics = evaluate_clustering(valid_latent, kmeans_labels_valid, "KNN")
    
    # Save KNN outputs
    # Classification outputs
    knn_output_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_knn{k}.tif"
    knn_singleband_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_knn{k}_band1.tif"       

    save_classification_output(knn_output_path, full_kmeans, meta, h, w, band_count=7)
    save_single_band_output(knn_singleband_path, full_kmeans, meta, h, w)

    # (d) GMM clustering
    print("\nRunning GMM clustering (k)...")
    gmm = GaussianMixture(n_components=k, covariance_type='full', random_state=42, n_init=3)
    gmm_labels_valid = gmm.fit_predict(valid_latent)
    gmm_metrics = evaluate_clustering(valid_latent, gmm_labels_valid, "GMM")
    
    # Create full GMM classification array
    full_gmm = np.full((h*w), 255, dtype=np.uint8)
    full_gmm[latent_mask] = gmm_labels_valid
    
    # Save GMM outputs 
    gmm_output_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_gmm(k).tif"
    gmm_singleband_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_gmm(k)_band1.tif"       
    
    save_classification_output(gmm_output_path, full_gmm, meta, h, w, band_count=7)
    save_single_band_output(gmm_singleband_path, full_gmm, meta, h, w)

    # (e) Sequential KNN+GMM clustering
    print("\nRunning sequential K-Means + GMM clustering...")
    gmm_hybrid = GaussianMixture(n_components=k,
                               covariance_type='full',
                               means_init=kmeans.cluster_centers_,
                               random_state=42,
                               n_init=1)
    hybrid_labels_valid = gmm_hybrid.fit_predict(valid_latent)
    hybrid_metrics = evaluate_clustering(valid_latent, hybrid_labels_valid, "Hybrid")
    
    # Create full hybrid classification array
    full_hybrid = np.full((h*w), 255, dtype=np.uint8)
    full_hybrid[latent_mask] = hybrid_labels_valid
    
    # Save hybrid outputs  
    hybrid_output_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_hybrid(k).tif"
    hybrid_singleband_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_hybrid(k)_band1.tif"       
    
    save_classification_output(hybrid_output_path, full_hybrid, meta, h, w, band_count=7)
    save_single_band_output(hybrid_singleband_path, full_hybrid, meta, h, w)

    # (f) Visualize latent space
    print("\nGenerating visualizations...")
    plot_latent_space(valid_latent, kmeans_labels_valid, "KMeans")
    plot_latent_space(valid_latent, gmm_labels_valid, "GMM")
    plot_latent_space(valid_latent, hybrid_labels_valid, "Hybrid")

    # (g) Final report with spatial validation
    print("\n=== Final Report ===")
    print(f"\nTotal processing time: {time.time() - total_start:.2f} seconds")
    
    # Expected shapes
    expected_class_shape = (h, w, 7)
    expected_singleband_shape = (h, w, 1)
    expected_latent_shape = (h, w, 10)
    
    print("\nVerifying output geometries:")
    try:
        # Verify multi-band outputs
        for method, path in [('KNN', knn_output_path),
                            ('GMM', gmm_output_path),
                            ('Hybrid', hybrid_output_path)]:
            shape = verify_spatial_geometry(path, expected_class_shape)
            print(f"- {method} (7-band) geometry valid: {shape}")
        
        # Verify single-band outputs
        for method, path in [('KNN', knn_singleband_path),
                            ('GMM', gmm_singleband_path),
                            ('Hybrid', hybrid_singleband_path)]:
            shape = verify_spatial_geometry(path, expected_singleband_shape)
            print(f"- {method} (1-band) geometry valid: {shape}")
        
        # Verify latent space
        latent_shape = verify_spatial_geometry(latent_output_path, expected_latent_shape)
        print(f"- Latent space geometry valid: {latent_shape}")
        
        print("\n=== Spatial Geometry Validation Successful ===")
    except ValueError as e:
        print(f"\nERROR: {str(e)}")
        raise
    
    # Performance summary
    print("\n=== Clustering Performance Summary ===")
    print("\nBest performing method by metric:")
    metrics = [kmeans_metrics, gmm_metrics, hybrid_metrics]
    
    best_silhouette = max(metrics, key=lambda x: x['silhouette'])
    print(f"- Silhouette Score: {best_silhouette['method']} ({best_silhouette['silhouette']:.4f})")
    
    best_calinski = max(metrics, key=lambda x: x['calinski'])
    print(f"- Calinski-Harabasz: {best_calinski['method']} ({best_calinski['calinski']:.2f})")
    
    best_davies = min(metrics, key=lambda x: x['davies'])
    print(f"- Davies-Bouldin: {best_davies['method']} ({best_davies['davies']:.4f})")
    
    print("\nOutput Files Generated:")
    print("\nMulti-band (7-band) outputs:")
    print(f"- K-Means: {knn_output_path}")
    print(f"- GMM: {gmm_output_path}")
    print(f"- Hybrid: {hybrid_output_path}")
    
    print("\nSingle-band outputs:")
    print(f"- K-Means: {knn_singleband_path}")
    print(f"- GMM: {gmm_singleband_path}")
    print(f"- Hybrid: {hybrid_singleband_path}")
    
    print(f"\nLatent space: {latent_output_path}")
    print("\n=== Processing Complete ===")

if __name__ == "__main__":
    generate_labels()