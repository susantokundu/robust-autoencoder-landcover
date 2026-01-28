'''
Robust Autoencoder with Hybrid Clustering for Land Cover Classification
with Spatial Geometry Validation

v00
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

v01

Changes:
1. Reorganized code flow to follow exact sequence requested
2. Added detailed progress printing
3. Modified output filenames as specified
4. Enhanced final report
5. Maintained all original functionality

v02

Changes:
1. Added spatial geometry validation for all outputs
2. Maintained all original functionality
3. Enhanced error reporting
4. Kept existing progress monitoring

v03

Changes:
1. Added single-band output for all classification methods
2. Maintained all monitoring and progress features
3. Enhanced file naming convention
4. Preserved spatial geometry validation

v04

Changes:
1. Added quantitative clustering metrics (Silhouette, Calinski-Harabasz, Davies-Bouldin)
2. Retained all existing code functionality exactly

v05
Cluster clount changed to 5 for KNN, GMM and Hybrid

v06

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

v07
    added pixel count of input and output .tiff images
    
v08
    align cluster characteristics.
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

from scipy.spatial.distance import cdist  # v08
import collections # v07 
import sys  # v07

# Get the year interactively from Landsat images 1993, 2003, 2013 and 2023 
year = input("Enter the year (in YYYY format): ") 

# v07 Add this Tee class for dual output
class Tee:
    def __init__(self, *files):
        self.files = files
        
    def write(self, text):
        for f in self.files:
            f.write(text)
            
    def flush(self):
        for f in self.files:
            if hasattr(f, 'flush'):
                f.flush()

# v08 Add this function to align cluster labels
def align_cluster_labels(method_labels, reference_labels, reference_centers, method_centers, k):
    """
    Align cluster labels between methods using centroid distances
    """
    # Compute distance matrix between reference and method centers
    distance_matrix = cdist(reference_centers, method_centers, 'euclidean')
    
    # Find best mapping: each reference cluster to closest method cluster
    mapping = {}
    used_method_clusters = set()
    
    # Sort by distance to ensure closest matches are assigned first
    sorted_indices = np.unravel_index(np.argsort(distance_matrix, axis=None), distance_matrix.shape)
    
    for ref_idx, method_idx in zip(sorted_indices[0], sorted_indices[1]):
        if ref_idx not in mapping and method_idx not in used_method_clusters:
            mapping[ref_idx] = method_idx
            used_method_clusters.add(method_idx)
            if len(mapping) == k:
                break
    
    # Create reverse mapping: method label -> reference label
    reverse_mapping = {v: k for k, v in mapping.items()}
    
    # Apply mapping to labels
    aligned_labels = np.zeros_like(method_labels)
    for orig_label, new_label in reverse_mapping.items():
        aligned_labels[method_labels == orig_label] = new_label
    
    return aligned_labels


# v07 Add this helper function for counting pixels : v07
def count_pixels(arr, k):
    """Count pixels by class and return statistics"""
    counts = collections.defaultdict(int)
    unique, counts_arr = np.unique(arr, return_counts=True)
    for val, count in zip(unique, counts_arr):
        counts[val] = count
        
    # Calculate percentages
    total = len(arr)
    stats = {}
    for class_id in range(k):
        count = counts.get(class_id, 0)
        stats[class_id] = {
            'count': count,
            'percent': (count / total) * 100 if total > 0 else 0
        }
    
    # Add NoData counts
    nodata_count = counts.get(255, 0)
    stats[255] = {
        'count': nodata_count,
        'percent': (nodata_count / total) * 100 if total > 0 else 0
    }
    
    return stats

# v07 Added this function to print pixel counts
def print_pixel_stats(stats, k, title):
    """Print formatted pixel statistics"""
    print(f"\n{title} Pixel Counts:")
    print("-" * 40)
    print(f"{'Class':<10} {'Pixels':<15} {'Percentage':<15}")
    print("-" * 40)
    
    # Print class counts
    for class_id in range(k):
        data = stats[class_id]
        print(f"Class {class_id:<5} {data['count']:<15} {data['percent']:.4f}%")
    
    # Print NoData
    nodata = stats[255]
    print(f"{'NoData':<10} {nodata['count']:<15} {nodata['percent']:.4f}%")
    print("-" * 40)
    print(f"Total pixels: {sum(item['count'] for item in stats.values())}")
    print(f"Valid pixels: {sum(stats[i]['count'] for i in range(k))} "
          f"({sum(stats[i]['percent'] for i in range(k)):.4f}%)")
    
# v07 Add this function to save statistics to file
def save_pixel_stats_to_file(stats, k, file_path, title):
    """Save pixel statistics to text file"""
    with open(file_path, 'a') as f:
        f.write(f"\n{title} Pixel Counts:\n")
        f.write("-" * 40 + "\n")
        f.write(f"{'Class':<10} {'Pixels':<15} {'Percentage':<15}\n")
        f.write("-" * 40 + "\n")
        
        # Write class counts
        for class_id in range(k):
            data = stats[class_id]
            f.write(f"Class {class_id:<5} {data['count']:<15} {data['percent']:.4f}%\n")
        
        # Write NoData
        nodata = stats[255]
        f.write(f"{'NoData':<10} {nodata['count']:<15} {nodata['percent']:.4f}%\n")
        f.write("-" * 40 + "\n")
        f.write(f"Total pixels: {sum(item['count'] for item in stats.values())}\n")
        f.write(f"Valid pixels: {sum(stats[i]['count'] for i in range(k))} "
                f"({sum(stats[i]['percent'] for i in range(k)):.4f}%)\n\n")
    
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
    # Get k first
    k_str = input("Enter cluster count (k): ")
    try:
        k = int(k_str)
    except ValueError:
        print(f"Invalid cluster count: {k_str}. Using default k=5")
        k = 5
        k_str = "5"

    # Prepare log file
    log_path = f"D:/SUS/DCP/lc_1/outputs/{year}_{k_str}_log.txt"
    log_file = open(log_path, 'w')
    original_stdout = sys.stdout
    sys.stdout = Tee(sys.stdout, log_file)

    try:
        print(f"\n=== Starting {year} Land Cover Classification with k={k} ===")
        # Initialize
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        total_start = time.time()
        print("\n=== Land Cover Classification Pipeline Started ===")
        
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
        
        # Pixel statistics for input
        total_pixels = h * w
        valid_pixels_count = np.sum(mask)
        nodata_pixels = total_pixels - valid_pixels_count
        
        input_stats = {
            'total': total_pixels,
            'valid': valid_pixels_count,
            'nodata': nodata_pixels,
            'valid_percent': (valid_pixels_count / total_pixels) * 100,
            'nodata_percent': (nodata_pixels / total_pixels) * 100
        }
        
        print("\nInput Image Pixel Statistics:")
        print("-" * 50)
        print(f"Total pixels: {total_pixels}")
        print(f"Valid pixels: {valid_pixels_count} ({input_stats['valid_percent']:.4f}%)")
        print(f"NoData pixels: {nodata_pixels} ({input_stats['nodata_percent']:.4f}%)")
        print("-" * 50)
        
        # Create report file
        report_path = f"D:/SUS/DCP/lc_1/outputs/{year}_{k_str}_pixel_report.txt"
        with open(report_path, 'w') as f:
            f.write(f"Land Cover Classification Pixel Report - {year} (k={k})\n")
            f.write("=" * 50 + "\n\n")
            f.write("Input Image Pixel Statistics:\n")
            f.write("-" * 50 + "\n")
            f.write(f"Total pixels: {total_pixels}\n")
            f.write(f"Valid pixels: {valid_pixels_count} ({input_stats['valid_percent']:.4f}%)\n")
            f.write(f"NoData pixels: {nodata_pixels} ({input_stats['nodata_percent']:.4f}%)\n")
            f.write("-" * 50 + "\n\n")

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
            
            # Early stopping implementation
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
            
            # Monitoring
            with torch.no_grad():
                model.eval()
                sample_indices = torch.randperm(len(valid_pixels))[:min(5000, len(valid_pixels))]
                sample_data = torch.FloatTensor(valid_pixels[sample_indices.cpu().numpy()]).to(device)
                _, test_latent = model(sample_data)
                latent_history.append(test_latent.cpu().numpy())
                
                print(f"Epoch {epoch+1}/50 | Loss: {avg_loss:.6f} | Time: {time.time()-epoch_start:.2f}s")
        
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
        latent_output_path = f"D:/SUS/DCP/lc_1/outputs/{year}_latent{k}.tif"    
        latent_to_save = np.nan_to_num(latent_features, nan=-9999)
        with rasterio.open(latent_output_path, 'w', driver='GTiff', height=h, width=w,
                          count=10, dtype=np.float32, crs=meta['crs'], 
                          transform=meta['transform'], nodata=-9999) as dst:
            dst.write(latent_to_save.T.reshape(10, h, w))
        print(f"Saved latent space to {latent_output_path}")

        # [5/7] Analyzing latent space...
        # Use only valid pixels for clustering
        valid_latent = latent_features[latent_mask]
        
        # (c) KNN clustering (only on valid pixels)
        print(f"\n[5/7] Running K-Means clustering (k={k})...")
        kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        kmeans_labels_valid = kmeans.fit_predict(valid_latent)
        kmeans_centers = kmeans.cluster_centers_
        
        # Create full classification array with NoData (255)
        full_kmeans = np.full((h*w), 255, dtype=np.uint8)
        full_kmeans[latent_mask] = kmeans_labels_valid
        kmeans_metrics = evaluate_clustering(valid_latent, kmeans_labels_valid, "KNN")

        # Save K-Means as reference
        reference_labels = kmeans_labels_valid
        reference_centers = kmeans_centers
        
        # Save KNN outputs
        knn_output_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_knn{k}.tif"
        knn_singleband_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_knn{k}_band1.tif"       

        save_classification_output(knn_output_path, full_kmeans, meta, h, w, band_count=7)
        save_single_band_output(knn_singleband_path, full_kmeans, meta, h, w)
        
        # Pixel counting for KNN
        knn_stats = count_pixels(full_kmeans, k)
        print_pixel_stats(knn_stats, k, "K-Means Classification")
        save_pixel_stats_to_file(knn_stats, k, report_path, "K-Means Classification")

        # (d) GMM clustering
        print(f"\n[6/7] Running GMM clustering (k={k})...")
        gmm = GaussianMixture(n_components=k, covariance_type='full', random_state=42, n_init=3)
        gmm_labels_valid = gmm.fit_predict(valid_latent)
        gmm_metrics = evaluate_clustering(valid_latent, gmm_labels_valid, "GMM")
        gmm_centers = gmm.means_  # Get GMM centroids
        
        # Create full GMM classification array
        full_gmm = np.full((h*w), 255, dtype=np.uint8)
        full_gmm[latent_mask] = gmm_labels_valid
       
        # Align GMM labels to K-Means reference
        gmm_labels_valid = align_cluster_labels(
            gmm_labels_valid, 
            reference_labels, 
            reference_centers,
            gmm_centers,
            k
        )

        # Save GMM outputs 
        gmm_output_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_gmm{k}.tif"
        gmm_singleband_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_gmm{k}_band1.tif"       
        
        save_classification_output(gmm_output_path, full_gmm, meta, h, w, band_count=7)
        save_single_band_output(gmm_singleband_path, full_gmm, meta, h, w)
        
        # Pixel counting for GMM
        gmm_stats = count_pixels(full_gmm, k)
        print_pixel_stats(gmm_stats, k, "GMM Classification")
        save_pixel_stats_to_file(gmm_stats, k, report_path, "GMM Classification")

        # (e) Sequential KNN+GMM clustering
        print(f"\n[7/7] Running sequential K-Means + GMM clustering (k={k})...")
        gmm_hybrid = GaussianMixture(n_components=k,
                                   covariance_type='full',
                                   means_init=kmeans.cluster_centers_,
                                   random_state=42,
                                   n_init=1)
        hybrid_labels_valid = gmm_hybrid.fit_predict(valid_latent)
        hybrid_metrics = evaluate_clustering(valid_latent, hybrid_labels_valid, "Hybrid")
        hybrid_centers = gmm_hybrid.means_  # Get hybrid centroids
                
        # Align Hybrid labels to K-Means reference
        hybrid_labels_valid = align_cluster_labels(hybrid_labels_valid, 
            reference_labels, 
            reference_centers,
            hybrid_centers,
            k
        )
        
        # Create full hybrid classification array
        full_hybrid = np.full((h*w), 255, dtype=np.uint8)
        full_hybrid[latent_mask] = hybrid_labels_valid
        
        # Save hybrid outputs  
        hybrid_output_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_knn-gmm{k}.tif"
        hybrid_singleband_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_knn-gmm{k}_band1.tif"       
        
        save_classification_output(hybrid_output_path, full_hybrid, meta, h, w, band_count=7)
        save_single_band_output(hybrid_singleband_path, full_hybrid, meta, h, w)
        
        # Pixel counting for Hybrid
        hybrid_stats = count_pixels(full_hybrid, k)
        print_pixel_stats(hybrid_stats, k, "Hybrid Classification")
        save_pixel_stats_to_file(hybrid_stats, k, report_path, "Hybrid Classification")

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
            for method, path in [(f'KNN (k={k})', knn_output_path),
                                (f'GMM (k={k})', gmm_output_path),
                                (f'Hybrid (k={k})', hybrid_output_path)]:
                shape = verify_spatial_geometry(path, expected_class_shape)
                print(f"- {method} (7-band) geometry valid: {shape}")
            
            # Verify single-band outputs
            for method, path in [(f'KNN (k={k})', knn_singleband_path),
                                (f'GMM (k={k})', gmm_singleband_path),
                                (f'Hybrid (k={k})', hybrid_singleband_path)]:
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
        print(f"\nPixel report: {report_path}")
        print(f"\nConsole log: {log_path}")
        print("\n=== Processing Complete ===")
        
    except Exception as e:
        print(f"\n!!! ERROR OCCURRED: {str(e)} !!!")
        import traceback
        traceback.print_exc()
    finally:
        # Restore stdout and close log file
        sys.stdout = original_stdout
        log_file.close()
        print(f"\n=== Console log saved to {log_path} ===")

if __name__ == "__main__":
    generate_labels()