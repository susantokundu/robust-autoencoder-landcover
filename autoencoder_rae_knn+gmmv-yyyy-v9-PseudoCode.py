'''
Robust Autoencoder with Hybrid Clustering for Land Cover Classification
with Spatial Geometry Validation

Version History:
v00 - Basic implementation with input/output handling, visualization, and clustering
v01 - Reorganized code flow and enhanced progress reporting
v02 - Added spatial geometry validation for all outputs
v03 - Added single-band output for all classification methods
v04 - Added quantitative clustering metrics (Silhouette, Calinski-Harabasz, Davies-Bouldin)
v05 - Changed cluster count to 5 for KNN, GMM and Hybrid
v06 - Added NoData handling and QGIS compatibility
v07 - Added pixel count statistics for input and output .tiff images
v08 - Added cluster label alignment to ensure consistency across methods
'''

# ==============================================================================
# IMPORT LIBRARIES
# ==============================================================================

# Numerical computation
import numpy as np

# PyTorch for deep learning
import torch
import torch.nn as nn  # Neural network modules
import torch.nn.functional as F  # Functional operations (loss functions, etc.)

# Geospatial data handling
import rasterio  # Read/write georeferenced raster data

# Scikit-learn clustering algorithms
from sklearn.cluster import KMeans  # K-Means clustering
from sklearn.mixture import GaussianMixture  # Gaussian Mixture Model clustering

# Clustering evaluation metrics
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

# Utilities
import time  # Track processing time
import matplotlib.pyplot as plt  # Visualization
from scipy.stats import mode  # Statistical mode calculation
from scipy.spatial.distance import cdist  # Distance matrix computation for label alignment (v08)
import collections  # For counting pixel statistics (v07)
import sys  # System utilities for output redirection (v07)

# ==============================================================================
# USER INPUT - GET PROCESSING YEAR
# ==============================================================================

# Prompt user to enter the year for processing (e.g., 1993, 2003, 2013, 2023)
year = input("Enter the year (in YYYY format): ") 

# ==============================================================================
# TEE CLASS - DUAL OUTPUT TO CONSOLE AND LOG FILE (v07)
# ==============================================================================

class Tee:
    """
    Utility class to write output to multiple file streams simultaneously.
    This allows us to display output on console while also saving to a log file.
    """
    def __init__(self, *files):
        """
        Initialize with multiple file objects.
        Args:
            *files: Variable number of file objects to write to
        """
        self.files = files
        
    def write(self, text):
        """
        Write text to all registered file objects.
        Args:
            text: String to write
        """
        for f in self.files:
            f.write(text)
            
    def flush(self):
        """
        Flush all file buffers to ensure data is written to disk.
        """
        for f in self.files:
            if hasattr(f, 'flush'):
                f.flush()

# ==============================================================================
# CLUSTER LABEL ALIGNMENT FUNCTION (v08)
# ==============================================================================

def align_cluster_labels(method_labels, reference_labels, reference_centers, method_centers, k):
    """
    Align cluster labels between different clustering methods using centroid distances.
    This ensures that cluster 0 in one method corresponds to the same land cover type
    as cluster 0 in another method, enabling meaningful comparison.
    
    Args:
        method_labels: Cluster labels from the method to be aligned
        reference_labels: Cluster labels from the reference method (usually K-Means)
        reference_centers: Cluster centroids from the reference method
        method_centers: Cluster centroids from the method to be aligned
        k: Number of clusters
    
    Returns:
        aligned_labels: Re-labeled cluster assignments matching the reference
    """
    # Compute pairwise Euclidean distances between reference and method centroids
    # This creates a k×k matrix where element [i,j] is the distance from 
    # reference cluster i to method cluster j
    distance_matrix = cdist(reference_centers, method_centers, 'euclidean')
    
    # Initialize mapping dictionary: reference_cluster_id -> method_cluster_id
    mapping = {}
    used_method_clusters = set()  # Track which method clusters have been assigned
    
    # Sort all distances to assign closest matches first
    # This ensures optimal one-to-one mapping between clusters
    sorted_indices = np.unravel_index(np.argsort(distance_matrix, axis=None), distance_matrix.shape)
    
    # Iterate through sorted distance pairs to create mapping
    for ref_idx, method_idx in zip(sorted_indices[0], sorted_indices[1]):
        # Only map if this reference cluster hasn't been mapped and 
        # this method cluster hasn't been used
        if ref_idx not in mapping and method_idx not in used_method_clusters:
            mapping[ref_idx] = method_idx
            used_method_clusters.add(method_idx)
            # Stop when all k clusters are mapped
            if len(mapping) == k:
                break
    
    # Create reverse mapping: method_label -> reference_label
    # This tells us what new label each original method label should receive
    reverse_mapping = {v: k for k, v in mapping.items()}
    
    # Apply the mapping to relabel all pixels
    aligned_labels = np.zeros_like(method_labels)
    for orig_label, new_label in reverse_mapping.items():
        aligned_labels[method_labels == orig_label] = new_label
    
    return aligned_labels

# ==============================================================================
# PIXEL COUNTING AND STATISTICS FUNCTIONS (v07)
# ==============================================================================

def count_pixels(arr, k):
    """
    Count pixels by classification class and return detailed statistics.
    
    Args:
        arr: Flattened array of pixel classifications
        k: Number of valid classes (0 to k-1)
    
    Returns:
        stats: Dictionary with counts and percentages for each class and NoData
    """
    # Initialize counter dictionary
    counts = collections.defaultdict(int)
    
    # Get unique values and their counts
    unique, counts_arr = np.unique(arr, return_counts=True)
    for val, count in zip(unique, counts_arr):
        counts[val] = count
    
    # Calculate total pixels for percentage computation
    total = len(arr)
    stats = {}
    
    # Compile statistics for each valid class (0 to k-1)
    for class_id in range(k):
        count = counts.get(class_id, 0)  # Get count, default to 0 if class not present
        stats[class_id] = {
            'count': count,
            'percent': (count / total) * 100 if total > 0 else 0
        }
    
    # Add NoData statistics (pixels with value 255)
    nodata_count = counts.get(255, 0)
    stats[255] = {
        'count': nodata_count,
        'percent': (nodata_count / total) * 100 if total > 0 else 0
    }
    
    return stats

def print_pixel_stats(stats, k, title):
    """
    Print formatted pixel statistics to console.
    
    Args:
        stats: Statistics dictionary from count_pixels()
        k: Number of valid classes
        title: Title for the statistics table
    """
    print(f"\n{title} Pixel Counts:")
    print("-" * 40)
    print(f"{'Class':<10} {'Pixels':<15} {'Percentage':<15}")
    print("-" * 40)
    
    # Print statistics for each class
    for class_id in range(k):
        data = stats[class_id]
        print(f"Class {class_id:<5} {data['count']:<15} {data['percent']:.4f}%")
    
    # Print NoData statistics
    nodata = stats[255]
    print(f"{'NoData':<10} {nodata['count']:<15} {nodata['percent']:.4f}%")
    print("-" * 40)
    
    # Print summary
    print(f"Total pixels: {sum(item['count'] for item in stats.values())}")
    print(f"Valid pixels: {sum(stats[i]['count'] for i in range(k))} "
          f"({sum(stats[i]['percent'] for i in range(k)):.4f}%)")
    
def save_pixel_stats_to_file(stats, k, file_path, title):
    """
    Save pixel statistics to a text file.
    
    Args:
        stats: Statistics dictionary from count_pixels()
        k: Number of valid classes
        file_path: Path to output text file
        title: Title for the statistics section
    """
    # Append statistics to the report file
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

# ==============================================================================
# NEURAL NETWORK ARCHITECTURE - ROBUST AUTOENCODER
# ==============================================================================

class RobustAutoencoder(nn.Module):
    """
    Deep autoencoder neural network for dimensionality reduction and feature extraction.
    
    Architecture:
    - Encoder: Compresses input from n_bands to 10-dimensional latent space
    - Decoder: Reconstructs original n_bands from latent representation
    - Uses batch normalization and dropout for regularization
    """
    def __init__(self, input_dim):
        """
        Initialize the autoencoder architecture.
        
        Args:
            input_dim: Number of input features (spectral bands)
        """
        super().__init__()
        
        # ENCODER: Compress input to low-dimensional latent space
        self.encoder = nn.Sequential(
            # First encoding layer: input_dim -> 128
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),  # Normalize activations for stable training
            nn.LeakyReLU(0.2),     # Non-linear activation with small negative slope
            nn.Dropout(0.3),       # Randomly drop 30% of neurons to prevent overfitting
            
            # Second encoding layer: 128 -> 64
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            
            # Final encoding layer: 64 -> 10 (latent space)
            nn.Linear(64, 10)
        )
        
        # DECODER: Reconstruct original input from latent space
        self.decoder = nn.Sequential(
            # First decoding layer: 10 -> 64
            nn.Linear(10, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            
            # Second decoding layer: 64 -> 128
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            
            # Final decoding layer: 128 -> input_dim (reconstruction)
            nn.Linear(128, input_dim)
        )
    
    def forward(self, x):
        """
        Forward pass through the autoencoder.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
        
        Returns:
            reconstruction: Reconstructed input
            latent: Low-dimensional latent representation
        """
        latent = self.encoder(x)        # Compress to latent space
        reconstruction = self.decoder(latent)  # Reconstruct from latent space
        return reconstruction, latent

# ==============================================================================
# LOSS FUNCTION - MULTI-COMPONENT OBJECTIVE
# ==============================================================================

def improved_loss_function(recon, original, latent):
    """
    Custom loss function combining multiple objectives for robust training.
    
    Components:
    1. MSE loss: Overall reconstruction accuracy
    2. Spectral loss: Emphasize RGB band reconstruction (first 3 bands)
    3. L2 regularization: Prevent latent space from growing too large
    4. L1 regularization: Encourage sparse latent representations
    
    Args:
        recon: Reconstructed output from decoder
        original: Original input data
        latent: Latent space representation
    
    Returns:
        total_loss: Weighted combination of all loss components
    """
    # Mean Squared Error: measures overall reconstruction quality
    mse = F.mse_loss(recon, original)
    
    # L1 loss on RGB bands: emphasizes accurate color reconstruction
    # Uses first 3 bands (assumed to be RGB)
    spectral_loss = F.l1_loss(recon[:,:3], original[:,:3])
    
    # L2 norm of latent vectors: prevents latent space explosion
    # Averages the L2 norm across all samples in the batch
    latent_l2 = torch.mean(torch.norm(latent, p=2, dim=1))
    
    # L1 norm of latent vectors: encourages sparsity
    # Averages the L1 norm across all samples in the batch
    latent_l1 = torch.mean(torch.norm(latent, p=1, dim=1))
    
    # Combine all components with weights
    # Weight balance: MSE(1.0) + Spectral(0.5) + L2(0.01) + L1(0.005)
    return (mse + 0.5*spectral_loss + 0.01*latent_l2 + 0.005*latent_l1)

# ==============================================================================
# VISUALIZATION FUNCTION - LATENT SPACE EXPLORER
# ==============================================================================

def plot_latent_space(latent_features, labels, method_name):
    """
    Create pairwise scatter plots of latent dimensions colored by cluster labels.
    This helps visualize how well the clustering separates different land cover types.
    
    Args:
        latent_features: N×10 array of latent space coordinates
        labels: N-length array of cluster assignments
        method_name: Name of clustering method (for title and filename)
    """
    # Create figure with multiple subplots
    plt.figure(figsize=(15,10))
    plt.suptitle(f"Latent Space Visualization ({method_name})", y=1.02)
    
    # Plot pairwise combinations of first 5 latent dimensions
    # This creates 10 scatter plots showing different 2D projections
    for i in range(5):
        for j in range(i+1, 5):
            plt.subplot(4, 4, (i*3)+j)  # Position subplot in grid
            
            # Scatter plot: dimension i vs dimension j, colored by cluster label
            plt.scatter(latent_features[:,i], latent_features[:,j], 
                       c=labels, s=1, cmap='viridis')
            plt.colorbar()
            plt.title(f"Dim {i} vs Dim {j}")
    
    plt.tight_layout()
    
    # Save figure to outputs directory
    output_path = f"D:/SUS/DCP/lc_1/outputs/{year}_latent_{method_name.replace(' ','_')}.png"
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Saved latent visualization to {output_path}")

# ==============================================================================
# SPATIAL GEOMETRY VALIDATION
# ==============================================================================

def verify_spatial_geometry(file_path, expected_shape):
    """
    Verify that output raster has correct spatial dimensions.
    Ensures data integrity and QGIS compatibility.
    
    Args:
        file_path: Path to GeoTIFF file
        expected_shape: Tuple of (height, width, bands)
    
    Returns:
        actual_shape: Actual shape of the raster
    
    Raises:
        ValueError: If dimensions don't match expected values
    """
    with rasterio.open(file_path) as src:
        # Get actual dimensions from file
        actual_shape = (src.height, src.width, src.count)
        
        # Check if dimensions match expectations
        if actual_shape != expected_shape:
            raise ValueError(f"Spatial geometry mismatch in {file_path}\n"
                          f"Expected: {expected_shape}\n"
                          f"Actual: {actual_shape}")
        return actual_shape

# ==============================================================================
# OUTPUT SAVING FUNCTIONS
# ==============================================================================

def save_classification_output(output_path, labels, meta, h, w, band_count=7):
    """
    Save classification results as multi-band GeoTIFF.
    All bands contain identical classification data for compatibility.
    
    Args:
        output_path: Output file path
        labels: Flattened classification labels
        meta: Rasterio metadata dictionary
        h: Image height
        w: Image width
        band_count: Number of bands to write (default 7)
    """
    # Update metadata for output file
    meta = meta.copy()
    meta.update(count=band_count, dtype='uint8', nodata=255)
    
    # Write classification to file
    with rasterio.open(output_path, 'w', **meta) as dst:
        # Convert NaN values to 255 (NoData marker)
        cleaned_labels = np.nan_to_num(labels, nan=255).astype(np.uint8)
        
        # Write same classification to all bands
        for band in range(band_count):
            dst.write(cleaned_labels.reshape(h, w), band+1)
    
    print(f"Saved {band_count}-band results to {output_path}")

def save_single_band_output(output_path, labels, meta, h, w):
    """
    Save classification results as single-band GeoTIFF.
    More efficient for storage and processing.
    
    Args:
        output_path: Output file path
        labels: Flattened classification labels
        meta: Rasterio metadata dictionary
        h: Image height
        w: Image width
    """
    # Update metadata for single-band output
    meta = meta.copy()
    meta.update(count=1, dtype='uint8', nodata=255)
    
    # Write classification to file
    with rasterio.open(output_path, 'w', **meta) as dst:
        # Convert NaN values to 255 (NoData marker)
        cleaned_labels = np.nan_to_num(labels, nan=255).astype(np.uint8)
        dst.write(cleaned_labels.reshape(h, w), 1)
    
    print(f"Saved single-band results to {output_path}")

# ==============================================================================
# CLUSTERING EVALUATION METRICS
# ==============================================================================

def evaluate_clustering(latent_features, labels, method_name):
    """
    Calculate quantitative metrics to assess clustering quality.
    Uses a sample of data for computational efficiency.
    
    Metrics:
    - Silhouette Score: How well separated the clusters are (-1 to 1, higher is better)
    - Calinski-Harabasz Index: Ratio of between-cluster to within-cluster variance (higher is better)
    - Davies-Bouldin Index: Average similarity between clusters (lower is better)
    
    Args:
        latent_features: N×10 latent space coordinates
        labels: N-length cluster assignments
        method_name: Name of clustering method
    
    Returns:
        metrics_dict: Dictionary containing all computed metrics
    """
    # Use random sample of up to 5000 points for efficiency
    sample_size = min(5000, len(latent_features))
    sample_idx = np.random.choice(len(latent_features), sample_size, replace=False)
    sample_data = latent_features[sample_idx]
    sample_labels = labels[sample_idx]
    
    # Compute clustering quality metrics
    silhouette = silhouette_score(sample_data, sample_labels)
    calinski = calinski_harabasz_score(sample_data, sample_labels)
    davies = davies_bouldin_score(sample_data, sample_labels)
    
    # Print results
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

# ==============================================================================
# MAIN PROCESSING PIPELINE
# ==============================================================================

def generate_labels():
    """
    Main function that orchestrates the entire land cover classification workflow.
    
    Pipeline stages:
    1. Get cluster count from user
    2. Load and preprocess satellite imagery
    3. Train autoencoder for dimensionality reduction
    4. Extract latent features
    5. Apply clustering methods (K-Means, GMM, Hybrid)
    6. Generate visualizations and statistics
    7. Save all outputs with spatial validation
    """
    
    # ============================================================
    # STAGE 1: GET CLUSTER COUNT FROM USER
    # ============================================================
    
    k_str = input("Enter cluster count (k): ")
    try:
        k = int(k_str)
    except ValueError:
        print(f"Invalid cluster count: {k_str}. Using default k=5")
        k = 5
        k_str = "5"

    # ============================================================
    # STAGE 2: SETUP LOGGING
    # ============================================================
    
    # Create log file path based on year and cluster count
    log_path = f"D:/SUS/DCP/lc_1/outputs/{year}_{k_str}_log.txt"
    log_file = open(log_path, 'w')
    
    # Redirect stdout to both console and log file
    original_stdout = sys.stdout
    sys.stdout = Tee(sys.stdout, log_file)

    try:
        print(f"\n=== Starting {year} Land Cover Classification with k={k} ===")
        
        # ============================================================
        # STAGE 3: INITIALIZE COMPUTING ENVIRONMENT
        # ============================================================
        
        # Select GPU if available, otherwise use CPU
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        total_start = time.time()  # Start timer for total processing time
        print("\n=== Land Cover Classification Pipeline Started ===")
        
        # ============================================================
        # STAGE 4: LOAD AND PREPROCESS INPUT IMAGE
        # ============================================================
        
        print("\n[1/7] Loading and preprocessing input image...")
        
        # Construct input file path based on year
        input_path = f"D:/SUS/DCP/lc_1/data/images/{year}_image.tif"

        # Read satellite image with rasterio
        with rasterio.open(input_path) as src:
            img = src.read()  # Read all bands as 3D array (bands, height, width)
            meta = src.meta.copy()  # Copy metadata for output files
            nodata = src.nodata  # Get NoData value for masking
            h, w, n_bands = img.shape[1], img.shape[2], img.shape[0]  # Extract dimensions
        
        print(f"Input dimensions: Height={h}, Width={w}, Bands={n_bands}")
        
        # Step 1: Reshape image and create validity mask
        # Convert from (bands, height, width) to (height*width, bands)
        pixels = img.transpose(1, 2, 0).reshape(-1, n_bands)
        
        # Create mask: True for valid pixels, False for NoData
        # A pixel is valid only if ALL bands have valid values
        mask = np.all(pixels != nodata, axis=1)
        
        # Step 2: Normalize only valid pixels
        # Extract valid pixels for normalization
        valid_pixels = pixels[mask]
        
        # Min-max normalization to [0, 1] range
        # Formula: (x - min) / (max - min)
        # Add small epsilon (1e-8) to avoid division by zero
        valid_pixels = (valid_pixels - valid_pixels.min(0)) / (valid_pixels.max(0) - valid_pixels.min(0) + 1e-8)
        
        # Step 3: Create full normalized array with NaNs for NoData
        normalized_pixels = np.full_like(pixels, np.nan, dtype=np.float32)
        normalized_pixels[mask] = valid_pixels
        
        # Convert to PyTorch tensor and move to GPU/CPU
        tensor_data = torch.FloatTensor(normalized_pixels).to(device)
        
        # Create boolean mask tensor for later use
        mask_tensor = torch.BoolTensor(mask).to(device)
        
        # Create PyTorch dataset and dataloader for training
        # Only use valid pixels for training the autoencoder
        valid_dataset = torch.utils.data.TensorDataset(torch.FloatTensor(valid_pixels).to(device))
        loader = torch.utils.data.DataLoader(valid_dataset, batch_size=1024, shuffle=True)
        
        # ============================================================
        # STAGE 5: CALCULATE AND DISPLAY INPUT STATISTICS
        # ============================================================
        
        # Count total, valid, and NoData pixels
        total_pixels = h * w
        valid_pixels_count = np.sum(mask)
        nodata_pixels = total_pixels - valid_pixels_count
        
        # Create statistics dictionary
        input_stats = {
            'total': total_pixels,
            'valid': valid_pixels_count,
            'nodata': nodata_pixels,
            'valid_percent': (valid_pixels_count / total_pixels) * 100,
            'nodata_percent': (nodata_pixels / total_pixels) * 100
        }
        
        # Print statistics to console
        print("\nInput Image Pixel Statistics:")
        print("-" * 50)
        print(f"Total pixels: {total_pixels}")
        print(f"Valid pixels: {valid_pixels_count} ({input_stats['valid_percent']:.4f}%)")
        print(f"NoData pixels: {nodata_pixels} ({input_stats['nodata_percent']:.4f}%)")
        print("-" * 50)
        
        # ============================================================
        # STAGE 6: CREATE PIXEL REPORT FILE
        # ============================================================
        
        # Initialize report file with input statistics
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

        # ============================================================
        # STAGE 7: INITIALIZE AUTOENCODER MODEL
        # ============================================================
        
        print("\n[2/7] Initializing autoencoder model...")
        
        # Create model and move to GPU/CPU
        model = RobustAutoencoder(n_bands).float().to(device)
        
        # Adam optimizer with L2 regularization (weight_decay)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        
        # Learning rate scheduler: reduce LR when loss plateaus
        # Reduces LR by factor of 0.5 if no improvement for 3 epochs
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3
        )
        
        # ============================================================
        # STAGE 8: SETUP TRAINING MONITORING
        # ============================================================
        
        # Early stopping variables
        best_loss = float('inf')  # Track best loss seen so far
        patience = 5  # Number of epochs to wait for improvement
        no_improve = 0  # Counter for epochs without improvement
        latent_history = []  # Store latent representations for monitoring
        
        # ============================================================
        # STAGE 9: TRAIN AUTOENCODER
        # ============================================================
        
        print("\n[3/7] Training autoencoder...")
        
        # Training loop - maximum 50 epochs (can stop early)
        for epoch in range(50):
            epoch_start = time.time()  # Track epoch duration
            
            # Set model to training mode (enables dropout, batch norm updates)
            model.train()
            total_loss = 0  # Accumulate loss over all batches
            
            # Process each batch of training data
            for batch in loader:
                # Zero gradients from previous iteration
                optimizer.zero_grad()
                
                # Forward pass: get reconstruction and latent representation
                recon, latent = model(batch[0])
                
                # Calculate loss using custom multi-component loss function
                loss = improved_loss_function(recon, batch[0], latent)
                
                # Backward pass: compute gradients
                loss.backward()
                
                # Update model parameters
                optimizer.step()
                
                # Accumulate batch loss
                total_loss += loss.item()
            
            # Calculate average loss for this epoch
            avg_loss = total_loss / len(loader)
            
            # Update learning rate based on loss plateau
            scheduler.step(avg_loss)
            
            # ========================================================
            # EARLY STOPPING CHECK
            # ========================================================
            
            if avg_loss < best_loss:
                # New best loss achieved!
                best_loss = avg_loss
                no_improve = 0  # Reset patience counter
                
                # Save the best model to disk
                torch.save(model.state_dict(), 'D:/SUS/DCP/lc_1/outputs/best_model.pth')
                print(f"Epoch {epoch+1}: Loss improved to {best_loss:.6f} - Model saved")
            else:
                # No improvement this epoch
                no_improve += 1
                print(f"Epoch {epoch+1}: No improvement ({no_improve}/{patience})")
                
                # Check if we should stop training
                if no_improve >= patience:
                    print(f"Early stopping triggered after {epoch+1} epochs")
                    break
            
            # ========================================================
            # MONITORING: EVALUATE ON TEST SAMPLE
            # ========================================================
            
            with torch.no_grad():  # Disable gradient computation for evaluation
                model.eval()  # Set model to evaluation mode
                
                # Sample random subset of valid pixels for monitoring
                sample_indices = torch.randperm(len(valid_pixels))[:min(5000, len(valid_pixels))]
                sample_data = torch.FloatTensor(valid_pixels[sample_indices.cpu().numpy()]).to(device)
                
                # Get latent representation of sample
                _, test_latent = model(sample_data)
                latent_history.append(test_latent.cpu().numpy())
                
                # Print epoch summary
                print(f"Epoch {epoch+1}/50 | Loss: {avg_loss:.6f} | Time: {time.time()-epoch_start:.2f}s")
        
        # ============================================================
        # STAGE 10: GENERATE LATENT FEATURES FOR ALL PIXELS
        # ============================================================
        
        print("\n[4/7] Generating latent features...")
        
        with torch.no_grad():  # No gradients needed for inference
            model.eval()  # Set to evaluation mode
            
            # Initialize array for latent features (including NoData)
            # Use NaN for NoData pixels
            full_latent = torch.full((h*w, 10), float('nan'), device=device)
            
            # Process image in batches to manage memory usage
            batch_size = 4096
            for i in range(0, len(tensor_data), batch_size):
                # Get batch
                batch = tensor_data[i:i+batch_size]
                
                # Generate latent representation
                _, latent = model(batch)
                
                # Store in full array
                full_latent[i:i+batch_size] = latent
            
            # Move to CPU and convert to numpy array
            latent_features = full_latent.cpu().numpy()
        
        # Create validity mask for latent space (same as input mask)
        latent_mask = mask.copy()
        
        # ============================================================
        # STAGE 11: SAVE LATENT SPACE TO GEOTIFF
        # ============================================================
        
        # Construct output path
        latent_output_path = f"D:/SUS/DCP/lc_1/outputs/{year}_latent{k}.tif"
        
        # Replace NaNs with -9999 for GeoTIFF compatibility
        latent_to_save = np.nan_to_num(latent_features, nan=-9999)
        
        # Save as 10-band GeoTIFF (one band per latent dimension)
        with rasterio.open(latent_output_path, 'w', driver='GTiff', 
                          height=h, width=w, count=10, dtype=np.float32, 
                          crs=meta['crs'], transform=meta['transform'], 
                          nodata=-9999) as dst:
            # Reshape from (h*w, 10) to (10, h, w) and write
            dst.write(latent_to_save.T.reshape(10, h, w))
        
        print(f"Saved latent space to {latent_output_path}")

        # ============================================================
        # STAGE 12: EXTRACT VALID LATENT FEATURES FOR CLUSTERING
        # ============================================================
        
        # Extract only valid pixels for clustering
        # NoData pixels won't participate in clustering
        valid_latent = latent_features[latent_mask]
        
        # ============================================================
        # STAGE 13: K-MEANS CLUSTERING
        # ============================================================
        
        print(f"\n[5/7] Running K-Means clustering (k={k})...")
        
        # Initialize K-Means with smart initialization
        # k-means++ initialization provides better starting centroids
        kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        
        # Fit K-Means and predict cluster labels (only for valid pixels)
        kmeans_labels_valid = kmeans.fit_predict(valid_latent)
        
        # Get cluster centroids for later alignment
        kmeans_centers = kmeans.cluster_centers_
        
        # Create full classification array with NoData marker (255)
        full_kmeans = np.full((h*w), 255, dtype=np.uint8)
        full_kmeans[latent_mask] = kmeans_labels_valid
        
        # Evaluate clustering quality
        kmeans_metrics = evaluate_clustering(valid_latent, kmeans_labels_valid, "KNN")

        # Set K-Means as reference for aligning other methods
        reference_labels = kmeans_labels_valid
        reference_centers = kmeans_centers
        
        # ============================================================
        # STAGE 14: SAVE K-MEANS OUTPUTS
        # ============================================================
        
        # Define output paths
        knn_output_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_knn{k}.tif"
        knn_singleband_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_knn{k}_band1.tif"
        
        # Save multi-band version (7 bands, all identical)
        save_classification_output(knn_output_path, full_kmeans, meta, h, w, band_count=7)
        
        # Save single-band version
        save_single_band_output(knn_singleband_path, full_kmeans, meta, h, w)
        
        # ============================================================
        # STAGE 15: K-MEANS PIXEL STATISTICS
        # ============================================================
        
        # Count pixels per class
        knn_stats = count_pixels(full_kmeans, k)
        
        # Print to console
        print_pixel_stats(knn_stats, k, "K-Means Classification")
        
        # Append to report file
        save_pixel_stats_to_file(knn_stats, k, report_path, "K-Means Classification")

        # ============================================================
        # STAGE 16: GMM CLUSTERING
        # ============================================================
        
        print(f"\n[6/7] Running GMM clustering (k={k})...")
        
        # Initialize Gaussian Mixture Model
        # Full covariance allows ellipsoidal clusters (more flexible than K-Means)
        gmm = GaussianMixture(n_components=k, covariance_type='full', 
                             random_state=42, n_init=3)
        
        # Fit GMM and predict cluster labels (only for valid pixels)
        gmm_labels_valid = gmm.fit_predict(valid_latent)
        
        # Evaluate clustering quality
        gmm_metrics = evaluate_clustering(valid_latent, gmm_labels_valid, "GMM")
        
        # Get GMM centroids (means)
        gmm_centers = gmm.means_
        
        # Create full GMM classification array
        full_gmm = np.full((h*w), 255, dtype=np.uint8)
        full_gmm[latent_mask] = gmm_labels_valid
       
        # ============================================================
        # STAGE 17: ALIGN GMM LABELS TO K-MEANS REFERENCE
        # ============================================================
        
        # Realign GMM cluster labels to match K-Means
        # This ensures cluster 0 in GMM represents the same land cover as cluster 0 in K-Means
        gmm_labels_valid = align_cluster_labels(
            gmm_labels_valid,      # Labels to align
            reference_labels,       # Reference labels (K-Means)
            reference_centers,      # Reference centroids (K-Means)
            gmm_centers,           # GMM centroids
            k                      # Number of clusters
        )

        # ============================================================
        # STAGE 18: SAVE GMM OUTPUTS
        # ============================================================
        
        # Define output paths
        gmm_output_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_gmm{k}.tif"
        gmm_singleband_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_gmm{k}_band1.tif"
        
        # Save multi-band version
        save_classification_output(gmm_output_path, full_gmm, meta, h, w, band_count=7)
        
        # Save single-band version
        save_single_band_output(gmm_singleband_path, full_gmm, meta, h, w)
        
        # ============================================================
        # STAGE 19: GMM PIXEL STATISTICS
        # ============================================================
        
        # Count pixels per class
        gmm_stats = count_pixels(full_gmm, k)
        
        # Print to console
        print_pixel_stats(gmm_stats, k, "GMM Classification")
        
        # Append to report file
        save_pixel_stats_to_file(gmm_stats, k, report_path, "GMM Classification")

        # ============================================================
        # STAGE 20: HYBRID K-MEANS + GMM CLUSTERING
        # ============================================================
        
        print(f"\n[7/7] Running sequential K-Means + GMM clustering (k={k})...")
        
        # Initialize GMM with K-Means centroids as starting means
        # This hybrid approach combines K-Means' speed with GMM's flexibility
        gmm_hybrid = GaussianMixture(
            n_components=k,
            covariance_type='full',
            means_init=kmeans.cluster_centers_,  # Use K-Means results as initialization
            random_state=42,
            n_init=1  # Only 1 initialization since we provide good starting means
        )
        
        # Fit hybrid GMM and predict labels
        hybrid_labels_valid = gmm_hybrid.fit_predict(valid_latent)
        
        # Evaluate clustering quality
        hybrid_metrics = evaluate_clustering(valid_latent, hybrid_labels_valid, "Hybrid")
        
        # Get hybrid centroids
        hybrid_centers = gmm_hybrid.means_
        
        # ============================================================
        # STAGE 21: ALIGN HYBRID LABELS TO K-MEANS REFERENCE
        # ============================================================
        
        # Realign hybrid cluster labels to match K-Means
        hybrid_labels_valid = align_cluster_labels(
            hybrid_labels_valid,   # Labels to align
            reference_labels,       # Reference labels (K-Means)
            reference_centers,      # Reference centroids (K-Means)
            hybrid_centers,        # Hybrid centroids
            k                      # Number of clusters
        )
        
        # Create full hybrid classification array
        full_hybrid = np.full((h*w), 255, dtype=np.uint8)
        full_hybrid[latent_mask] = hybrid_labels_valid
        
        # ============================================================
        # STAGE 22: SAVE HYBRID OUTPUTS
        # ============================================================
        
        # Define output paths
        hybrid_output_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_knn-gmm{k}.tif"
        hybrid_singleband_path = f"D:/SUS/DCP/lc_1/outputs/{year}_rae_knn-gmm{k}_band1.tif"
        
        # Save multi-band version
        save_classification_output(hybrid_output_path, full_hybrid, meta, h, w, band_count=7)
        
        # Save single-band version
        save_single_band_output(hybrid_singleband_path, full_hybrid, meta, h, w)
        
        # ============================================================
        # STAGE 23: HYBRID PIXEL STATISTICS
        # ============================================================
        
        # Count pixels per class
        hybrid_stats = count_pixels(full_hybrid, k)
        
        # Print to console
        print_pixel_stats(hybrid_stats, k, "Hybrid Classification")
        
        # Append to report file
        save_pixel_stats_to_file(hybrid_stats, k, report_path, "Hybrid Classification")

        # ============================================================
        # STAGE 24: GENERATE LATENT SPACE VISUALIZATIONS
        # ============================================================
        
        print("\nGenerating visualizations...")
        
        # Create scatter plots for each clustering method
        plot_latent_space(valid_latent, kmeans_labels_valid, "KMeans")
        plot_latent_space(valid_latent, gmm_labels_valid, "GMM")
        plot_latent_space(valid_latent, hybrid_labels_valid, "Hybrid")

        # ============================================================
        # STAGE 25: FINAL REPORT - SPATIAL VALIDATION
        # ============================================================
        
        print("\n=== Final Report ===")
        print(f"\nTotal processing time: {time.time() - total_start:.2f} seconds")
        
        # Define expected shapes for validation
        expected_class_shape = (h, w, 7)  # Multi-band classification outputs
        expected_singleband_shape = (h, w, 1)  # Single-band outputs
        expected_latent_shape = (h, w, 10)  # Latent space output
        
        print("\nVerifying output geometries:")
        try:
            # Verify all multi-band classification outputs
            for method, path in [(f'KNN (k={k})', knn_output_path),
                                (f'GMM (k={k})', gmm_output_path),
                                (f'Hybrid (k={k})', hybrid_output_path)]:
                shape = verify_spatial_geometry(path, expected_class_shape)
                print(f"- {method} (7-band) geometry valid: {shape}")
            
            # Verify all single-band outputs
            for method, path in [(f'KNN (k={k})', knn_singleband_path),
                                (f'GMM (k={k})', gmm_singleband_path),
                                (f'Hybrid (k={k})', hybrid_singleband_path)]:
                shape = verify_spatial_geometry(path, expected_singleband_shape)
                print(f"- {method} (1-band) geometry valid: {shape}")
            
            # Verify latent space output
            latent_shape = verify_spatial_geometry(latent_output_path, expected_latent_shape)
            print(f"- Latent space geometry valid: {latent_shape}")
            
            print("\n=== Spatial Geometry Validation Successful ===")
        except ValueError as e:
            print(f"\nERROR: {str(e)}")
            raise
        
        # ============================================================
        # STAGE 26: PERFORMANCE COMPARISON
        # ============================================================
        
        print("\n=== Clustering Performance Summary ===")
        print("\nBest performing method by metric:")
        
        # Collect all metrics
        metrics = [kmeans_metrics, gmm_metrics, hybrid_metrics]
        
        # Find best method for each metric
        best_silhouette = max(metrics, key=lambda x: x['silhouette'])
        print(f"- Silhouette Score: {best_silhouette['method']} ({best_silhouette['silhouette']:.4f})")
        
        best_calinski = max(metrics, key=lambda x: x['calinski'])
        print(f"- Calinski-Harabasz: {best_calinski['method']} ({best_calinski['calinski']:.2f})")
        
        best_davies = min(metrics, key=lambda x: x['davies'])
        print(f"- Davies-Bouldin: {best_davies['method']} ({best_davies['davies']:.4f})")
        
        # ============================================================
        # STAGE 27: LIST ALL OUTPUT FILES
        # ============================================================
        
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
        # ============================================================
        # ERROR HANDLING
        # ============================================================
        
        print(f"\n!!! ERROR OCCURRED: {str(e)} !!!")
        import traceback
        traceback.print_exc()  # Print full error traceback
        
    finally:
        # ============================================================
        # CLEANUP - RESTORE STDOUT AND CLOSE LOG FILE
        # ============================================================
        
        sys.stdout = original_stdout  # Restore original stdout
        log_file.close()  # Close log file
        print(f"\n=== Console log saved to {log_path} ===")

# ==============================================================================
# SCRIPT ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    # Run the main processing pipeline
    generate_labels()
    
    
    
# ==============================================================================    
# Pseudocode: Robust Autoencoder with Hybrid Clustering for Land Cover Classification
# ==============================================================================

'''
# Algorithm 1: Main Classification Pipeline

ALGORITHM: Land Cover Classification using Robust Autoencoder and Hybrid Clustering
INPUT: Satellite imagery I with dimensions (H × W × B), cluster count k, NoData value n
OUTPUT: Classification maps C_kmeans, C_gmm, C_hybrid, latent space L

1: INITIALIZATION
2:   device ← SELECT_DEVICE(GPU, CPU)
3:   D ← EMPTY_DATASET
4:   
5: // ==================== DATA PREPROCESSING ====================
6: LOAD AND PREPROCESS:
7:   I ← READ_GEOTIFF(input_path)                    // Load satellite image
8:   meta ← EXTRACT_METADATA(I)                      // Store spatial reference
9:   P ← RESHAPE(I, H×W, B)                          // Flatten to pixels
10:  M ← CREATE_MASK(P, n)                           // Valid pixel mask
11:  P_valid ← P[M == TRUE]                          // Extract valid pixels
12:  
13: NORMALIZE:
14:  FOR each band b in B DO
15:    P_valid[:, b] ← (P_valid[:, b] - min(P_valid[:, b])) / 
16:                     (max(P_valid[:, b]) - min(P_valid[:, b]) + ε)
17:  END FOR
18:  
19:  P_normalized ← INITIALIZE_ARRAY(H×W, B, NaN)    // Full array with NaNs
20:  P_normalized[M] ← P_valid                       // Insert normalized valid pixels
21:  D ← CREATE_DATALOADER(P_valid, batch_size=1024, shuffle=TRUE)
22:
23: // ==================== AUTOENCODER TRAINING ====================
24: TRAIN AUTOENCODER:
25:  model ← INITIALIZE_AUTOENCODER(input_dim=B, latent_dim=10)
26:  optimizer ← ADAM(lr=0.001, weight_decay=1e-5)
27:  scheduler ← REDUCE_LR_ON_PLATEAU(patience=3, factor=0.5)
28:  best_loss ← ∞
29:  patience_counter ← 0
30:  max_patience ← 5
31:  
32:  FOR epoch = 1 to 50 DO
33:    total_loss ← 0
34:    
35:    FOR each batch X in D DO
36:      optimizer.ZERO_GRAD()
37:      X_recon, Z ← model.FORWARD(X)              // Get reconstruction and latent
38:      loss ← COMPUTE_LOSS(X_recon, X, Z)         // Multi-component loss
39:      loss.BACKWARD()                             // Compute gradients
40:      optimizer.STEP()                            // Update weights
41:      total_loss ← total_loss + loss
42:    END FOR
43:    
44:    avg_loss ← total_loss / |D|
45:    scheduler.STEP(avg_loss)
46:    
47:    // Early stopping check
48:    IF avg_loss < best_loss THEN
49:      best_loss ← avg_loss
50:      SAVE_MODEL(model)
51:      patience_counter ← 0
52:    ELSE
53:      patience_counter ← patience_counter + 1
54:      IF patience_counter ≥ max_patience THEN
55:        BREAK                                     // Early stopping triggered
56:      END IF
57:    END IF
58:  END FOR
59:  
60:  LOAD_BEST_MODEL(model)                          // Restore best weights
61:
62: // ==================== FEATURE EXTRACTION ====================
63: EXTRACT LATENT FEATURES:
64:  model.EVAL()                                    // Set to evaluation mode
65:  L_full ← INITIALIZE_ARRAY(H×W, 10, NaN)        // Initialize with NaNs
66:  
67:  FOR i = 0 to H×W in batches of 4096 DO
68:    X_batch ← P_normalized[i : i+4096]
69:    _, Z_batch ← model.FORWARD(X_batch)          // Extract latent features
70:    L_full[i : i+4096] ← Z_batch
71:  END FOR
72:  
73:  L_valid ← L_full[M == TRUE]                    // Extract valid latent features
74:  SAVE_GEOTIFF(L_full, latent_output_path, meta)
75:
76: // ==================== CLUSTERING ====================
77: K-MEANS CLUSTERING:
78:  kmeans ← KMEANS(n_clusters=k, init='k-means++')
79:  labels_kmeans ← kmeans.FIT_PREDICT(L_valid)
80:  centers_kmeans ← kmeans.CLUSTER_CENTERS
81:  
82:  C_kmeans ← INITIALIZE_ARRAY(H×W, 255)          // Initialize with NoData
83:  C_kmeans[M] ← labels_kmeans                    // Assign labels to valid pixels
84:  metrics_kmeans ← EVALUATE_CLUSTERING(L_valid, labels_kmeans)
85:  SAVE_CLASSIFICATION(C_kmeans, output_path_kmeans, meta)
86:
87: GMM CLUSTERING:
88:  gmm ← GMM(n_components=k, covariance_type='full')
89:  labels_gmm ← gmm.FIT_PREDICT(L_valid)
90:  centers_gmm ← gmm.MEANS
91:  
92:  // Align GMM labels to K-Means reference
93:  labels_gmm ← ALIGN_LABELS(labels_gmm, labels_kmeans, 
94:                             centers_kmeans, centers_gmm, k)
95:  
96:  C_gmm ← INITIALIZE_ARRAY(H×W, 255)
97:  C_gmm[M] ← labels_gmm
98:  metrics_gmm ← EVALUATE_CLUSTERING(L_valid, labels_gmm)
99:  SAVE_CLASSIFICATION(C_gmm, output_path_gmm, meta)
100:
101: HYBRID K-MEANS + GMM CLUSTERING:
102:  gmm_hybrid ← GMM(n_components=k, means_init=centers_kmeans)
103:  labels_hybrid ← gmm_hybrid.FIT_PREDICT(L_valid)
104:  centers_hybrid ← gmm_hybrid.MEANS
105:  
106:  // Align hybrid labels to K-Means reference
107:  labels_hybrid ← ALIGN_LABELS(labels_hybrid, labels_kmeans,
108:                                centers_kmeans, centers_hybrid, k)
109:  
110:  C_hybrid ← INITIALIZE_ARRAY(H×W, 255)
111:  C_hybrid[M] ← labels_hybrid
112:  metrics_hybrid ← EVALUATE_CLUSTERING(L_valid, labels_hybrid)
113:  SAVE_CLASSIFICATION(C_hybrid, output_path_hybrid, meta)
114:
115: // ==================== VALIDATION & REPORTING ====================
116: SPATIAL VALIDATION:
117:  VERIFY_GEOMETRY(C_kmeans, expected_shape=(H, W, 7))
118:  VERIFY_GEOMETRY(C_gmm, expected_shape=(H, W, 7))
119:  VERIFY_GEOMETRY(C_hybrid, expected_shape=(H, W, 7))
120:  VERIFY_GEOMETRY(L_full, expected_shape=(H, W, 10))
121:
122: GENERATE VISUALIZATIONS:
123:  PLOT_LATENT_SPACE(L_valid, labels_kmeans, "K-Means")
124:  PLOT_LATENT_SPACE(L_valid, labels_gmm, "GMM")
125:  PLOT_LATENT_SPACE(L_valid, labels_hybrid, "Hybrid")
126:
127: COMPUTE STATISTICS:
128:  stats_kmeans ← COUNT_PIXELS(C_kmeans, k)
129:  stats_gmm ← COUNT_PIXELS(C_gmm, k)
130:  stats_hybrid ← COUNT_PIXELS(C_hybrid, k)
131:  GENERATE_REPORT(stats_kmeans, stats_gmm, stats_hybrid)
132:
133: RETURN C_kmeans, C_gmm, C_hybrid, L_full, metrics_kmeans, metrics_gmm, metrics_hybrid
```

---

## Algorithm 2: Robust Autoencoder Architecture

```
FUNCTION: AUTOENCODER_FORWARD(X)
INPUT: X ∈ ℝ^(N×B) - Input pixels with B spectral bands
OUTPUT: X_recon ∈ ℝ^(N×B) - Reconstructed pixels, Z ∈ ℝ^(N×10) - Latent features

// ==================== ENCODER ====================
1: H1 ← LINEAR(X, B → 128)
2: H1 ← BATCH_NORM(H1)
3: H1 ← LEAKY_RELU(H1, α=0.2)
4: H1 ← DROPOUT(H1, p=0.3)

5: H2 ← LINEAR(H1, 128 → 64)
6: H2 ← BATCH_NORM(H2)
7: H2 ← LEAKY_RELU(H2, α=0.2)

8: Z ← LINEAR(H2, 64 → 10)                         // Latent representation

// ==================== DECODER ====================
9: H3 ← LINEAR(Z, 10 → 64)
10: H3 ← BATCH_NORM(H3)
11: H3 ← LEAKY_RELU(H3, α=0.2)
12: H3 ← DROPOUT(H3, p=0.3)

13: H4 ← LINEAR(H3, 64 → 128)
14: H4 ← BATCH_NORM(H4)
15: H4 ← LEAKY_RELU(H4, α=0.2)

16: X_recon ← LINEAR(H4, 128 → B)                  // Reconstruction

17: RETURN X_recon, Z
```

---

## Algorithm 3: Multi-Component Loss Function

```
FUNCTION: COMPUTE_LOSS(X_recon, X, Z)
INPUT: X_recon - Reconstructed pixels, X - Original pixels, Z - Latent features
OUTPUT: total_loss - Combined loss value

1: // Mean Squared Error for overall reconstruction
2: L_mse ← (1/N) ∑ᵢ₌₁ᴺ ||X_recon[i] - X[i]||²

3: // L1 loss for spectral bands (RGB channels)
4: L_spectral ← (1/N) ∑ᵢ₌₁ᴺ ||X_recon[i, 0:3] - X[i, 0:3]||₁

5: // L2 regularization on latent space
6: L_latent_L2 ← (1/N) ∑ᵢ₌₁ᴺ ||Z[i]||₂

7: // L1 regularization for sparsity
8: L_latent_L1 ← (1/N) ∑ᵢ₌₁ᴺ ||Z[i]||₁

9: // Weighted combination
10: total_loss ← L_mse + 0.5·L_spectral + 0.01·L_latent_L2 + 0.005·L_latent_L1

11: RETURN total_loss
```

---

## Algorithm 4: Cluster Label Alignment

```
FUNCTION: ALIGN_LABELS(labels_method, labels_ref, centers_ref, centers_method, k)
INPUT: labels_method - Labels to align, labels_ref - Reference labels,
       centers_ref - Reference centroids, centers_method - Method centroids, k - Number of clusters
OUTPUT: labels_aligned - Re-labeled cluster assignments

1: // Compute pairwise distance matrix
2: D ← DISTANCE_MATRIX(centers_ref, centers_method)  // k×k matrix

3: // Initialize mapping structures
4: mapping ← EMPTY_DICTIONARY
5: used_clusters ← EMPTY_SET

6: // Sort distances to find optimal mapping
7: sorted_pairs ← ARGSORT_2D(D)                     // Sort all k² distances

8: // Greedy assignment: closest pairs first
9: FOR each (i_ref, i_method) in sorted_pairs DO
10:   IF i_ref ∉ mapping AND i_method ∉ used_clusters THEN
11:     mapping[i_ref] ← i_method                   // Map reference to method cluster
12:     used_clusters ← used_clusters ∪ {i_method}
13:     IF |mapping| = k THEN
14:       BREAK                                      // All clusters mapped
15:     END IF
16:   END IF
17: END FOR

18: // Create reverse mapping: method → reference
19: reverse_mapping ← INVERT_DICTIONARY(mapping)

20: // Apply mapping to labels
21: labels_aligned ← INITIALIZE_ARRAY(|labels_method|, 0)
22: FOR each cluster_id in range(k) DO
23:   mask ← (labels_method == cluster_id)
24:   labels_aligned[mask] ← reverse_mapping[cluster_id]
25: END FOR

26: RETURN labels_aligned
```

---

## Algorithm 5: Clustering Quality Evaluation

```
FUNCTION: EVALUATE_CLUSTERING(L_valid, labels)
INPUT: L_valid ∈ ℝ^(N×10) - Valid latent features, labels ∈ ℤ^N - Cluster assignments
OUTPUT: metrics - Dictionary of quality metrics

1: // Sample for computational efficiency
2: sample_size ← min(5000, N)
3: indices ← RANDOM_SAMPLE(N, sample_size)
4: L_sample ← L_valid[indices]
5: labels_sample ← labels[indices]

6: // Silhouette Score: measures separation quality [-1, 1]
7: silhouette ← (1/sample_size) ∑ᵢ (b[i] - a[i]) / max(a[i], b[i])
8:   WHERE a[i] = avg distance to same cluster
9:         b[i] = avg distance to nearest different cluster

10: // Calinski-Harabasz Index: ratio of between-cluster to within-cluster variance
11: SS_between ← ∑ₖ nₖ · ||μₖ - μ||²                // Between-cluster variance
12: SS_within ← ∑ₖ ∑ᵢ∈Cₖ ||xᵢ - μₖ||²              // Within-cluster variance
13: calinski ← (SS_between / SS_within) · ((N - k) / (k - 1))

14: // Davies-Bouldin Index: average similarity between clusters
15: davies ← (1/k) ∑ᵢ₌₁ᵏ max_{j≠i} ((σᵢ + σⱼ) / d(μᵢ, μⱼ))
16:   WHERE σᵢ = avg distance of points to cluster center
17:         d(μᵢ, μⱼ) = distance between cluster centers

18: metrics ← {
19:   'silhouette': silhouette,              // Higher is better
20:   'calinski': calinski,                  // Higher is better
21:   'davies': davies                       // Lower is better
22: }

23: RETURN metrics
```

---

## Algorithm 6: Pixel Statistics and Reporting

```
FUNCTION: COUNT_PIXELS(C, k)
INPUT: C ∈ ℤ^(H×W) - Classification map, k - Number of classes
OUTPUT: stats - Pixel count statistics

1: total ← H × W
2: stats ← EMPTY_DICTIONARY

3: // Count pixels for each class
4: FOR class_id = 0 to k-1 DO
5:   count ← COUNT(C == class_id)
6:   stats[class_id] ← {
7:     'count': count,
8:     'percent': (count / total) × 100
9:   }
10: END FOR

11: // Count NoData pixels (value = 255)
12: nodata_count ← COUNT(C == 255)
13: stats[255] ← {
14:   'count': nodata_count,
15:   'percent': (nodata_count / total) × 100
16: }

17: RETURN stats
```

---

## Complexity Analysis

### Time Complexity:
- **Data Loading & Preprocessing**: O(H×W×B)
- **Autoencoder Training**: O(E × N × B) where E = number of epochs, N = number of valid pixels
- **Feature Extraction**: O(H×W×B)
- **K-Means Clustering**: O(I × k × N × D) where I = iterations, D = latent dimension (10)
- **GMM Clustering**: O(I × k × N × D²)
- **Label Alignment**: O(k² log k²)
- **Overall**: O(E × N × B + I × k × N × D²)

### Space Complexity:
- **Input Image**: O(H×W×B)
- **Latent Features**: O(H×W×D)
- **Model Parameters**: O(B×128 + 128×64 + 64×10) ≈ O(B×128)
- **Clustering**: O(N×D + k×D)
- **Overall**: O(H×W×(B+D) + N×D)

---

## Notation Table

| Symbol | Description | Typical Value |
|--------|-------------|---------------|
| H | Image height (pixels) | 1000-5000 |
| W | Image width (pixels) | 1000-5000 |
| B | Number of spectral bands | 7 |
| N | Number of valid pixels | H×W - NoData |
| k | Number of clusters | 5 |
| D | Latent dimension | 10 |
| E | Training epochs | ≤50 (with early stopping) |
| I | Clustering iterations | Variable |
| ε | Small constant for numerical stability | 1e-8 |
| α | LeakyReLU negative slope | 0.2 |
| p | Dropout probability | 0.3 |
| n | NoData marker value | 255 |

---

## Key Innovations

1. **Multi-Component Loss**: Combines reconstruction (MSE), spectral preservation (L1), and regularization (L2+L1)
2. **NoData Handling**: Properly masks invalid pixels throughout the pipeline
3. **Label Alignment**: Ensures consistent cluster semantics across methods via centroid distance mapping
4. **Hybrid Clustering**: Leverages K-Means initialization for improved GMM convergence
5. **Early Stopping**: Prevents overfitting with patience-based termination
6. **Batch Processing**: Memory-efficient handling of large satellite images
'''
