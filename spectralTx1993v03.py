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

"""
# spectraltx_dec_1993v02.py
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from sklearn.cluster import MiniBatchKMeans
import rasterio

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
        batch_size=4096 if DEVICE.type == 'cuda' else 1024,  # Changed device to DEVICE
        shuffle=True,
        pin_memory=(DEVICE.type == 'cuda'),  # Changed device to DEVICE
        num_workers=4,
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
# 4. Updated Training Function
# --------------------------
def train(model, loader, coords, epochs=1):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    reg = SpatialRegularizer(device=DEVICE)
    coords_tensor = torch.tensor(coords).to(DEVICE)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        t0 = time.time()

        for i, (x,) in enumerate(tqdm(loader, desc="Training")):  # Note the comma for single-item tuple
            x = x.to(DEVICE)
            if x.shape[0] < 2:
                continue

            out, features = model(x)
            batch_coords = coords_tensor[i * loader.batch_size : (i + 1) * loader.batch_size]
            
            # Adjusted regularization weight
            reg_features = reg(features, batch_coords)
            loss = criterion(out, x) + 0.05 * criterion(features, reg_features)  # Reduced weight

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch {epoch+1} Loss: {epoch_loss/len(loader):.4f} | Time: {time.time()-t0:.2f}s")

# --------------------------
# 5. Updated DEC Implementation
# --------------------------
def apply_dec(model, loader, coords, h, w, meta, output_path, n_clusters=5):
    print("\n[Applying DEC for classification]")
    model.eval()
    features = []

    with torch.no_grad():
        for (x,) in tqdm(loader, desc="Extracting Features"):  # Note the comma
            _, feat = model(x.to(DEVICE))
            features.append(feat.cpu())

    features = torch.cat(features).numpy()
    
    # Feature standardization before clustering
    features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8)
    
    # Improved KMeans with better parameters
    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=4096,
        n_init=10,
        max_iter=300,
        compute_labels=True,
        random_state=42
    ).fit(features)
    
    preds = km.predict(features).reshape(h, w)

    with rasterio.open(output_path, 'w', 
                      driver='GTiff',
                      height=h,
                      width=w,
                      count=1,
                      dtype='uint8',
                      crs=meta['crs'],
                      transform=meta['transform']) as dst:
        dst.write(preds.astype(np.uint8), 1)
    print(f"Saved DEC classification to: {output_path}")
    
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

    try:
        with rasterio.open(save_path, 'w', **output_meta) as dst:
            dst.write(output)
        print(f"Successfully saved: {save_path}")
    except Exception as e:
        print(f"Error saving output image: {str(e)}")
        raise

# --------------------------
# 7. Updated Main Function
# --------------------------
def main():
    start = time.time()
    INPUT_IMAGE_PATH = r"D:\SUS\DCP\lc_1\data\images\1993_image.tif"
    OUTPUT_IMAGE_PATH = r"D:\SUS\DCP\lc_1\outputs\1993_spectx_7.tif"
    DEC_CLASS_PATH = r"D:\SUS\DCP\lc_1\outputs\1993_spectx_dec.tif"
    N_CLUSTERS = 6  # Configurable cluster count

    print("[Step 1] Loading Data")
    loader, coords, h, w, meta = load_landsat_data(INPUT_IMAGE_PATH)
    
    print("[Step 2] Initializing Model")
    model = SpectralTransformer().to(DEVICE)

    print("[Step 3] Training Spectral Transformer")
    train(model, loader, coords)

    print("[Step 4] Saving 7-Band Output")
    save_output_image(model, loader, h, w, meta, OUTPUT_IMAGE_PATH)

    print("[Step 5] Performing DEC Classification")
    apply_dec(model, loader, coords, h, w, meta, DEC_CLASS_PATH, n_clusters=N_CLUSTERS)

    print(f"\nTotal time: {time.time()-start:.2f} seconds")

if __name__ == "__main__":
    main()