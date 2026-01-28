# -*- coding: utf-8 -*-
"""
Created on Tue May 27 09:39:04 2025

Pipeline: RAE -> Spectral Transformer -> DEC (on 1993 Landsat image)

v01
    1. Change the epoch count for RobAE and Spectral Transformer in main() at 
        train_robae(..., epochs=3)
        train_spectral_transformer(..., epochs=3).
    2. Make sure all paths exist (image_path, out_dir).
    3. Script runs fully in Spyder and handles saving all outputs.

v00 
    1. Load the 1993 image.
    2. Train and run the RAE.
    3. Save rae_out.tif Saves as 7-band reconstruction.
    4. Load RAE output and run Spectral Transformer + DEC.
    5. Save spectx_out.tif and DEC classification.

"""
import os, time
import numpy as np
import torch
import torch.nn as nn
import rasterio
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 1. Robust Autoencoder (RobAE)
# -----------------------------
class RobustAutoencoder(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, bottleneck=7):  # changed bottleneck from 32
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        sparse_noise = x - recon
        return recon, z, sparse_noise

# -----------------------------
# 2. Spectral Transformer
# -----------------------------
class SpectralTransformer(nn.Module):
    def __init__(self, input_dim=7, embed_dim=128, num_heads=8, num_layers=3):
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.ReLU(),
            nn.LayerNorm(embed_dim)
        )
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads,
                                                   dim_feedforward=embed_dim * 2,
                                                   dropout=0.1, batch_first=True, activation='gelu')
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

# -----------------------------
# 3. Spatial Regularizer
# -----------------------------
class SpatialRegularizer:
    '''
    def __init__(self, sigma=1.5, h=None, w=None):
        self.sigma = sigma
        self.h = h
        self.w = w
    '''    
    def __init__(self, sigma=1.5, device='cpu'):
        self.sigma = sigma
        self.device = device

    '''
    def __call__(self, features, coords):
        if self.h is None or self.w is None:
            self.h = coords[:, 0].max().item() + 1
            self.w = coords[:, 1].max().item() + 1
    '''
    def __call__(self, features, coords):
        # features: [N, C]
        h, w = coords[:, 0].max().item() + 1, coords[:, 1].max().item() + 1
        C = features.shape[1]

    
        # Create empty grid
        grid = torch.zeros((h, w, C), device='cpu')  # force CPU for scipy
        
        # Fill grid with features at their coordinates
        grid[coords[:, 0], coords[:, 1]] = features.detach().cpu()
        
        # Apply gaussian filter to entire grid (3D array) at once
        smooth_np = gaussian_filter(grid.numpy(), sigma=(self.sigma, self.sigma, 0))
        
        # Convert back to tensor and select features at coords
        smooth = torch.from_numpy(smooth_np).to(self.device)
        return smooth[coords[:, 0], coords[:, 1]]

        '''       
        grid = torch.zeros((self.h, self.w, features.shape[1]))
        grid[coords[:, 0], coords[:, 1]] = features.detach()
        grid_np = grid.numpy()
        smooth_np = np.zeros_like(grid_np)
        for i in range(features.shape[1]):
            smooth_np[:, :, i] = gaussian_filter(grid_np[:, :, i], self.sigma)
        smooth = torch.from_numpy(smooth_np)
        return smooth[coords[:, 0], coords[:, 1]]
        
        Following 'for i' loop copies tensor data to CPU, converts to numpy, applies gaussian_filter, 
        then back to tensor — done inside every batch for every feature channel!
        This is very expensive and will slow training down heavily as batch progresses.
        
        for i in range(features.shape[1]):
            smooth[:, :, i] = torch.from_numpy(gaussian_filter(grid[:, :, i].cpu().numpy(), self.sigma))
        return smooth[coords[:, 0], coords[:, 1]].to(self.device)

        '''
# -----------------------------
# 4. Data Loader
# -----------------------------
def load_data(image_path):
    with rasterio.open(image_path) as src:
        img = src.read()
        meta = src.meta
    h, w = img.shape[1:]
    pixels = img.transpose(1, 2, 0).reshape(-1, 7)
    pixels = (pixels - pixels.min(0)) / (pixels.max(0) - pixels.min(0) + 1e-8)
    coords = np.indices((h, w)).reshape(2, -1).T
    dataset = TensorDataset(torch.FloatTensor(pixels))
    
    '''
    loader = DataLoader(dataset, batch_size=4096, shuffle=True,
                        pin_memory=True, num_workers=4, persistent_workers=True)
    '''
    loader = DataLoader(dataset, batch_size=4096, shuffle=True,
                    num_workers=4, persistent_workers=True)
    
    return loader, pixels, coords, h, w, meta

# -----------------------------
# 5. Training Functions
# -----------------------------
def train_robae(model, loader, epochs):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    for epoch in range(epochs):
        loss_sum = 0
        for batch_idx, (x,) in enumerate(tqdm(loader, desc=f"RobAE Epoch {epoch+1}")):
            x = x.to(DEVICE)
            recon, _, noise = model(x)
            
            loss = criterion(recon, x)  # fix here!
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            
            # Print every 100 batches
            if (batch_idx + 1) % 100 == 0:
                print(f"  Batch {batch_idx + 1}/{len(loader)}, Loss: {loss.item():.6f}")
                
        print(f"RobAE Epoch {epoch+1} Loss: {loss_sum/len(loader):.4f}")

def train_spectral_transformer(model, loader, coords, epochs):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    reg = SpatialRegularizer(device=DEVICE)
    coords_tensor = torch.tensor(coords).to(DEVICE)
    for epoch in range(epochs):
        total_loss = 0
        for i, (x,) in enumerate(tqdm(loader, desc=f"Spectx Epoch {epoch+1}")):
            x = x.to(DEVICE)
            out, feat = model(x)
            batch_coords = coords_tensor[i*loader.batch_size:i*loader.batch_size + x.shape[0]]
            reg_feat = reg(feat, batch_coords)
            loss = criterion(out, x) + 0.1 * criterion(feat, reg_feat)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Spectx Epoch {epoch+1} Loss: {total_loss/len(loader):.4f}")

# -----------------------------
# 6. Save Output Image
# -----------------------------
def save_output(array, h, w, meta, out_path):
    array = array.reshape(h, w, 7).transpose(2, 0, 1).astype(np.float32)
    with rasterio.open(out_path, 'w', driver='GTiff', height=h, width=w, count=7,
                       dtype='float32', crs=meta['crs'], transform=meta['transform']) as dst:
        dst.write(array)
    print(f"Saved: {out_path}")

# -----------------------------
# 7. DEC Clustering
# -----------------------------
def apply_dec(features, h, w, meta, save_path):
    km = MiniBatchKMeans(n_clusters=5, batch_size=4096, n_init=6).fit(features)
    preds = km.predict(features).reshape(h, w)
    with rasterio.open(save_path, 'w', driver='GTiff', height=h, width=w, count=1,
                       dtype='uint8', crs=meta['crs'], transform=meta['transform']) as dst:
        dst.write(preds.astype(np.uint8), 1)
    print(f"DEC saved: {save_path}")

# -----------------------------
# 8. Main Execution
# -----------------------------
def main():
    image_path = r"c:\SUS\DCP\lc_1\data\images\1993_image.tif"
    out_dir = r"c:\SUS\DCP\lc_1\outputs"

    loader, pixels, coords, h, w, meta = load_data(image_path)

    # -------- RobAE --------
    robae = RobustAutoencoder().to(DEVICE)
    train_robae(robae, loader, epochs=3) # original 3
    robae.eval()
    with torch.no_grad():
        recon, _, _ = robae(torch.FloatTensor(pixels).to(DEVICE))
        robae_out = recon.cpu().numpy()
    save_output(robae_out, h, w, meta, os.path.join(out_dir, "1993_robae_7.tif"))
    apply_dec(robae_out, h, w, meta, os.path.join(out_dir, "1993_robae_dec.tif"))

    # -------- Spectral Transformer --------
    spectx = SpectralTransformer().to(DEVICE)
    train_spectral_transformer(spectx, loader, coords, epochs=1) # original 3
    spectx.eval()
    with torch.no_grad():
        out, _ = spectx(torch.FloatTensor(pixels).to(DEVICE))
        spectx_out = out.cpu().numpy()
    save_output(spectx_out, h, w, meta, os.path.join(out_dir, "1993_spectx_7.tif"))
    apply_dec(spectx_out, h, w, meta, os.path.join(out_dir, "1993_spectx_dec.tif"))

    # -------- RobAE + Spectx --------
    with torch.no_grad():
        _, robae_feat, _ = robae(torch.FloatTensor(pixels).to(DEVICE))
        spectx_out2, _ = spectx(robae_feat)
    combo_out = spectx_out2.cpu().numpy()
    save_output(combo_out, h, w, meta, os.path.join(out_dir, "1993_robae_spectx_7.tif"))
    apply_dec(combo_out, h, w, meta, os.path.join(out_dir, "1993_robae_spectx_dec.tif"))

if __name__ == "__main__":
    main()
