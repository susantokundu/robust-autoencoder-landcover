# -*- coding: utf-8 -*-
"""
Created on Tue May 27 10:39:48 2025

@author: Ami
"""

# robustae_spectraltx_pipeline.py
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.cluster import MiniBatchKMeans
import rasterio

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------
# Robust Autoencoder
# ----------------------
class RobustAutoencoder(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64, bottleneck_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        self.noise = None

    def forward(self, x):
        if self.noise is None or self.noise.shape != x.shape:
            self.noise = torch.zeros_like(x, requires_grad=True).to(x.device)
        z = self.encoder(x)
        recon = self.decoder(z) + self.noise
        return recon, z, self.noise

def robust_loss(x, recon_x, noise, alpha=0.1):
    recon_loss = F.mse_loss(recon_x, x)
    sparse_loss = alpha * torch.norm(noise, p=1)
    return recon_loss + sparse_loss

def train_robust_autoencoder(model, loader, epochs=5, lr=1e-3):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        total_loss = 0
        for x, _ in loader:
            x = x.to(DEVICE)
            recon, _, noise = model(x)
            loss = robust_loss(x, recon, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"[RobAE Epoch {epoch+1}/{epochs}] Loss: {total_loss / len(loader):.4f}")

# ----------------------
# Spectral Transformer
# ----------------------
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

# ----------------------
# Spatial Regularizer
# ----------------------
class SpatialRegularizer:
    def __init__(self, sigma=1.5, device='cpu'):
        self.sigma = sigma
        self.device = device

    def __call__(self, features, coords):
        h = coords[:, 0].max().item() + 1
        w = coords[:, 1].max().item() + 1
        feat_dim = features.shape[1]
        grid = torch.zeros((h, w, feat_dim), device=self.device)
        grid[coords[:, 0], coords[:, 1]] = features.detach()
        from scipy.ndimage import gaussian_filter
        smooth = torch.zeros_like(grid)
        for i in range(feat_dim):
            smooth[:, :, i] = torch.from_numpy(gaussian_filter(grid[:, :, i].cpu().numpy(), self.sigma))
        return smooth[coords[:, 0], coords[:, 1]].to(self.device)

# ----------------------
# Data Loader
# ----------------------
def load_landsat_data(image_path):
    with rasterio.open(image_path) as src:
        img = src.read()
        meta = src.meta
        h, w = img.shape[1], img.shape[2]
        pixels = img.transpose(1, 2, 0).reshape(-1, 7)
        labels = src.read(1).flatten()  # dummy labels for compatibility
    pixels = (pixels - pixels.min(0)) / (pixels.max(0) - pixels.min(0) + 1e-8)
    coords = np.indices((h, w)).reshape(2, -1).T
    dataset = torch.utils.data.TensorDataset(torch.FloatTensor(pixels), torch.LongTensor(labels))
    loader = torch.utils.data.DataLoader(dataset, batch_size=4096 if DEVICE.type == 'cuda' else 1024,
                                         shuffle=True, pin_memory=(DEVICE.type == 'cuda'),
                                         num_workers=4, persistent_workers=True)
    return loader, coords, h, w, meta

# ----------------------
# Spectral Transformer Training
# ----------------------
def train_spectral_transformer(model, loader, coords, epochs=5):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    reg = SpatialRegularizer(device=DEVICE)
    coords_tensor = torch.tensor(coords).to(DEVICE)

    for epoch in range(epochs):
        print(f"\n[SpectralTx Epoch {epoch+1}/{epochs}]")
        model.train()
        epoch_loss = 0
        for i, (x, _) in enumerate(tqdm(loader, desc="Training")):
            x = x.to(DEVICE)
            if x.shape[0] < 2: continue
            out, features = model(x)
            batch_coords = coords_tensor[i * loader.batch_size: i * loader.batch_size + x.shape[0]]
            reg_features = reg(features, batch_coords)
            loss = criterion(out, x) + 0.1 * criterion(features, reg_features)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Loss: {epoch_loss / len(loader):.4f}")

# ----------------------
# Save Output
# ----------------------
def save_output_image(model, loader, h, w, meta, save_path):
    print("\n[Saving SpectralTx Output]")
    model.eval()
    output = np.zeros((h * w, 7), dtype=np.float32)
    with torch.no_grad():
        for i in tqdm(range(0, len(loader.dataset), 4096)):
            x = loader.dataset.tensors[0][i:i+4096].to(DEVICE)
            out, _ = model(x)
            output[i:i+4096] = out.cpu().numpy()
    output = output.reshape(h, w, 7).transpose(2, 0, 1)
    with rasterio.open(save_path, 'w', driver='GTiff', height=h, width=w, count=7,
                       dtype='float32', crs=meta['crs'], transform=meta['transform']) as dst:
        dst.write(output)
    print(f"Saved: {save_path}")

# ----------------------
# DEC Clustering
# ----------------------
def apply_dec(model, loader, coords, h, w, meta, output_path):
    print("\n[Applying DEC]")
    model.eval()
    features = []
    with torch.no_grad():
        for x, _ in tqdm(loader, desc="Extracting Features"):
            _, feat = model(x.to(DEVICE))
            features.append(feat.cpu())
    features = torch.cat(features).numpy()
    km = MiniBatchKMeans(n_clusters=5, batch_size=4096, n_init=6).fit(features)
    preds = km.predict(features).reshape(h, w)
    with rasterio.open(output_path, 'w', driver='GTiff', height=h, width=w, count=1,
                       dtype='uint8', crs=meta['crs'], transform=meta['transform']) as dst:
        dst.write(preds.astype(np.uint8), 1)
    print(f"Saved DEC to: {output_path}")

# ----------------------
# Main Pipeline
# ----------------------
def main(rae_epochs=5, spectx_epochs=5):
    start = time.time()
    INPUT_PATH = r"D:\SUS\DCP\lc_1\data\images\1993_image.tif"
    OUTPUT_IMAGE_PATH = r"D:\SUS\DCP\lc_1\outputs\1993_robustae_spectx_7.tif"
    OUTPUT_DEC_PATH = r"D:\SUS\DCP\lc_1\outputs\1993_robustae_spectx_dec.tif"

    print("[1] Loading Data")
    loader, coords, h, w, meta = load_landsat_data(INPUT_PATH)

    print("[2] Training Robust Autoencoder")
    rae = RobustAutoencoder().to(DEVICE)
    train_robust_autoencoder(rae, loader, epochs=rae_epochs)

    print("[3] Training Spectral Transformer")
    model = SpectralTransformer().to(DEVICE)
    train_spectral_transformer(model, loader, coords, epochs=spectx_epochs)

    print("[4] Saving Output Image")
    save_output_image(model, loader, h, w, meta, OUTPUT_IMAGE_PATH)

    print("[5] Applying DEC")
    apply_dec(model, loader, coords, h, w, meta, OUTPUT_DEC_PATH)

    print(f"\nTotal time: {time.time()-start:.2f} seconds")

if __name__ == "__main__":
    # For Spyder compatibility, you can change epochs below
    main(rae_epochs=5, spectx_epochs=5)
