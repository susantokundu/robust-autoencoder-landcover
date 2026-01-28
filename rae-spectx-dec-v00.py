# -*- coding: utf-8 -*-
"""
Created on Tue May 27 09:39:04 2025

Pipeline: RAE -> Spectral Transformer -> DEC (on 1993 Landsat image)

v00 
    1. Load the 1993 image.
    2. Train and run the RAE.
    3. Save rae_out.tif Saves as 7-band reconstruction.
    4. Load RAE output and run Spectral Transformer + DEC.
    5. Save spectx_out.tif and DEC classification.

"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.cluster import MiniBatchKMeans
from scipy.ndimage import gaussian_filter
import rasterio

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------
# RAE MODEL (Simple Autoencoder)
# ------------------------------------
class RAE(nn.Module):
    def __init__(self, input_dim=7, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

# ------------------------------------
# SPECTRAL TRANSFORMER MODEL
# ------------------------------------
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
        embedded = self.embedding(x)
        transformed = self.transformer(embedded.unsqueeze(1)).squeeze(1)
        return self.output_head(transformed), transformed

# ------------------------------------
# DATA LOADING
# ------------------------------------
def load_image_data(image_path):
    with rasterio.open(image_path) as src:
        img = src.read()
        meta = src.meta
        h, w = img.shape[1], img.shape[2]
        pixels = img.transpose(1, 2, 0).reshape(-1, img.shape[0])
        coords = np.indices((h, w)).reshape(2, -1).T

    pixels = (pixels - pixels.min(0)) / (pixels.max(0) - pixels.min(0) + 1e-8)

    dataset = torch.utils.data.TensorDataset(torch.FloatTensor(pixels))
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=4096 if DEVICE.type == 'cuda' else 1024,
        shuffle=True,
        pin_memory=(DEVICE.type == 'cuda'),
        num_workers=4,
        persistent_workers=True
    )
    return loader, coords, h, w, meta

# ------------------------------------
# TRAINING
# ------------------------------------
def train_autoencoder(model, loader, epochs=1): # changed from 5
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in tqdm(loader, desc=f"[RAE Training Epoch {epoch+1}]"):
            x = batch[0].to(DEVICE)
            out, _ = model(x)
            loss = criterion(out, x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"RAE Epoch {epoch+1}: Loss={total_loss / len(loader):.4f}")

def train_spectraltx(model, loader, coords, epochs=1):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    coords_tensor = torch.tensor(coords).to(DEVICE)

    for epoch in range(epochs):
        print(f"[SpectralTx Epoch {epoch+1}]")
        model.train()
        total_loss = 0
        for i, batch in enumerate(tqdm(loader, desc="SpectralTx Training")):
            x = batch[0].to(DEVICE)
            if x.shape[0] < 2:
                continue
            out, features = model(x)
            batch_coords = coords_tensor[i * loader.batch_size: i * loader.batch_size + x.shape[0]]

            reg_features = spatial_regularize(features, batch_coords, coords_tensor.max(0)[0] + 1)
            loss = criterion(out, x) + 0.1 * criterion(features, reg_features)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"SpectralTx Loss: {total_loss / len(loader):.4f}")

# ------------------------------------
# SPATIAL REGULARIZER
# ------------------------------------
def spatial_regularize(features, coords, size_hw, sigma=1.5):
    h, w = size_hw[0].item(), size_hw[1].item()
    feat_dim = features.shape[1]
    grid = torch.zeros((h, w, feat_dim), device=DEVICE)
    grid[coords[:, 0], coords[:, 1]] = features.detach()
    smooth = torch.zeros_like(grid)
    for i in range(feat_dim):
        smooth[:, :, i] = torch.from_numpy(gaussian_filter(grid[:, :, i].cpu().numpy(), sigma))
    return smooth[coords[:, 0], coords[:, 1]].to(DEVICE)

# ------------------------------------
# OUTPUT SAVE
# ------------------------------------
def save_output_image(model, loader, h, w, meta, path):
    model.eval()
    output = np.zeros((h * w, 7), dtype=np.float32)
    with torch.no_grad():
        for i in tqdm(range(0, len(loader.dataset), 4096), desc="Generating Output"):
            x = loader.dataset.tensors[0][i:i+4096].to(DEVICE)
            out, _ = model(x)
            output[i:i+4096] = out.cpu().numpy()
    output = output.reshape(h, w, 7).transpose(2, 0, 1)
    with rasterio.open(path, 'w', driver='GTiff', height=h, width=w, count=7,
                       dtype='float32', crs=meta['crs'], transform=meta['transform']) as dst:
        dst.write(output)
    print(f"Saved: {path}")

# ------------------------------------
# DEC CLUSTERING
# ------------------------------------
def apply_dec(model, loader, coords, h, w, meta, path):
    print("[DEC] Extracting features...")
    model.eval()
    feats = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Extracting"):
            _, feat = model(batch[0].to(DEVICE))
            feats.append(feat.cpu())
    feats = torch.cat(feats).numpy()
    km = MiniBatchKMeans(n_clusters=5, batch_size=4096, n_init=6).fit(feats)
    pred = km.predict(feats).reshape(h, w)
    with rasterio.open(path, 'w', driver='GTiff', height=h, width=w, count=1,
                       dtype='uint8', crs=meta['crs'], transform=meta['transform']) as dst:
        dst.write(pred.astype(np.uint8), 1)
    print(f"Saved DEC classification to: {path}")

# ------------------------------------
# MAIN PIPELINE
# ------------------------------------
def main():
    '''

    '''
# ------------------- SPYDER EXECUTION -------------------
if __name__ == "__main__":
    # SET EPOCHS HERE
    RAE_EPOCHS = 5
    SPECTRAL_EPOCHS = 1

    base_path = r"D:\SUS\DCP\lc_1"
    raw_img = os.path.join(base_path, "data", "images", "1993_image.tif")
    rae_out = os.path.join(base_path, "outputs", "1993_rae_7.tif")
    spectx_out = os.path.join(base_path, "outputs", "1993_spectx_7.tif")
    dec_out = os.path.join(base_path, "outputs", "1993_spectx_dec.tif")

    print("[1] Loading Raw Image")
    loader, coords, h, w, meta = load_image_data(raw_img)

    print(f"[2] Training RAE for {RAE_EPOCHS} epochs")
    rae = RAE().to(DEVICE)
    train_autoencoder(rae, loader, epochs=RAE_EPOCHS)
    save_output_image(rae, loader, h, w, meta, rae_out)

    print("[3] Loading RAE Output")
    loader2, coords2, _, _, _ = load_image_data(rae_out)

    print(f"[4] Training Spectral Transformer for {SPECTRAL_EPOCHS} epochs")
    spectx = SpectralTransformer().to(DEVICE)
    train_spectraltx(spectx, loader2, coords2, epochs=SPECTRAL_EPOCHS)

    print("[5] Saving Spectral Transformer Output")
    save_output_image(spectx, loader2, h, w, meta, spectx_out)

    print("[6] Applying DEC")
    apply_dec(spectx, loader2, coords2, h, w, meta, dec_out)

    print("Pipeline completed.")
