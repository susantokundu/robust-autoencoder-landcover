# -*- coding: utf-8 -*-
"""
v01 1993_image, 1993_ae_knn-gmm6 as labelled data > dec
v00 1993 spectral transformer + Deep embedded clustering (DEC)
v02
    1. Adding image shape validation before training.
    2. Improving shape checking and debug print statements.
    3. Making sure coords slicing matches the actual batch size during training.
    4. DataLoader prefetch/persistence	~20%
    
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
# 2. Data Loader
# --------------------------
# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# def load_landsat_data(image_path, label_path):
def load_landsat_data(image_path):
    with rasterio.open(image_path) as src:
        img = src.read()
        meta = src.meta
        h, w = img.shape[1], img.shape[2]
        pixels = img.transpose(1, 2, 0).reshape(-1, 7)

#    with rasterio.open(label_path) as src:
        labels = src.read(1).flatten()

    assert len(pixels) == len(labels), f"Image and label size mismatch: {pixels.shape} vs {labels.shape}"

    pixels = (pixels - pixels.min(0)) / (pixels.max(0) - pixels.min(0) + 1e-8)
    coords = np.indices((h, w)).reshape(2, -1).T

    dataset = torch.utils.data.TensorDataset(torch.FloatTensor(pixels), torch.LongTensor(labels))
 
    loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=4096 if device.type == 'cuda' else 1024,
    shuffle=True,
    pin_memory=(device.type == 'cuda'),
    num_workers=4,
    persistent_workers=True
    )

    return loader, coords, h, w, meta

# --------------------------
# 3. Spatial Regularizer
# --------------------------
class SpatialRegularizer:
    def __init__(self, sigma=1.5, device='cpu'):
        self.sigma = sigma
        self.device = device

    def __call__(self, features, coords):
        h = coords[:, 0].max().item() + 1
        w = coords[:, 1].max().item() + 1
        feat_dim = features.shape[1]
        grid = torch.zeros((h, w, feat_dim), device=self.device)

        try:
            grid[coords[:, 0], coords[:, 1]] = features.detach()
        except Exception as e:
            print(f"[!] Shape mismatch error in spatial regularizer: {features.shape=} vs {coords.shape=}")
            raise e

        smooth = torch.zeros_like(grid)
        for i in range(feat_dim):
            smooth[:, :, i] = torch.from_numpy(gaussian_filter(grid[:, :, i].cpu().numpy(), self.sigma))

        return smooth[coords[:, 0], coords[:, 1]].to(self.device)

# --------------------------
# 4. Training Function
# --------------------------
def train(model, loader, coords, epochs=1): # original = 10
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    reg = SpatialRegularizer(device=DEVICE)
    coords_tensor = torch.tensor(coords).to(DEVICE)

    for epoch in range(epochs):
        print(f"\n[Epoch {epoch+1}/{epochs}]")
        model.train()
        epoch_loss = 0
        t0 = time.time()

        for i, (x, _) in enumerate(tqdm(loader, desc="Training", unit="batch")):
            x = x.to(DEVICE)
            if x.shape[0] < 2:
                continue  # skip too-small batches

            out, features = model(x)
            batch_coords = coords_tensor[i * loader.batch_size: i * loader.batch_size + x.shape[0]]
            reg_features = reg(features, batch_coords)
            loss = criterion(out, x) + 0.1 * criterion(features, reg_features)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch {epoch+1} completed. Avg Loss: {epoch_loss/len(loader):.4f}, Time: {time.time() - t0:.2f}s")

# --------------------------
# 5. Save 7-Band Output
# --------------------------
def save_output_image(model, loader, h, w, meta, save_path):
    print("\n[Saving 7-band output image]")
    model.eval()
    output = np.zeros((h * w, 7), dtype=np.float32)

    with torch.no_grad():
        for i in tqdm(range(0, len(loader.dataset), 4096), desc="Generating Output"):
            x = loader.dataset.tensors[0][i:i+4096].to(DEVICE)
            out, _ = model(x)
            output[i:i+4096] = out.cpu().numpy()

    output = output.reshape(h, w, 7).transpose(2, 0, 1)
    with rasterio.open(save_path, 'w', driver='GTiff', height=h, width=w, count=7,
                       dtype='float32', crs=meta['crs'], transform=meta['transform']) as dst:
        dst.write(output)
    print(f"Saved: {save_path}")

# --------------------------
# 6. Apply DEC
# --------------------------
def apply_dec(model, loader, coords, h, w, meta, output_path):
    print("\n[Applying DEC for classification]")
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
    print(f"Saved DEC classification to: {output_path}")

# --------------------------
# 7. Main Function
# --------------------------
def main():
    start = time.time()
    INPUT_IMAGE_PATH = r"D:\SUS\DCP\lc_1\data\images\1993_rae_knn-gmm6_band1.tif"
#    LABEL_PATH = r"D:\SUS\DCP\lc_1\outputs\1993_rae_knn6.tif"
    OUTPUT_IMAGE_PATH = r"D:\SUS\DCP\lc_1\outputs\1993_rae_knn-gmm6_band1_7.tif"
    DEC_CLASS_PATH = r"D:\SUS\DCP\lc_1\outputs\1993_rae_knn-gmm6_band1_dec.tif"

    print("[Step 1] Loading Data")
#    loader, coords, h, w, meta = load_landsat_data(INPUT_IMAGE_PATH, LABEL_PATH)
    loader, coords, h, w, meta = load_landsat_data(INPUT_IMAGE_PATH)
    
    print("[Step 2] Initializing Model")
    model = SpectralTransformer().to(DEVICE)

    print("[Step 3] Training Spectral Transformer")
    train(model, loader, coords)

    print("[Step 4] Saving 7-Band Output")
    save_output_image(model, loader, h, w, meta, OUTPUT_IMAGE_PATH)

    print("[Step 5] Performing DEC Classification")
    apply_dec(model, loader, coords, h, w, meta, DEC_CLASS_PATH)


    print(f"\nTotal time: {time.time()-start:.2f} seconds")

if __name__ == "__main__":
    main()

