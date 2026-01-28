# -*- coding: utf-8 -*-
"""
v00 1993 spectral transformer + Deep embedded clustering (DEC)

Handles nonlinear mixing, class imbalance, and spatial coherence
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import rasterio
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import DataLoader, TensorDataset, random_split
from scipy.ndimage import gaussian_filter
from time import time
from tqdm import tqdm, trange
import os

# --------------------------
# 1. Model Architecture
# --------------------------
class SpectralTransformer(nn.Module):
    def __init__(self, input_dim=7, embed_dim=128, num_heads=8, num_layers=3, n_clusters=5):
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.ReLU(),
            nn.LayerNorm(embed_dim)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim*2,
            dropout=0.1,
            batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, input_dim) 
            # nn.Linear(embed_dim, n_clusters)  # Output cluster probabilities
        )

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        embedded = self.embedding(x)
        transformed = self.transformer(embedded.unsqueeze(1)).squeeze(1)
        return self.output_head(transformed), transformed

# --------------------------
# 2. Data Handling
# --------------------------
def load_data(image_path, label_path, device):
    with rasterio.open(image_path) as src:
        img = src.read().astype(np.float32)
        meta = src.meta
        h, w = img.shape[1:]
        pixels = img.transpose(1, 2, 0).reshape(-1, 7)

    with rasterio.open(label_path) as src:
        labels = src.read(1).flatten().astype(np.int64)

    pixels = (pixels - pixels.min(0)) / (np.ptp(pixels, axis=0) + 1e-8)
    coords = torch.tensor(np.indices((h, w)).reshape(2, -1).T, device='cpu')

    dataset = TensorDataset(torch.tensor(pixels, dtype=torch.float32), torch.tensor(labels))
    loader = DataLoader(dataset, batch_size=4096 if device.type == 'cuda' else 1024,
                        shuffle=True, pin_memory=(device.type == 'cuda'), num_workers=4)
    return loader, coords, h, w, meta

# --------------------------
# 3. Spatial Regularization
# --------------------------
class SpatialRegularizer:
    def __init__(self, sigma=1.5, device='cpu'):
        self.sigma = sigma
        self.device = device

    def __call__(self, features, coords):
        with torch.no_grad():
            h, w = coords[:,0].max()+1, coords[:,1].max()+1
            feat_grid = torch.zeros((h, w, features.shape[1]), device=self.device)
            feat_grid[coords[:,0], coords[:,1]] = features.detach()
            smoothed = torch.zeros_like(feat_grid)
            for i in range(features.shape[1]):
                smoothed[..., i] = torch.from_numpy(
                    gaussian_filter(feat_grid[..., i].cpu().numpy(), self.sigma))
            return smoothed[coords[:,0], coords[:,1]].to(self.device)

# --------------------------
# 4. Model Training
# --------------------------
def train_model(model, train_loader, val_loader, coords, device, epochs=1): # original 10
    spatial_reg = SpatialRegularizer(device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        t_epoch = time()
        print(f"\nEpoch {epoch+1}/{epochs}")

        progress = tqdm(train_loader, desc="Training", unit="batch")
        for i, (inputs, _) in enumerate(progress):
            if inputs.size(0) <= 1:
                continue
            inputs = inputs.to(device)
            start = i * train_loader.batch_size
            end = start + inputs.size(0)
            batch_coords = coords[start:end].to(device)

            optimizer.zero_grad()
            outputs, features = model(inputs)
            reg_features = spatial_reg(features, batch_coords)
            loss = criterion(outputs, inputs) + 0.1 * criterion(features, reg_features)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

            progress.set_postfix(loss=f"{loss.item():.4f}", avg=f"{running_loss/(i+1):.4f}")

        print(f"Epoch {epoch+1} completed in {time()-t_epoch:.2f}s, Train Loss: {running_loss/len(train_loader):.4f}")

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, _ in val_loader:
                inputs = inputs.to(device)
                outputs, _ = model(inputs)
                val_loss += criterion(outputs, inputs).item()
        print(f"Validation Loss: {val_loss/len(val_loader):.4f}")

# --------------------------
# 5. DEC Classification
# --------------------------
def apply_dec(model, loader, coords, h, w, device):
    model.eval()
    features = []
    with torch.no_grad():
        for inputs, _ in tqdm(loader, desc="Extracting Features"):
            _, feats = model(inputs.to(device))
            features.append(feats.cpu())
    features = torch.cat(features).numpy()
    preds = MiniBatchKMeans(n_clusters=5, batch_size=4096).fit_predict(features)
    return preds.reshape(h, w)

# --------------------------
# 6. Main Function
# --------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    start = time()

    image_path = "D:/SUS/DCP/lc_1/data/images/1993_image.tif"
    label_path = "D:/SUS/DCP/lc_1/outputs/1993_rae_knn-gmm6_band1.tif"
    save_dir = "D:/SUS/DCP/lc_1/outputs"
    os.makedirs(save_dir, exist_ok=True)

    loader, coords, h, w, meta = load_data(image_path, label_path, device)
    val_size = int(0.2 * len(loader.dataset))
    train_size = len(loader.dataset) - val_size
    train_set, val_set = random_split(loader.dataset, [train_size, val_size])
    train_loader = DataLoader(train_set, batch_size=loader.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=loader.batch_size)

    model = SpectralTransformer().to(device)
    train_model(model, train_loader, val_loader, coords, device, epochs=10)

    print("\nGenerating 7-band output...")
    model.eval()
    output_img = np.zeros((h*w, 7), dtype=np.float32)
    with torch.no_grad():
        for i in trange(0, h*w, 5000, desc="Output 7-band"):
            batch = loader.dataset.tensors[0][i:i+5000].to(device)
            out, _ = model(batch)
            output_img[i:i+5000] = out.cpu().numpy()
    with rasterio.open(os.path.join(save_dir, "1993_spectraltx.tif"), 'w',
                       driver='GTiff', height=h, width=w, count=7,
                       dtype=np.float32, crs=meta['crs'], transform=meta['transform']) as dst:
        dst.write(output_img.reshape(h, w, 7).transpose(2, 0, 1))

    print("\nApplying DEC...")
    full_loader = DataLoader(loader.dataset, batch_size=4096, shuffle=False)
    classification = apply_dec(model, full_loader, coords, h, w, device)
    with rasterio.open(os.path.join(save_dir, "1993_spectraltx_class.tif"), 'w',
                       driver='GTiff', height=h, width=w, count=1,
                       dtype=np.uint8, crs=meta['crs'], transform=meta['transform']) as dst:
        dst.write(classification.astype(np.uint8), 1)

    print(f"\nAll processing completed in {time()-start:.2f}s.")

if __name__ == "__main__":
    main()
