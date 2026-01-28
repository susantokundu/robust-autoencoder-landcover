# -*- coding: utf-8 -*-
"""
v00 spectralTx1993v00.py

Spectral Transformer for 5-Class Land Cover Classification
Modified: Adds Intermediate Logging and Monitoring
"""

# -*- coding: utf-8 -*-
"""
Spectral Transformer for 5-Class Land Cover Classification
Modified: Adds Intermediate Logging and Monitoring
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import rasterio
from tqdm import tqdm
from datetime import datetime
import torch.optim as optim

# --- Configuration ---
CONFIG = {
    'system': {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'seed': 42,
    },
    'paths': {
        'train_image': "D:/SUS/DCP/lc_1/data/images/1993_image.tif",
        'train_label': "D:/SUS/DCP/lc_1/outputs/1993_rae_knn6_band1.tif",
        'output_dir': "D:/SUS/DCP/lc_1/outputs",
        'output_prediction': "1993_specttransformer.tiff",
    },
    'data': {
        'patch_size': 3,
        'batch_size': 32,
        'num_classes': 5,
        'normalization': 'minmax',
    },
    'model': {
        'input_dim': None,
        'embed_dim': 128,
        'num_heads': 4,
        'num_layers': 2,
        'ff_dim': 256,
        'dropout': 0.1,
    },
    'training': {
        'epochs': 1,
        'learning_rate': 0.001,
    },
}

# --- Dataset ---
class TiffDataset(Dataset):
    def __init__(self, image_path, label_path, patch_size=3, normalization='minmax'):
        with rasterio.open(image_path) as src:
            self.image = src.read()
            self.metadata = src.meta
        with rasterio.open(label_path) as src:
            self.labels = src.read(1)

        self.patch_size = patch_size
        self.normalization = normalization
        self.num_bands = self.image.shape[0]
        self.labels = np.clip(self.labels, 0, CONFIG['data']['num_classes'] - 1)

        print(f"Loaded image with shape: {self.image.shape}")
        print(f"Loaded labels with shape: {self.labels.shape}")
        print(f"Label range: {self.labels.min()} to {self.labels.max()}")
        print(f"Class distribution: {dict(zip(*np.unique(self.labels, return_counts=True)))}")

        if normalization == 'minmax':
            self.image = (self.image - self.image.min()) / (self.image.max() - self.image.min())

    def __len__(self):
        return (self.labels.shape[0] - self.patch_size + 1) * (self.labels.shape[1] - self.patch_size + 1)

    def __getitem__(self, idx):
        H, W = self.labels.shape
        i = idx // (W - self.patch_size + 1)
        j = idx % (W - self.patch_size + 1)

        patch = self.image[:, i:i+self.patch_size, j:j+self.patch_size]
        label = self.labels[i + self.patch_size // 2, j + self.patch_size // 2]
        label = max(0, min(label, CONFIG['data']['num_classes'] - 1))

        return torch.tensor(patch, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

# --- Model ---
class SpectralTransformer(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads, num_layers, ff_dim, dropout, num_classes):
        super().__init__()
        self.embed = nn.Linear(input_dim, embed_dim)
        
        '''
        encoder_layer = nn.TransformerEncoderLayer(embed_dim, num_heads, ff_dim, dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.classifier = nn.Linear(embed_dim, num_classes)
        '''
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True  # ✅ This removes the warning
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.classifier = nn.Linear(embed_dim, num_classes)
        
    def forward(self, x):
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B, H*W, C)
        x = self.embed(x)
        x = self.transformer(x)
        return self.classifier(x.mean(dim=1))

# --- Utility ---
def save_tiff_prediction(prediction, metadata, output_path):
    metadata.update({'count': 1, 'dtype': 'uint8', 'nodata': 255})
    with rasterio.open(output_path, 'w', **metadata) as dst:
        dst.write(prediction.astype(np.uint8), 1)

# --- Main ---
def main():
    print("==== Initializing ====")
    device = torch.device(CONFIG['system']['device'])
    print(f"Using device: {device}")
    os.makedirs(CONFIG['paths']['output_dir'], exist_ok=True)

    dataset = TiffDataset(
        CONFIG['paths']['train_image'],
        CONFIG['paths']['train_label'],
        patch_size=CONFIG['data']['patch_size'],
        normalization=CONFIG['data']['normalization']
    )
    CONFIG['model']['input_dim'] = dataset.num_bands

    loader = DataLoader(dataset, batch_size=CONFIG['data']['batch_size'], shuffle=True)

    model = SpectralTransformer(
        input_dim=CONFIG['model']['input_dim'],
        embed_dim=CONFIG['model']['embed_dim'],
        num_heads=CONFIG['model']['num_heads'],
        num_layers=CONFIG['model']['num_layers'],
        ff_dim=CONFIG['model']['ff_dim'],
        dropout=CONFIG['model']['dropout'],
        num_classes=CONFIG['data']['num_classes'],
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=CONFIG['training']['learning_rate'])
    criterion = nn.CrossEntropyLoss()

    # --- Training ---
    print("==== Starting Training ====")
    
    for epoch in range(CONFIG['training']['epochs']):
        model.train()
        running_loss = 0.0
        loop = tqdm(loader, desc=f"Epoch {epoch+1}/{CONFIG['training']['epochs']}", leave=False, ncols=100)
        for patches, labels in loop:
            patches, labels = patches.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(patches)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    
            running_loss += loss.item()
    
            loop.set_postfix(loss=loss.item())
        
        print(f"Epoch {epoch+1}: Avg Loss = {running_loss / len(loader):.4f}")        


    # --- Inference ---
    print("==== Starting Prediction ====")
    model.eval()
    with torch.no_grad(), rasterio.open(CONFIG['paths']['train_image']) as src:
        image = src.read()
        if CONFIG['data']['normalization'] == 'minmax':
            image = (image - image.min()) / (image.max() - image.min())
        image = torch.tensor(image, dtype=torch.float32).unsqueeze(0).to(device)

        pad = CONFIG['data']['patch_size'] // 2
        image = nn.functional.pad(image, (pad, pad, pad, pad), mode='reflect')

        H, W = image.shape[2], image.shape[3]
        prediction = np.zeros((H - 2*pad, W - 2*pad), dtype=np.uint8)

        for i in tqdm(range(H - 2*pad), desc="Predicting Rows"):
            for j in range(W - 2*pad):
                patch = image[:, :, i:i+CONFIG['data']['patch_size'], j:j+CONFIG['data']['patch_size']]
                output = model(patch)
                prediction[i, j] = output.argmax().item()

            if (i + 1) % 100 == 0:
                print(f"  Processed row {i+1}/{H - 2*pad}")

    unique_classes, counts = np.unique(prediction, return_counts=True)
    print("Prediction class distribution:")
    print(dict(zip(unique_classes, counts)))

    save_path = os.path.join(CONFIG['paths']['output_dir'], CONFIG['paths']['output_prediction'])
    save_tiff_prediction(prediction, dataset.metadata, save_path)
    print(f"✅ Prediction saved to {save_path}")

# --- Entry ---
if __name__ == "__main__":
    main()
