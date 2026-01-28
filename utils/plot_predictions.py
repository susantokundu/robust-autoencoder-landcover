# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 16:31:39 2025

@author: Ami
"""

# utils/plot_predictions.py

import numpy as np
import matplotlib.pyplot as plt
import os
import rasterio
from rasterio.transform import from_origin
import pandas as pd

# Define color map
COLORS = [
    (0, 0, 0),          # Class 0 - Black
    (0, 128, 0),        # Class 1 - Green
    (0, 0, 255),        # Class 2 - Blue
    (255, 255, 0),      # Class 3 - Yellow
    (255, 0, 0),        # Class 4 - Red
]

def decode_segmentation(mask):
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_idx, color in enumerate(COLORS):
        rgb[mask == cls_idx] = color
    return rgb

''' 
/// New code added 

def save_prediction(pred_mask, save_path, year):
    os.makedirs(save_path, exist_ok=True)
    rgb_img = decode_segmentation(pred_mask)

    plt.figure(figsize=(10, 10))
    plt.imshow(rgb_img)
    plt.title(f"Predicted Land Cover Map - {year}")
    plt.axis('off')
    plt.savefig(os.path.join(save_path, f"{year}_prediction.png"), bbox_inches='tight')
    plt.close()

'''
# start new code 
def save_prediction_tiff(preds, labels, reference_tiff_path, output_tiff_path, csv_path=None):
    with rasterio.open(reference_tiff_path) as src:
        profile = src.profile
        transform = src.transform
        width = src.width
        height = src.height

    preds = np.array(preds).reshape((height, width)).astype(np.uint8)

    profile.update({
        'count': 1,
        'dtype': 'uint8'
    })

    with rasterio.open(output_tiff_path, 'w', **profile) as dst:
        dst.write(preds, 1)

    print(f"✅ Saved predicted TIFF to: {output_tiff_path}")

    if csv_path:
        labels = np.array(labels).reshape((height, width)).astype(np.uint8)
        df = pd.DataFrame({
            'pred': preds.flatten(),
            'true': labels.flatten()
        })
        df.to_csv(csv_path, index=False)
        print(f"✅ Saved predictions CSV to: {csv_path}")
        
# end new code

def plot_label(label_mask, save_path, year):
    os.makedirs(save_path, exist_ok=True)
    rgb_img = decode_segmentation(label_mask)

    plt.figure(figsize=(10, 10))
    plt.imshow(rgb_img)
    plt.title(f"Ground Truth - {year}")
    plt.axis('off')
    plt.savefig(os.path.join(save_path, f"{year}_ground_truth.png"), bbox_inches='tight')
    plt.close()

def save_as_tiff(array_2d, reference_path, save_path):
    """
    Save 2D numpy array as single-band TIFF using spatial metadata from reference_path.
    """
    with rasterio.open(reference_path) as src:
        profile = src.profile
        profile.update(count=1, dtype=rasterio.uint8)

    with rasterio.open(save_path, 'w', **profile) as dst:
        dst.write(array_2d.astype(rasterio.uint8), 1)

def save_abundance_tensor(abundance_tensor, reference_path, save_dir, prefix="1993_abundance"):
    """
    Save abundance tensor [C, H, W] as multi-band TIFF.
    """
    os.makedirs(save_dir, exist_ok=True)

    with rasterio.open(reference_path) as src:
        profile = src.profile
        profile.update(count=abundance_tensor.shape[0], dtype=rasterio.float32)

    save_path = os.path.join(save_dir, f"{prefix}.tif")
    with rasterio.open(save_path, 'w', **profile) as dst:
        dst.write(abundance_tensor.astype(np.float32))

