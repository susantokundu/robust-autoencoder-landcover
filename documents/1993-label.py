# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 23:41:59 2025

@author: Ami
"""

import rasterio
import numpy as np
from rasterio.enums import Resampling
from rasterio.transform import from_origin

# Path where the label will be saved
label_file_path = "data/labels/1993_label.tif"

# Read the Landsat image to get the shape of the raster
with rasterio.open('data/images/1993.tif') as src:
    width = src.width
    height = src.height
    crs = src.crs  # Coordinate reference system
    transform = src.transform  # Geotransform

# Create a dummy label (all zeros) with the same shape as the image
dummy_label = np.zeros((height, width), dtype=np.uint8)

# Write the dummy label to a new GeoTIFF file
with rasterio.open(label_file_path, 'w', driver='GTiff',
                   height=height, width=width,
                   count=1, dtype=dummy_label.dtype,
                   crs=crs, transform=transform) as dst:
    dst.write(dummy_label, 1)

print(f"Dummy label saved at: {label_file_path}")
