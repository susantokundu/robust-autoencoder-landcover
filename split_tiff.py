# -*- coding: utf-8 -*-
"""
Created on Sun Apr 27 07:37:19 2025

@author: Ami
"""
import rasterio
import numpy as np
from rasterio.windows import Window
import os

# Define the directory to save the tiles
output_dir = r'D:\SUS\DCP\lc_1\data\tiles_output\2023'

# Ensure the directory exists
os.makedirs(output_dir, exist_ok=True)

# Correct path to your original TIFF file
image_path = r'D:\SUS\DCP\lc_1\data\labels\2023_label.tif'

# Open the large TIFF image
with rasterio.open(image_path) as src:
    # Define tile size (in pixels)
    tile_size = 1024  # You can change this value based on memory constraints
    
    # Get the dimensions of the image
    width = src.width
    height = src.height
    
    # Iterate over the image in tiles
    for i in range(0, height, tile_size):
        for j in range(0, width, tile_size):
            # Define the window (subset of the large image)
            window = Window(j, i, min(tile_size, width - j), min(tile_size, height - i))
            
            # Read the data from the window
            tile = src.read(window=window)
            
            # Save the tile as a new TIFF file in the specified folder
            tile_filename = os.path.join(output_dir, f"label_2023_{i}_{j}.tif")
            with rasterio.open(
                tile_filename, 'w', driver='GTiff', 
                count=src.count, dtype=src.dtypes[0],
                width=tile.shape[2], height=tile.shape[1],
                crs=src.crs, transform=src.window_transform(window)
            ) as dst:
                dst.write(tile)

            print(f"Tile saved: {tile_filename}")