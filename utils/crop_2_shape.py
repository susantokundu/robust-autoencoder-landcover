# -*- coding: utf-8 -*-
"""
Created on Sat May 10 13:34:48 2025

@author: Ami
"""

import rasterio
from rasterio.windows import Window
import os

# Input and output paths
input_image_path = "D:/SUS/DCP/lc_1/data/images/2023_latent.tif"
output_image_path = "D:/SUS/DCP/lc_1/data/images/2023_latent_1172.tif"

# Desired shape from label: (1172, 2068)
target_height = 1172
target_width = 2068

with rasterio.open(input_image_path) as src:
    profile = src.profile.copy()
    profile.update({
        "height": target_height,
        "width": target_width
    })

    # Read a cropped window of the original image
    window = Window(0, 0, target_width, target_height)
    data = src.read(window=window)

    # Save the cropped image
    with rasterio.open(output_image_path, "w", **profile) as dst:
        dst.write(data)

print(f"✅ Cropped image saved to: {output_image_path}")
