# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 16:28:53 2025

@author: Ami
"""

import os
import numpy as np
import rasterio
from torch.utils.data import Dataset
import torch
from skimage.util import view_as_windows

class HyperspectralDataset(Dataset):
    def __init__(self, data_dir, label_dir, years, patch_size=3):

        """
        Args:
            data_dir (str): Path to the directory containing hyperspectral image files.
            label_dir (str): Path to the directory containing label files.
            years (list): List of years to process (e.g., [1993]).
            patch_size (int): The size of the patches to extract around each pixel.
        """
        self.data_dir = data_dir
        self.label_dir = label_dir
        self.years = years
        self.patch_size = patch_size

        # Load image and label data
        self.images = {}
        self.labels = {}

        for year in self.years:
            image_path = os.path.join(self.data_dir, f"{year}_image.tif")
            label_path = os.path.join(self.label_dir, f"{year}_label.tif")
            
            # Open and load the image
            with rasterio.open(image_path) as src:
                self.images[year] = src.read()  # Shape: (bands, height, width)
                
            # Open and load the label
            with rasterio.open(label_path) as src:
                self.labels[year] = src.read(1)  # Shape: (height, width)

            # Ensure the image and label sizes match
            if self.images[year].shape[1:] != self.labels[year].shape:
                print(f"Warning: Image and label shapes do not match for {year}")
                print(f"Image shape: {self.images[year].shape}")
                print(f"Label shape: {self.labels[year].shape}")
                raise ValueError("Image and label sizes must match.")

        self.data = []
        self.targets = []
        self.prepare_data()

    def prepare_data(self):
        """Prepare image patches and corresponding labels."""
        for year in self.years:
            image = self.images[year]
            label = self.labels[year]

            # Get patches from the image and label
            patches_image = view_as_windows(image, (image.shape[0], self.patch_size, self.patch_size), step=1)
            patches_label = view_as_windows(label, (self.patch_size, self.patch_size), step=1)

            # Reshape patches: (num_patches, patch_size, patch_size, bands)
            patches_image = patches_image.reshape(-1, self.patch_size, self.patch_size, image.shape[0])
            patches_label = patches_label.reshape(-1, self.patch_size, self.patch_size)

            self.data.append(patches_image)
            self.targets.append(patches_label)

    def __len__(self):
        """Return the number of patches."""
        return sum([len(patch) for patch in self.data])

    def __getitem__(self, idx):
        """Return a specific patch and its corresponding label."""
        patch_idx = idx
        year_idx = 0
        while patch_idx >= len(self.data[year_idx]):
            patch_idx -= len(self.data[year_idx])
            year_idx += 1
        image_patch = self.data[year_idx][patch_idx]
        label_patch = self.targets[year_idx][patch_idx]

        # Reshape the label to match model expectations (flatten the 2D label to 1D)
        label_flat = label_patch.flatten()

        return torch.tensor(image_patch, dtype=torch.float32), torch.tensor(label_flat, dtype=torch.long)

    def get_image_size(self, year):
        """Get the image dimensions for a specific year."""
        return self.images[year].shape[1:]

    def get_num_bands(self):
        """Return the number of bands in the hyperspectral image."""
        return self.images[self.years[0]].shape[0]

