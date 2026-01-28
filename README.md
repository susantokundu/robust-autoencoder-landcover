Robust Autoencoder with Hybrid Clustering for Land Cover Classification

This repository contains the implementation of a Robust Autoencoder–based land cover classification framework combined with hybrid clustering techniques (KNN + GMM) and spatial validation using multispectral satellite imagery.
The work is designed for remote sensing–based land cover mapping, focusing on robustness against noise, nonlinear spectral unmixing, and unsupervised/semi-supervised classification.

(1) Overview

Land cover classification (LCC) from multispectral satellite data is affected by:
	Sensor noise and atmospheric effects
	Mixed pixels and nonlinear spectral responses
	Limited labeled training samples

To address these challenges, this project proposes 
	A Robust Autoencoder (RobAE) for noise-resilient feature extraction
	Hybrid clustering (KNN + Gaussian Mixture Models) for improved class separation
	Spatial consistency checks for validation of classification results

(2) Methodology
	1. Robust Autoencoder (RobAE)
		Learns latent spectral representations
		Handles sparse noise and outliers
		Improves reconstruction quality over standard autoencoders
	
	2. Hybrid Clustering
		KNN: local neighborhood structure
		GMM: probabilistic clustering in latent space
		Combines strengths of distance-based and distribution-based clustering

	3. Spatial Validation

		Neighborhood-based spatial consistency
		Reduces salt-and-pepper noise in classification maps

(3) Project Structure
		robust-autoencoder-landcover/
		│
		├── autoencoder_rae_knn+gmmv-yyyy-v9_commented.py  	# Main pipeline
		├── data/                                         	# Input satellite data
		├── models/                                       	# Saved model weights
		├── outputs/                                     	# Intermediate outputs
		├── result/                                      	# Final classification maps
		├── utils/                                       	# Helper functions
		├── requirements.txt                             	# Python dependencies
		└── README.md                                    	# Project documentation

(4) Data

	Multispectral satellite images from Landsat
	Supports multi-band GeoTIFF inputs
	Designed for historical and contemporary land cover (LC) analysis (1993, 2003, 2013, 2023)

	Note: Due to data licensing restrictions, raw satellite datasets are not included.

(5) Installation
	git clone https://github.com/susantokundu/robust-autoencoder-landcover.git
	cd robust-autoencoder-landcover
	pip install -r requirements.txt

(6) Usage
	Run the main pipeline:
	python autoencoder_rae_knn+gmmv-yyyy-v9_commented.py

	The script performs:
		1. Feature learning using Robust Autoencoder
		2. Latent space clustering using KNN + GMM
		3. Spatial validation
		4. Export of classification results

(7) Outputs
	Reconstructed multispectral bands
	Latent feature representations
	Clustered land cover maps
	Spatially validated classification results
	
	Outputs are saved in the outputs/ and result/ directories.

(8) Applications

	Land cover and land use (LULC) mapping
	Urban growth analysis
	Environmental monitoring
	Climate and sustainability studies
	Decision support for urban and regional planning

(9) Research Context

	This repository supports academic research in:
		Remote sensing and GIS
		Machine learning for Earth observation
		Robust representation learning
		Unsupervised and hybrid clustering methods

	It is aligned with ongoing PhD-level research on robust and scalable land cover classification.

(10) Citation

	If you use this code in your research, please cite:

	Kundu, Susanta: Robust Autoencoder with Hybrid Clustering for Land Cover Classification Using Multispectral Imagery, 2025

(11) Contributions

	Contributions, suggestions, and discussions are welcome.
	Please open an issue or submit a pull request.

(12) License

	Thw work is intended for academic and research use and has no commercial or business implications either directly or indirectly.
	
