# -*- coding: utf-8 -*-
"""
Created on Tue Apr 29 03:42:31 2025

@author: Ami

Agglomerative (Hierarchical) Clustering

Treat each C_ID as a point in 7-dimensional feature space.
Apply Agglomerative Clustering (a bottom-up approach) to group these 20 clusters into 4 meta-clusters.

Steps:

Take only the feature columns (exclude the Distance column).
Standardize/normalize the feature values (optional but good practice).
Use scikit-learn AgglomerativeClustering with n_clusters=4.

get new labels grouping your C_IDs into 4 clusters.
"""
import numpy as np
from sklearn.cluster import AgglomerativeClustering
import csv

def read_kmeans_report(file_path):
    features = []
    class_ids = []

    with open(file_path, 'r') as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith('Class') or line.startswith('C_ID') == False:
                continue

            parts = line.split()
            if len(parts) < 3:
                continue

            class_id = parts[0]
            numbers_str = ' '.join(parts[1:])
            numbers_str = numbers_str.replace(',', ' ')  # replace commas with spaces
            numbers = [float(num) for num in numbers_str.split() if num.replace('.', '', 1).isdigit()]

            if len(numbers) < 2:
                continue

            numbers = numbers[:-1]  # remove Distance column

            class_ids.append(class_id)
            features.append(numbers)

    return np.array(features), class_ids

def main():
    input_file = r'D:/SUS/DCP/lc_1/tool/2023-k25.tifkmeans_report.txt'
    output_csv = r'D:/SUS/DCP/lc_1/tool/2023-k25-cluster-mapping.csv'

    # Read features
    X, class_ids = read_kmeans_report(input_file)
    print(f"Extracted {X.shape[0]} samples with {X.shape[1]} features each.\n")

    # Perform Agglomerative Clustering into 5 clusters
    clustering = AgglomerativeClustering(n_clusters=5)  # Change n_clusters to 5
    cluster_labels = clustering.fit_predict(X)

    # Map class IDs to cluster labels and save to CSV
    with open(output_csv, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Class_ID', 'Cluster_Label'])
        for class_id, label in zip(class_ids, cluster_labels):
            writer.writerow([class_id, label])

    print(f"Cluster mapping saved to: {output_csv}")

if __name__ == "__main__":
    main()



'''

import numpy as np
from sklearn.cluster import AgglomerativeClustering
import csv

def read_kmeans_report(file_path):
    features = []
    class_ids = []

    with open(file_path, 'r') as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith('Class') or line.startswith('C_ID') == False:
                continue

            parts = line.split()
            if len(parts) < 3:
                continue

            class_id = parts[0]
            numbers_str = ' '.join(parts[1:])
            numbers_str = numbers_str.replace(',', ' ')  # replace commas with spaces
            numbers = [float(num) for num in numbers_str.split() if num.replace('.', '', 1).isdigit()]

            if len(numbers) < 2:
                continue

            numbers = numbers[:-1]  # remove Distance column

            class_ids.append(class_id)
            features.append(numbers)

    return np.array(features), class_ids

def main():
    input_file = r'D:/SUS/DCP/lc_1/tool/2023-k25.tifkmeans_report.txt'
    output_csv = r'D:/SUS/DCP/lc_1/tool/2023-k25-cluster-mapping.csv'

    # Read features
    X, class_ids = read_kmeans_report(input_file)
    print(f"Extracted {X.shape[0]} samples with {X.shape[1]} features each.\n")

    # Perform Agglomerative Clustering into 4 clusters
    clustering = AgglomerativeClustering(n_clusters=4)
    cluster_labels = clustering.fit_predict(X)

    # Map class IDs to cluster labels and save to CSV
    with open(output_csv, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Class_ID', 'Cluster_Label'])
        for class_id, label in zip(class_ids, cluster_labels):
            writer.writerow([class_id, label])

    print(f"Cluster mapping saved to: {output_csv}")

if __name__ == "__main__":
    main()
'''
