# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 16:29:39 2025

@author: Ami
"""

# utils/metrics.py

from sklearn.metrics import cohen_kappa_score, confusion_matrix
import numpy as np

def compute_metrics(y_true, y_pred, num_classes):
    """
    Computes Overall Accuracy (OA), Kappa Coefficient, 
    User Accuracy (UA), and Producer Accuracy (PA)
    """
    # Flatten arrays if necessary
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # Overall Accuracy
    OA = np.trace(cm) / np.sum(cm)

    # Kappa Coefficient
    kappa = cohen_kappa_score(y_true, y_pred)

    # User Accuracy (Precision per class)
    UA = np.diag(cm) / np.sum(cm, axis=0)
    
    # Producer Accuracy (Recall per class)
    PA = np.diag(cm) / np.sum(cm, axis=1)

    return {
        "OA": OA,
        "kappa": kappa,
        "UA": UA,
        "PA": PA
    }
