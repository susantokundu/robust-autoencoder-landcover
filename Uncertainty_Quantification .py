# -*- coding: utf-8 -*-
"""
Created on Tue Jun  3 10:02:44 2025

@author: Ami
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from scipy.spatial.distance import jensenshannon

class TransitionUncertaintyAnalyzer:
    def __init__(self, class_names):
        """
        Initialize with land cover class names
        Example: ['Agriculture','Barren','Forest','Urban','Water']
        """
        self.class_names = class_names
        self.n_classes = len(class_names)
        
    def compute_transition_matrix(self, y_true, y_pred, normalize='true'):
        """Create normalized transition matrix between true and predicted classes"""
        cm = confusion_matrix(y_true, y_pred, normalize=normalize)
        return pd.DataFrame(cm, index=self.class_names, columns=self.class_names)
    
    def compute_uncertainty_metrics(self, transition_matrix):
        """Calculate all uncertainty metrics from transition matrix"""
        metrics = {}
        np_matrix = transition_matrix.values
        
        # 1. Diagonal stability (traditional metric)
        metrics['diagonal_stability'] = np.diag(np_matrix).mean()
        
        # 2. Transition entropy (non-diagonal uncertainty)
        off_diag = np_matrix.copy()
        np.fill_diagonal(off_diag, 0)
        metrics['transition_entropy'] = self._entropy(off_diag.sum(axis=1))
        
        # 3. Class-specific ambiguity metrics
        metrics['class_ambiguity'] = {
            cls: self._class_ambiguity(np_matrix, i)
            for i, cls in enumerate(self.class_names)
        }
        
        # 4. Transition asymmetry
        metrics['transition_asymmetry'] = jensenshannon(
            np_matrix.flatten(), np_matrix.T.flatten()
        )
        
        # 5. Most probable transitions
        np.fill_diagonal(np_matrix, 0)  # Exclude stable pixels
        metrics['top_transitions'] = self._get_top_transitions(np_matrix)
        
        return metrics
    
    def _entropy(self, probabilities):
        """Normalized entropy calculation"""
        probs = probabilities[probabilities > 0]
        return -np.sum(probs * np.log2(probs)) / np.log2(len(probs))
    
    def _class_ambiguity(self, matrix, class_idx):
        """Calculate ambiguity metrics for a single class"""
        class_probs = matrix[class_idx]
        off_diag_probs = np.delete(class_probs, class_idx)
        return {
            'stability': matrix[class_idx, class_idx],
            'transition_diversity': self._entropy(off_diag_probs),
            'main_transition': self.class_names[np.argmax(off_diag_probs)]
        }
    
    def _get_top_transitions(self, matrix, n=3):
        """Identify n most likely transitions between classes"""
        transitions = []
        for i in range(self.n_classes):
            for j in range(self.n_classes):
                if i != j:
                    transitions.append((
                        self.class_names[i],
                        self.class_names[j],
                        matrix[i,j]
                    ))
        return sorted(transitions, key=lambda x: -x[2])[:n]
    
    def visualize_uncertainty(self, transition_matrix, metrics):
        """Generate visualization of results"""
        plt.figure(figsize=(15, 6))
        
        # Transition matrix heatmap
        plt.subplot(121)
        plt.imshow(transition_matrix, cmap='YlOrRd', vmin=0, vmax=1)
        plt.colorbar(label='Transition Probability')
        plt.title("Land Cover Transition Matrix\n(Diagonal = Stability)")
        plt.xlabel("Predicted Class")
        plt.ylabel("True Class")
        
        # Add probability values to cells
        for i in range(len(self.class_names)):
            for j in range(len(self.class_names)):
                plt.text(j, i, f"{transition_matrix.iloc[i,j]:.2f}",
                        ha="center", va="center", color="black")
        
        plt.xticks(np.arange(len(self.class_names)), self.class_names)
        plt.yticks(np.arange(len(self.class_names)), self.class_names)
        
        # Uncertainty metrics bar plot
        plt.subplot(122)
        plt.bar(
            ['Stability', 'Transition Entropy'], 
            [metrics['diagonal_stability'], metrics['transition_entropy']],
            color=['green', 'orange']
        )
        plt.ylim(0, 1)
        plt.title("Uncertainty Metrics")
        plt.ylabel("Score")
        
        plt.tight_layout()
        plt.show()
        
        # Print detailed analysis
        print("\n=== CLASS-WISE AMBIGUITY ANALYSIS ===")
        for cls, data in metrics['class_ambiguity'].items():
            print(f"\n{cls}:")
            print(f"  Stability: {data['stability']:.2%}")
            print(f"  Transition Diversity: {data['transition_diversity']:.2f}")
            print(f"  Most Likely Transition: {data['main_transition']}")
        
        print("\n=== TOP TRANSITIONS ===")
        for src, dst, prob in metrics['top_transitions']:
            print(f"{src} → {dst}: {prob:.2%}")

# =================================================================
# EXECUTION SECTION WITH SAMPLE DATA (REPLACE WITH YOUR ACTUAL DATA)
# =================================================================
if __name__ == "__main__":
    # Sample data - REPLACE THESE WITH YOUR ACTUAL ARRAYS
    # Expected format: 1D arrays of class labels (integers or strings)
    np.random.seed(42)
    y_true = np.random.choice(['Agriculture','Barren', 'Forest','Urban','Water'], 
                             size=1426259, 
                             p=[0.331881839, 0.150714884, 0.266974329, 0.200967384, 0.049461563])
    y_pred = np.random.choice(['Agriculture','Barren','Forest','Urban','Water'], 
                             size=1426259, 
                             p=[0.299062793, 0.160555944, 0.245302319, 0.240671225, 0.05440772])
    
    # Initialize analyzer with your class names
    print("\nInitializing analyzer...")
    analyzer = TransitionUncertaintyAnalyzer(
        ['Agriculture','Barren','Forest','Urban','Water']
    )
    
    # Compute transition matrix
    print("Computing transition matrix...")
    trans_matrix = analyzer.compute_transition_matrix(y_true, y_pred)
    
    # Calculate uncertainty metrics
    print("Calculating uncertainty metrics...")
    metrics = analyzer.compute_uncertainty_metrics(trans_matrix)
    
    # Visualize results
    print("Generating visualizations...")
    analyzer.visualize_uncertainty(trans_matrix, metrics)
    
    print("\nAnalysis complete!")
