import sys
import os
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_loader import load_mushroom_data, preprocess_data
from src.pruning import run_pruning_path, train_optimal_tree
from src.visualizer import plot_accuracy_vs_alpha, plot_final_tree, plot_feature_importance

def main():
    # 1. Load & Preprocess
    X, y = load_mushroom_data()
    X_train, X_test, y_train, y_test, feature_names = preprocess_data(X, y)
    
    # 2. Analyze Pruning Path
    alphas, train_scores, test_scores, clfs = run_pruning_path(X_train, y_train, X_test, y_test)
    
    # 3. Visualize Analysis
    plot_accuracy_vs_alpha(alphas, train_scores, test_scores)
    
    # 4. Find Best Alpha (Max Test Score)
    # We find the alpha that gave the highest test score
    best_idx = np.argmax(test_scores)
    best_alpha = alphas[best_idx]
    best_score = test_scores[best_idx]
    
    print(f"\n--- Results ---")
    print(f"Best Alpha found: {best_alpha:.5f}")
    print(f"Best Test Accuracy: {best_score:.2%}")
    
    # 5. Train Final Model
    final_model = train_optimal_tree(X_train, y_train, best_alpha)
    
    # 6. Final Visualizations
    plot_final_tree(final_model, feature_names)
    plot_feature_importance(final_model, feature_names)

if __name__ == "__main__":
    main()