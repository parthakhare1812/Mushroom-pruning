import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import plot_tree
import pandas as pd
import os

def plot_accuracy_vs_alpha(alphas, train_scores, test_scores, output_file="output/alpha_accuracy_plot.png"):
    """
    Plots Train vs Test accuracy as Alpha increases.
    """
    if not os.path.exists("output"):
        os.makedirs("output")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlabel("alpha")
    ax.set_ylabel("accuracy")
    ax.set_title("Accuracy vs alpha for training and testing sets")
    ax.plot(alphas, train_scores, marker='o', label="train", drawstyle="steps-post")
    ax.plot(alphas, test_scores, marker='o', label="test", drawstyle="steps-post")
    ax.legend()
    plt.grid(True)
    plt.savefig(output_file)
    print(f"Alpha plot saved to {output_file}")

def plot_final_tree(clf, feature_names, output_file="output/pruned_tree.png"):
    """
    Plots the structure of the optimal tree.
    """
    plt.figure(figsize=(20, 10))
    plot_tree(clf, 
              filled=True, 
              feature_names=feature_names, 
              class_names=['Edible', 'Poisonous'], 
              rounded=True, 
              fontsize=10,
              max_depth=4) # Limit depth just for readability in the image
    plt.title("Pruned Decision Tree (Top 4 Levels)")
    plt.savefig(output_file)
    print(f"Tree plot saved to {output_file}")

def plot_feature_importance(clf, feature_names, output_file="output/feature_importance.png"):
    """
    Bar chart of the most important features.
    """
    importances = clf.feature_importances_
    # Create DataFrame
    df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    # Sort and take top 10
    df = df.sort_values('importance', ascending=False).head(10)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=df, palette='viridis')
    plt.title("Feature Importance (What defines a poisonous mushroom?)")
    plt.tight_layout()
    plt.savefig(output_file)
    print(f"Importance plot saved to {output_file}")