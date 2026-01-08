from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import numpy as np

def run_pruning_path(X_train, y_train, X_test, y_test):
    """
    1. Generates the pruning path (list of effective alphas).
    2. Trains a tree for every alpha.
    3. Returns the history of accuracies.
    """
    print("Generating Cost Complexity Pruning path...")
    
    # 1. Train a base tree (allow it to grow deep)
    clf = DecisionTreeClassifier(random_state=42)
    path = clf.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas, impurities = path.ccp_alphas, path.impurities
    
    print(f"Found {len(ccp_alphas)} potential pruning steps.")
    
    # 2. Train a model for each alpha (excluding the last one which is a single root node)
    clfs = []
    # We select every 5th alpha to speed up processing if there are hundreds
    selected_alphas = ccp_alphas[::5] if len(ccp_alphas) > 100 else ccp_alphas
    
    for alpha in selected_alphas:
        clf = DecisionTreeClassifier(random_state=42, ccp_alpha=alpha)
        clf.fit(X_train, y_train)
        clfs.append(clf)
        
    print(f"Trained {len(clfs)} trees for comparison.")
    
    # 3. Calculate scores
    train_scores = [clf.score(X_train, y_train) for clf in clfs]
    test_scores = [clf.score(X_test, y_test) for clf in clfs]
    
    return selected_alphas, train_scores, test_scores, clfs

def train_optimal_tree(X_train, y_train, best_alpha):
    """
    Retrains the final model using the best alpha found.
    """
    print(f"Training final model with alpha={best_alpha:.5f}...")
    final_clf = DecisionTreeClassifier(random_state=42, ccp_alpha=best_alpha)
    final_clf.fit(X_train, y_train)
    return final_clf