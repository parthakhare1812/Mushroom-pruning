from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import pandas as pd

def load_mushroom_data():
    """
    Fetches Mushroom dataset from OpenML.
    Target: 'class' (e=edible, p=poisonous).
    """
    print("Fetching Mushroom dataset...")
    # ID 24 is the official UCI Mushroom dataset
    data = fetch_openml(data_id=24, as_frame=True, parser='auto')
    X = data.data
    y = data.target
    
    # y is usually 'e' or 'p'. Let's map to 0 (Edible) and 1 (Poisonous) for clarity
    y = y.map({'e': 0, 'p': 1})
    
    print(f"Data loaded. Shape: {X.shape}")
    return X, y

def preprocess_data(X, y):
    """
    Encodes categorical features using OneHotEncoding.
    """
    print("Encoding categorical features...")
    
    # We use OneHotEncoder because 'Cap Color: Brown' is not greater than 'Cap Color: Red'
    # They are distinct categories, not numbers.
    enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    X_encoded = enc.fit_transform(X)
    
    # Get feature names for later visualization
    feature_names = enc.get_feature_names_out(X.columns)
    
    # Split: 80% Train, 20% Test
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
    
    return X_train, X_test, y_train, y_test, feature_names