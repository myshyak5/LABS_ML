import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_csv(path, feature_cols, target_col):
    df = pd.read_csv(path)
    X = df[feature_cols].values
    y = df[target_col].values

    return X, y


def split_data(X, y, test_size=0.3, random_state=42, stratify=None):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, shuffle=True, stratify=stratify)


def scale_data(X_train, X_test):
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, scaler