import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_dataset(csv_path: str):
    print(f"📂 Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    # MNIST dataset: first column is labels, rest are pixel values
    X = df.iloc[:, 1:].values
    y = df.iloc[:, 0].values

    # Normalize pixel values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/Validation Split
    X_train, X_val, y_train, y_val = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    return X_train, X_val, y_train, y_val, scaler
