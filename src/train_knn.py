import os
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from data_loader import load_dataset

def main():
    # ✅ dataset path
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "mnist_test.csv")

    # Load dataset
    X_train, X_val, y_train, y_val, scaler = load_dataset(csv_path)

    # Define KNN
    knn = KNeighborsClassifier(n_neighbors=3, n_jobs=-1)

    # Train model
    print("🚀 Training KNN...")
    knn.fit(X_train, y_train)

    # Validation
    y_pred = knn.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"✅ Validation Accuracy: {acc:.4f}")

    # Save model
    model_path = os.path.join(os.path.dirname(__file__), "..", "saved_models", "knn_model.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump((knn, scaler), model_path)
    print(f"💾 Model saved at {model_path}")

if __name__ == "__main__":
    main()
