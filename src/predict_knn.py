import os
import joblib

# ✅ Load trained model
model_path = os.path.join(os.path.dirname(__file__), "..", "saved_models", "knn_model.pkl")
knn, scaler = joblib.load(model_path)

def predict_digit(image_array):
    """Return predicted digit"""
    image_array = scaler.transform([image_array])
    return knn.predict(image_array)[0]

def predict_digit_proba(image_array):
    """Return probability distribution for digits 0-9"""
    image_array = scaler.transform([image_array])
    if hasattr(knn, "predict_proba"):
        return knn.predict_proba(image_array)[0]
    else:
        raise NotImplementedError("⚠️ This KNN model does not support probability prediction.")
