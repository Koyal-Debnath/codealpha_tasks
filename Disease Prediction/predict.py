import joblib
import numpy as np

# Load trained files
model = joblib.load("disease_prediction_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")

print("=" * 60)
print("BREAST CANCER DISEASE PREDICTION")
print("=" * 60)

print("\nEnter the patient's medical measurements.")
print("Please enter numeric values only.\n")

# Feature names in the same order used during training
features = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
    "concave points_mean",
    "symmetry_mean",
    "fractal_dimension_mean",
    "radius_se",
    "texture_se",
    "perimeter_se",
    "area_se",
    "smoothness_se",
    "compactness_se",
    "concavity_se",
    "concave points_se",
    "symmetry_se",
    "fractal_dimension_se",
    "radius_worst",
    "texture_worst",
    "perimeter_worst",
    "area_worst",
    "smoothness_worst",
    "compactness_worst",
    "concavity_worst",
    "concave points_worst",
    "symmetry_worst",
    "fractal_dimension_worst"
]

values = []

for feature in features:
    value = float(input(f"Enter {feature}: "))
    values.append(value)

# Convert input to NumPy array
input_data = np.array(values).reshape(1, -1)

# Scale input using the saved scaler
input_scaled = scaler.transform(input_data)

# Make prediction
prediction = model.predict(input_scaled)[0]

# Convert numerical prediction back to B/M
predicted_class = label_encoder.inverse_transform([prediction])[0]

# Get confidence
probabilities = model.predict_proba(input_scaled)[0]
confidence = max(probabilities) * 100

print("\n" + "=" * 60)
print("PREDICTION RESULT")
print("=" * 60)

if predicted_class == "B":
    print("PREDICTED DIAGNOSIS : BENIGN")
else:
    print("PREDICTED DIAGNOSIS : MALIGNANT")

print(f"CONFIDENCE           : {confidence:.2f}%")

print("=" * 60)
print("\nNote: This system is for educational purposes only.")
print("It is not a medical diagnostic tool.")