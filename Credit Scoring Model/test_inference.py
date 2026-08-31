import joblib
import pandas as pd
from train import engineer_features


def test_inference():
    model = joblib.load("credit_score_model.pkl")
    target_encoder = joblib.load("target_encoder.pkl")

    test_samples = [
        {
            "Age": 25,
            "Gender": "Female",
            "Income": 50000,
            "Education": "Bachelor's Degree",
            "Marital Status": "Single",
            "Number of Children": 0,
            "Home Ownership": "Rented"
        },
        {
            "Age": 45,
            "Gender": "Male",
            "Income": 120000,
            "Education": "Doctorate",
            "Marital Status": "Married",
            "Number of Children": 2,
            "Home Ownership": "Owned"
        },
        {
            "Age": 28,
            "Gender": "Female",
            "Income": 25000,
            "Education": "High School Diploma",
            "Marital Status": "Single",
            "Number of Children": 1,
            "Home Ownership": "Rented"
        }
    ]

    df = pd.DataFrame(test_samples)
    processed = engineer_features(df)
    predictions = model.predict(processed)
    probabilities = model.predict_proba(processed)
    labels = target_encoder.inverse_transform(predictions)

    for i, (sample, label, prob) in enumerate(zip(test_samples, labels, probabilities)):
        print(f"Sample {i + 1} (Income: ${sample['Income']}, Ed: {sample['Education']}) -> Predicted: {label} (Distribution: {prob})")


if __name__ == "__main__":
    test_inference()
