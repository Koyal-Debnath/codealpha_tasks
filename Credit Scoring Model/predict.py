import pandas as pd
import joblib


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Apply identical feature engineering as training pipeline:
    - Household_Size: Estimate total family members (Single=1, Married=2 + Children)
    - Income_Per_Capita: Household income normalized by number of family members
    """
    df = data.copy()
    adults = df["Marital Status"].map({"Married": 2, "Single": 1}).fillna(1)
    df["Household_Size"] = adults + df["Number of Children"]
    df["Income_Per_Capita"] = df["Income"] / df["Household_Size"]
    return df


def get_choice(prompt: str, choices: list[str]) -> str:
    """Helper to prompt user and validate choice selection."""
    print(prompt)
    for idx, choice in enumerate(choices, 1):
        print(f"  {idx}. {choice}")

    while True:
        user_input = input("Select option (number or name): ").strip()

        # Check numeric selection
        if user_input.isdigit():
            val = int(user_input)
            if 1 <= val <= len(choices):
                return choices[val - 1]

        # Check exact or case-insensitive string match
        for choice in choices:
            if user_input.lower() == choice.lower():
                return choice

        print(f"Invalid selection. Please choose from 1 to {len(choices)}.")


def get_integer(prompt: str, min_val: int = 0, max_val: int = 150) -> int:
    """Helper to prompt user for an integer within a range."""
    while True:
        try:
            val = int(input(prompt).strip())
            if min_val <= val <= max_val:
                return val
            print(f"Value must be between {min_val} and {max_val}.")
        except ValueError:
            print("Please enter a valid whole number.")


def get_float(prompt: str, min_val: float = 0.0) -> float:
    """Helper to prompt user for a float value."""
    while True:
        try:
            val = float(input(prompt).strip())
            if val >= min_val:
                return val
            print(f"Value cannot be less than {min_val}.")
        except ValueError:
            print("Please enter a valid numeric amount.")


def main():
    print("\n" + "=" * 50)
    print("      CREDIT SCORING PREDICTION SYSTEM")
    print("=" * 50)

    # 1. Load artifacts
    try:
        model = joblib.load("credit_score_model.pkl")
        target_encoder = joblib.load("target_encoder.pkl")
    except FileNotFoundError as e:
        print(f"\n[ERROR] Model file not found: {e}. Please run 'python train.py' first.")
        return

    # 2. Gather user input
    print("\nPlease enter applicant details:\n")
    age = get_integer("Enter Age (18-100): ", 18, 100)
    gender = get_choice("Select Gender:", ["Male", "Female"])
    income = get_float("Enter Annual Income ($): ", 0.0)
    education = get_choice(
        "Select Education Level:",
        ["High School Diploma", "Associate's Degree", "Bachelor's Degree", "Master's Degree", "Doctorate"]
    )
    marital_status = get_choice("Select Marital Status:", ["Single", "Married"])
    children = get_integer("Enter Number of Children (0-15): ", 0, 15)
    home_ownership = get_choice("Select Home Ownership:", ["Owned", "Rented"])

    # 3. Create DataFrame matching raw feature schema
    raw_data = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Income": income,
        "Education": education,
        "Marital Status": marital_status,
        "Number of Children": children,
        "Home Ownership": home_ownership
    }])

    # 4. Apply Feature Engineering
    processed_data = engineer_features(raw_data)

    # 5. Predict class and probabilities
    prediction = model.predict(processed_data)
    probabilities = model.predict_proba(processed_data)[0]
    predicted_label = target_encoder.inverse_transform(prediction)[0]

    # 6. Display results
    print("\n" + "=" * 50)
    print("               PREDICTION RESULT")
    print("=" * 50)
    print(f"  PREDICTED CREDIT SCORE :  >>> {predicted_label.upper()} <<<")
    print("-" * 50)
    print("  Class Confidence Distribution:")
    for class_name, prob in zip(target_encoder.classes_, probabilities):
        bar = "█" * int(prob * 25)
        print(f"    • {class_name:<10}: {prob * 100:5.1f}%  {bar}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()