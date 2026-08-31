# Credit Scoring Model

## Project Overview

This project predicts an individual's creditworthiness using personal and financial attributes. Machine learning classification algorithms are trained to categorize credit scores into **High**, **Average**, and **Low**.

## Objective

The objective of this project is to build an end-to-end machine learning pipeline that can predict creditworthiness from demographic and financial data, implementing robust feature engineering, preprocessing pipelines, and standard evaluation metrics.

## Dataset

The dataset contains 164 records and 8 attributes:

* **Age**: Age of the applicant
* **Gender**: Male / Female
* **Income**: Annual income ($)
* **Education**: High School Diploma, Associate's Degree, Bachelor's Degree, Master's Degree, Doctorate
* **Marital Status**: Single / Married
* **Number of Children**: Count of dependent children
* **Home Ownership**: Owned / Rented
* **Credit Score** (*Target*): High / Average / Low

## Technologies Used

* **Python 3**
* **Pandas & NumPy**: Data processing and manipulation
* **Scikit-learn**: Preprocessing pipelines, classification models, and evaluation metrics
* **Joblib**: Model serialization and persistence

## Feature Engineering

Domain-specific financial and demographic features are engineered:

1. **`Household_Size`**: Approximates total family members:
   $$\text{Household Size} = (\text{Married: 2, Single: 1}) + \text{Number of Children}$$
2. **`Income_Per_Capita`**: Normalizes income across household dependents:
   $$\text{Income Per Capita} = \frac{\text{Income}}{\text{Household Size}}$$

## Machine Learning & Preprocessing Pipeline

Data preprocessing and model fitting are packaged into a unified Scikit-Learn `Pipeline`:

* **`ColumnTransformer`**:
  * Numerical features (`Age`, `Income`, `Number of Children`, `Household_Size`, `Income_Per_Capita`) scaled via `StandardScaler`.
  * Categorical features (`Gender`, `Education`, `Marital Status`, `Home Ownership`) encoded via `OneHotEncoder(handle_unknown="ignore")`.
* **Algorithms Implemented**:
  1. **Logistic Regression Pipeline** (`max_iter=1000`)
  2. **Random Forest Classifier Pipeline** (`n_estimators=100`)

## Model Evaluation

Models were evaluated on a 20% stratified test split:

### Logistic Regression
* **Accuracy**: 96.97%
* **Precision (Weighted)**: 97%
* **Recall (Weighted)**: 97%
* **F1-Score (Weighted)**: 97%
* **ROC-AUC (OVR)**: 1.00

### Random Forest Classifier *(Final Selected Model)*
* **Accuracy**: 96.97%
* **Precision (Weighted)**: 97%
* **Recall (Weighted)**: 97%
* **F1-Score (Weighted)**: 97%
* **ROC-AUC (OVR)**: 1.00

## Project Structure

```text
Credit Scoring Model/
│
├── dataset/
│   └── Credit Score Classification Dataset.csv
│
├── train.py                # Model training, feature engineering, and evaluation pipeline
├── predict.py              # Interactive CLI prediction tool
├── test_inference.py       # Automated inference test script
├── credit_score_model.pkl  # Serialized Scikit-Learn pipeline (transformers + model)
├── target_encoder.pkl      # Serialized target label encoder
└── README.md               # Project documentation
```

## How to Run

### 1. Install Dependencies

```bash
pip install pandas scikit-learn joblib
```

### 2. Train the Model

```bash
python train.py
```

### 3. Make Interactive Predictions

```bash
python predict.py
```

### 4. Run Automated Test Verification

```bash
python test_inference.py
```

## Note

The dataset used is a sample benchmark dataset. In real-world enterprise credit scoring, additional credit bureau records (e.g. debt repayment history, credit utilization ratios, past delinquencies) would be incorporated.
