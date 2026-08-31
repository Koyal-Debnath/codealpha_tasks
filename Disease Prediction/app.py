"""
Disease Prediction — Multi-Dataset Flask Application
Supports: Breast Cancer, Heart Disease, Diabetes
Algorithms: SVM, Logistic Regression, Random Forest, XGBoost
"""

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__, static_folder='static', template_folder='templates')

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR   = os.path.join(BASE_DIR, 'dataset')

# ─────────────────────────────────────────────────────────────────────────────
# Dataset Registry
# ─────────────────────────────────────────────────────────────────────────────

DATASET_CONFIGS = {
    "breast_cancer": {
        "label":       "Breast Cancer",
        "icon":        "🔬",
        "file":        "data.csv",
        "drop_cols":   ["id"],
        "target":      "diagnosis",
        "class_names": ["Benign", "Malignant"],
        "positive_label": "MALIGNANT",
        "negative_label": "BENIGN",
        "color_theme": "teal",
        "description": "UCI Wisconsin Breast Cancer — 30 tumour cell-nucleus features",
        "feature_groups": {
            "Mean Values":       lambda cols: [c for c in cols if c.endswith('_mean')],
            "Standard Errors":   lambda cols: [c for c in cols if c.endswith('_se')],
            "Worst Extremes":    lambda cols: [c for c in cols if c.endswith('_worst')]
        }
    },
    "heart": {
        "label":       "Heart Disease",
        "icon":        "❤️",
        "file":        "heart.csv",
        "drop_cols":   [],
        "target":      "target",
        "class_names": ["No Disease", "Heart Disease"],
        "positive_label": "HEART DISEASE",
        "negative_label": "NO DISEASE",
        "color_theme": "red",
        "description": "UCI Cleveland Heart Disease — 13 clinical & blood-test features",
        "feature_groups": {
            "Demographics":      lambda cols: [c for c in cols if c in ['age','sex']],
            "Clinical":          lambda cols: [c for c in cols if c in ['cp','trestbps','chol','fbs','restecg']],
            "Exercise & Vessel": lambda cols: [c for c in cols if c in ['thalach','exang','oldpeak','slope','ca','thal']]
        }
    },
    "diabetes": {
        "label":       "Diabetes",
        "icon":        "🩸",
        "file":        "diabetes.csv",
        "drop_cols":   [],
        "target":      "Outcome",
        "class_names": ["No Diabetes", "Diabetic"],
        "positive_label": "DIABETIC",
        "negative_label": "NO DIABETES",
        "color_theme": "purple",
        "description": "Pima Indians Diabetes (UCI) — 8 physiological & metabolic features",
        "feature_groups": {
            "Physiological": lambda cols: [c for c in cols if c in ['Pregnancies','Age','BMI','BloodPressure','SkinThickness']],
            "Lab Results":   lambda cols: [c for c in cols if c in ['Glucose','Insulin','DiabetesPedigreeFunction']]
        }
    }
}


# ─────────────────────────────────────────────────────────────────────────────
# Feature Metadata — labels, units, descriptions, normal ranges
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_META = {
    # ── Heart Disease ─────────────────────────────────────────────────────────
    "age": {
        "label": "Age",
        "unit": "years",
        "type": "numeric",
        "category": "Demographics",
        "description": "Patient age in years",
        "normal": "Adults: 18–77",
        "icon": "👤"
    },
    "sex": {
        "label": "Sex",
        "unit": "",
        "type": "categorical",
        "category": "Demographics",
        "description": "Biological sex of the patient",
        "options": {"0": "Female", "1": "Male"},
        "normal": "0 = Female, 1 = Male",
        "icon": "⚧"
    },
    "cp": {
        "label": "Chest Pain Type",
        "unit": "",
        "type": "categorical",
        "category": "Symptoms",
        "description": "Type of chest pain experienced",
        "options": {"0": "Typical Angina", "1": "Atypical Angina", "2": "Non-Anginal Pain", "3": "Asymptomatic"},
        "normal": "0–3 scale",
        "icon": "🫀"
    },
    "trestbps": {
        "label": "Resting Blood Pressure",
        "unit": "mmHg",
        "type": "numeric",
        "category": "Blood Pressure",
        "description": "Resting blood pressure measured on admission",
        "normal": "Normal: 90–120 mmHg",
        "icon": "🩺"
    },
    "chol": {
        "label": "Serum Cholesterol",
        "unit": "mg/dL",
        "type": "numeric",
        "category": "Blood Tests",
        "description": "Serum cholesterol level",
        "normal": "Normal: < 200 mg/dL, High: > 240 mg/dL",
        "icon": "🔬"
    },
    "fbs": {
        "label": "Fasting Blood Sugar",
        "unit": "",
        "type": "categorical",
        "category": "Blood Tests",
        "description": "Fasting blood sugar > 120 mg/dL",
        "options": {"0": "No (≤ 120 mg/dL)", "1": "Yes (> 120 mg/dL)"},
        "normal": "Normal fasting: 70–100 mg/dL",
        "icon": "🍬"
    },
    "restecg": {
        "label": "Resting ECG Results",
        "unit": "",
        "type": "categorical",
        "category": "Cardiac Tests",
        "description": "Resting electrocardiographic measurement results",
        "options": {"0": "Normal", "1": "ST-T Wave Abnormality", "2": "Left Ventricular Hypertrophy"},
        "normal": "0 = Normal",
        "icon": "📈"
    },
    "thalach": {
        "label": "Max Heart Rate",
        "unit": "bpm",
        "type": "numeric",
        "category": "Cardiac Tests",
        "description": "Maximum heart rate achieved during exercise",
        "normal": "Normal: 60–100 bpm at rest; 220−age during exercise",
        "icon": "💓"
    },
    "exang": {
        "label": "Exercise-Induced Angina",
        "unit": "",
        "type": "categorical",
        "category": "Symptoms",
        "description": "Chest pain triggered by physical activity",
        "options": {"0": "No", "1": "Yes"},
        "normal": "0 = No angina",
        "icon": "🏃"
    },
    "oldpeak": {
        "label": "ST Depression",
        "unit": "mm",
        "type": "numeric",
        "category": "Cardiac Tests",
        "description": "ST depression induced by exercise relative to rest",
        "normal": "Normal: < 1 mm depression",
        "icon": "📉"
    },
    "slope": {
        "label": "ST Segment Slope",
        "unit": "",
        "type": "categorical",
        "category": "Cardiac Tests",
        "description": "Slope of the peak exercise ST segment",
        "options": {"0": "Upsloping", "1": "Flat", "2": "Downsloping"},
        "normal": "0 = Upsloping (normal)",
        "icon": "📊"
    },
    "ca": {
        "label": "Major Vessels",
        "unit": "vessels",
        "type": "numeric",
        "category": "Imaging",
        "description": "Number of major vessels coloured by fluoroscopy (0–3)",
        "normal": "0 = No blocked vessels",
        "icon": "🫁"
    },
    "thal": {
        "label": "Thalassemia",
        "unit": "",
        "type": "categorical",
        "category": "Blood Tests",
        "description": "Type of thalassemia (blood disorder)",
        "options": {"0": "Normal", "1": "Fixed Defect", "2": "Reversable Defect"},
        "normal": "0 = Normal",
        "icon": "🩸"
    },

    # ── Diabetes ──────────────────────────────────────────────────────────────
    "Pregnancies": {
        "label": "Pregnancies",
        "unit": "count",
        "type": "numeric",
        "category": "Demographics",
        "description": "Number of times pregnant",
        "normal": "Range: 0–17",
        "icon": "🤰"
    },
    "Glucose": {
        "label": "Plasma Glucose",
        "unit": "mg/dL",
        "type": "numeric",
        "category": "Blood Tests",
        "description": "Plasma glucose concentration (2-hour oral glucose tolerance test)",
        "normal": "Normal: 70–140 mg/dL; Diabetic: > 200 mg/dL",
        "icon": "🍬"
    },
    "BloodPressure": {
        "label": "Diastolic Blood Pressure",
        "unit": "mmHg",
        "type": "numeric",
        "category": "Blood Pressure",
        "description": "Diastolic blood pressure",
        "normal": "Normal: 60–80 mmHg",
        "icon": "🩺"
    },
    "SkinThickness": {
        "label": "Skin Fold Thickness",
        "unit": "mm",
        "type": "numeric",
        "category": "Physical",
        "description": "Triceps skin fold thickness (body fat indicator)",
        "normal": "Normal: 10–30 mm",
        "icon": "📏"
    },
    "Insulin": {
        "label": "Serum Insulin",
        "unit": "μU/mL",
        "type": "numeric",
        "category": "Blood Tests",
        "description": "2-Hour serum insulin level",
        "normal": "Normal: 16–166 μU/mL",
        "icon": "💉"
    },
    "BMI": {
        "label": "Body Mass Index",
        "unit": "kg/m²",
        "type": "numeric",
        "category": "Physical",
        "description": "Body Mass Index = weight / height²",
        "normal": "Normal: 18.5–24.9; Obese: ≥ 30",
        "icon": "⚖️"
    },
    "DiabetesPedigreeFunction": {
        "label": "Diabetes Pedigree",
        "unit": "score",
        "type": "numeric",
        "category": "Genetics",
        "description": "Diabetes pedigree function (genetic risk score based on family history)",
        "normal": "Range: 0.08–2.42",
        "icon": "🧬"
    },
    "Age": {
        "label": "Age",
        "unit": "years",
        "type": "numeric",
        "category": "Demographics",
        "description": "Patient age in years",
        "normal": "Range: 21–81",
        "icon": "👤"
    },

    # ── Breast Cancer — Mean Values ───────────────────────────────────────────
    "radius_mean": {
        "label": "Mean Radius",
        "unit": "mm",
        "type": "numeric",
        "category": "Cell Nucleus — Mean",
        "description": "Mean of distances from center to perimeter points",
        "normal": "Benign: ~12 mm; Malignant: ~17 mm",
        "icon": "⭕"
    },
    "texture_mean": {
        "label": "Mean Texture",
        "unit": "SD",
        "type": "numeric",
        "category": "Cell Nucleus — Mean",
        "description": "Standard deviation of grey-scale values (surface roughness)",
        "normal": "Benign: ~17; Malignant: ~21",
        "icon": "🔳"
    },
    "perimeter_mean": {
        "label": "Mean Perimeter",
        "unit": "mm",
        "type": "numeric",
        "category": "Cell Nucleus — Mean",
        "description": "Mean perimeter of the cell nucleus",
        "normal": "Benign: ~78 mm; Malignant: ~115 mm",
        "icon": "📐"
    },
    "area_mean": {
        "label": "Mean Area",
        "unit": "mm²",
        "type": "numeric",
        "category": "Cell Nucleus — Mean",
        "description": "Mean area of the cell nucleus",
        "normal": "Benign: ~462 mm²; Malignant: ~978 mm²",
        "icon": "⬛"
    },
    "smoothness_mean": {
        "label": "Mean Smoothness",
        "unit": "",
        "type": "numeric",
        "category": "Cell Nucleus — Mean",
        "description": "Mean local variation in radius lengths",
        "normal": "Range: 0.05–0.16",
        "icon": "〰️"
    },
    "compactness_mean": {
        "label": "Mean Compactness",
        "unit": "",
        "type": "numeric",
        "category": "Cell Nucleus — Mean",
        "description": "Mean compactness = (perimeter² / area − 1.0)",
        "normal": "Range: 0.02–0.35",
        "icon": "🔵"
    },
    "concavity_mean": {
        "label": "Mean Concavity",
        "unit": "",
        "type": "numeric",
        "category": "Cell Nucleus — Mean",
        "description": "Mean severity of concave portions of the contour",
        "normal": "Benign: ~0.09; Malignant: ~0.16",
        "icon": "🌙"
    },
    "concave points_mean": {
        "label": "Mean Concave Points",
        "unit": "",
        "type": "numeric",
        "category": "Cell Nucleus — Mean",
        "description": "Mean number of concave portions of the contour",
        "normal": "Benign: ~0.05; Malignant: ~0.09",
        "icon": "📍"
    },
    "symmetry_mean": {
        "label": "Mean Symmetry",
        "unit": "",
        "type": "numeric",
        "category": "Cell Nucleus — Mean",
        "description": "Mean symmetry of the cell nucleus",
        "normal": "Range: 0.11–0.30",
        "icon": "⚖️"
    },
    "fractal_dimension_mean": {
        "label": "Mean Fractal Dim.",
        "unit": "",
        "type": "numeric",
        "category": "Cell Nucleus — Mean",
        "description": "Mean fractal dimension (coastline approximation − 1)",
        "normal": "Range: 0.05–0.10",
        "icon": "🌀"
    },
}

# Add SE and Worst versions of breast cancer features automatically
_BC_BASE_FEATURES = [
    ("radius", "Radius", "mm", "⭕"),
    ("texture", "Texture", "SD", "🔳"),
    ("perimeter", "Perimeter", "mm", "📐"),
    ("area", "Area", "mm²", "⬛"),
    ("smoothness", "Smoothness", "", "〰️"),
    ("compactness", "Compactness", "", "🔵"),
    ("concavity", "Concavity", "", "🌙"),
    ("concave points", "Concave Points", "", "📍"),
    ("symmetry", "Symmetry", "", "⚖️"),
    ("fractal_dimension", "Fractal Dim.", "", "🌀"),
]
for _feat, _name, _unit, _icon in _BC_BASE_FEATURES:
    _key_se = f"{_feat}_se"
    _key_worst = f"{_feat}_worst"
    if _key_se not in FEATURE_META:
        FEATURE_META[_key_se] = {
            "label": f"{_name} (SE)",
            "unit": _unit,
            "type": "numeric",
            "category": "Cell Nucleus — Standard Errors",
            "description": f"Standard error of {_name.lower()} measurements across cells",
            "normal": "Lower SE = more uniform cells",
            "icon": _icon,
        }
    if _key_worst not in FEATURE_META:
        FEATURE_META[_key_worst] = {
            "label": f"Worst {_name}",
            "unit": _unit,
            "type": "numeric",
            "category": "Cell Nucleus — Worst Values",
            "description": f"Largest (worst) {_name.lower()} value among the top 3 cells",
            "normal": "Higher worst values indicate malignancy",
            "icon": _icon,
        }


def load_registry():
    """Load all datasets and their trained models into a registry dict."""
    registry = {}
    for key, cfg in DATASET_CONFIGS.items():
        model_dir = os.path.join(MODELS_DIR, key)
        data_file = os.path.join(DATA_DIR, cfg["file"])

        if not os.path.isdir(model_dir) or not os.path.exists(data_file):
            print(f"[WARN] Skipping {key}: models or data file missing.")
            continue

        # Load models
        svm = joblib.load(os.path.join(model_dir, "svm.pkl"))
        lr  = joblib.load(os.path.join(model_dir, "lr.pkl"))
        rf  = joblib.load(os.path.join(model_dir, "rf.pkl"))
        xgb = joblib.load(os.path.join(model_dir, "xgb.pkl"))
        scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
        le     = joblib.load(os.path.join(model_dir, "label_encoder.pkl"))

        # Load dataframe
        df = pd.read_csv(data_file)
        unnamed_cols = [c for c in df.columns if c.startswith("Unnamed")]
        if unnamed_cols:
            df = df.drop(columns=unnamed_cols)
        for col in cfg["drop_cols"]:
            if col in df.columns:
                df = df.drop(columns=[col])

        X = df.drop(columns=[cfg["target"]])
        y_raw = df[cfg["target"]]
        features = list(X.columns)

        # Build feature groups
        groups = {}
        for group_name, selector in cfg["feature_groups"].items():
            selected = selector(features)
            if selected:
                groups[group_name] = selected

        # If a feature wasn't assigned to any group, add to "Other"
        assigned = set(f for g in groups.values() for f in g)
        other = [f for f in features if f not in assigned]
        if other:
            groups["Other"] = other

        # Compute stats
        stats = X.describe().to_dict()

        # Positive/negative label index in LabelEncoder
        # For Breast Cancer: B=0, M=1 (LabelEncoder alphabetical)
        # For Heart/Diabetes: 0=negative, 1=positive
        le_classes = list(le.classes_)

        # Build presets: positive (disease), negative (no disease), average
        y_encoded = le.transform(y_raw) if y_raw.dtype == object else y_raw.values
        pos_mask = (y_encoded == 1)
        neg_mask = (y_encoded == 0)

        pos_sample = X[pos_mask].iloc[0].to_dict() if pos_mask.any() else X.mean().to_dict()
        neg_sample = X[neg_mask].iloc[0].to_dict() if neg_mask.any() else X.mean().to_dict()
        avg_sample = X.mean().to_dict()

        registry[key] = {
            "config":      cfg,
            "models":      {"SVM": svm, "Logistic Regression": lr, "Random Forest": rf, "XGBoost": xgb},
            "scaler":      scaler,
            "label_encoder": le,
            "features":    features,
            "groups":      groups,
            "stats":       stats,
            "presets":     {"positive": pos_sample, "negative": neg_sample, "average": avg_sample},
            "X":           X,
            "y_raw":       y_raw,
        }
        print(f"[OK] Loaded {key}: {len(features)} features, {len(df)} samples")

    return registry


REGISTRY = load_registry()


def get_benchmark_metrics(key):
    """Compute benchmark metrics lazily from saved model files."""
    entry = REGISTRY.get(key)
    if not entry:
        return {}
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

    X = entry["X"]
    y_raw = entry["y_raw"]
    le = entry["label_encoder"]
    scaler = entry["scaler"]
    cfg = entry["config"]

    # Always encode through LabelEncoder so string targets (e.g. 'B'/'M') are handled
    try:
        y = le.transform(y_raw)
    except Exception:
        y = y_raw.values.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_test_scaled = scaler.transform(X_test)

    results = {}
    for name, model in entry["models"].items():
        te_X = X_test_scaled if name in ("SVM", "Logistic Regression") else X_test
        y_pred = model.predict(te_X)
        y_prob = model.predict_proba(te_X)[:, 1]
        results[name] = {
            "accuracy":  round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall":    round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1":        round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "auc":       round(float(roc_auc_score(y_test, y_prob)), 4),
        }
    return results


# Cache benchmarks at startup
BENCHMARKS = {key: get_benchmark_metrics(key) for key in REGISTRY}


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/')
def home():
    datasets_info = {
        key: {
            "label":       entry["config"]["label"],
            "icon":        entry["config"]["icon"],
            "color_theme": entry["config"]["color_theme"],
            "description": entry["config"]["description"],
            "n_features":  len(entry["features"]),
            "positive_label": entry["config"]["positive_label"],
            "negative_label": entry["config"]["negative_label"],
        }
        for key, entry in REGISTRY.items()
    }
    return render_template('index.html', datasets=datasets_info)


@app.route('/api/metadata/<dataset_key>', methods=['GET'])
def get_metadata(dataset_key):
    entry = REGISTRY.get(dataset_key)
    if not entry:
        return jsonify({"error": f"Dataset '{dataset_key}' not found"}), 404

    # Build per-feature metadata for only the features in this dataset
    feature_meta_for_dataset = {
        f: FEATURE_META.get(f, {
            "label":       f.replace("_", " ").title(),
            "unit":        "",
            "type":        "numeric",
            "description": f,
            "normal":      "",
            "icon":        "🔢"
        })
        for f in entry["features"]
    }

    return jsonify({
        "key":          dataset_key,
        "label":        entry["config"]["label"],
        "icon":         entry["config"]["icon"],
        "color_theme":  entry["config"]["color_theme"],
        "class_names":  entry["config"]["class_names"],
        "positive_label": entry["config"]["positive_label"],
        "negative_label": entry["config"]["negative_label"],
        "features":     entry["features"],
        "groups":       {k: v for k, v in entry["groups"].items()},
        "stats":        entry["stats"],
        "benchmarks":   BENCHMARKS.get(dataset_key, {}),
        "presets":      entry["presets"],
        "feature_meta": feature_meta_for_dataset,
    })


@app.route('/api/predict/<dataset_key>', methods=['POST'])
def predict(dataset_key):
    entry = REGISTRY.get(dataset_key)
    if not entry:
        return jsonify({"status": "error", "message": f"Dataset '{dataset_key}' not found"}), 404

    try:
        data = request.get_json()
        avg = entry["presets"]["average"]
        features = entry["features"]

        input_values = [float(data.get(f, avg.get(f, 0))) for f in features]
        raw_arr = np.array(input_values).reshape(1, -1)
        raw_df  = pd.DataFrame(raw_arr, columns=features)
        scaled_arr = entry["scaler"].transform(raw_df)

        models = entry["models"]
        cfg    = entry["config"]

        def run_model(name):
            model = models[name]
            inp = scaled_arr if name in ("SVM", "Logistic Regression") else raw_df
            pred = model.predict(inp)[0]
            prob = model.predict_proba(inp)[0]
            label = cfg["positive_label"] if int(pred) == 1 else cfg["negative_label"]
            return {
                "diagnosis":      label,
                "positive_prob":  round(float(prob[1] * 100), 2),
                "negative_prob":  round(float(prob[0] * 100), 2),
            }

        model_results = {name: run_model(name) for name in models}

        # Primary: SVM
        svm_res = model_results["SVM"]
        final_class = svm_res["diagnosis"]
        confidence  = round(max(svm_res["positive_prob"], svm_res["negative_prob"]), 2)

        return jsonify({
            "status":          "success",
            "dataset":         dataset_key,
            "diagnosis":       final_class,
            "confidence":      confidence,
            "positive_prob":   svm_res["positive_prob"],
            "negative_prob":   svm_res["negative_prob"],
            "positive_label":  cfg["positive_label"],
            "negative_label":  cfg["negative_label"],
            "models":          model_results,
        })

    except Exception as e:
        import traceback
        return jsonify({"status": "error", "message": str(e),
                        "traceback": traceback.format_exc()}), 400


# Legacy route — maps to breast cancer
@app.route('/api/predict', methods=['POST'])
def predict_legacy():
    return predict("breast_cancer")


# ─────────────────────────────────────────────────────────────────────────────
# Launch
# ─────────────────────────────────────────────────────────────────────────────

import webbrowser
from threading import Timer

def open_browser():
    webbrowser.open("http://127.0.0.1:5050")

if __name__ == '__main__':
    print("\n" + "="*60)
    print("  Disease Prediction AI — Multi-Dataset Server")
    print(f"  Loaded datasets: {list(REGISTRY.keys())}")
    print(f"  URL: http://127.0.0.1:5050")
    print("="*60 + "\n")
    Timer(1.2, open_browser).start()
    app.run(debug=True, port=5050)
