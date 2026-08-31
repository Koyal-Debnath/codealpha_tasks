import pandas as pd
import joblib
import json
import os
import subprocess
import sys

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Generate domain-specific financial & demographic features:
    - Household_Size: Estimate total family members (Single=1, Married=2 + Children)
    - Income_Per_Capita: Household income normalized by number of family members
    """
    df = data.copy()
    adults = df["Marital Status"].map({"Married": 2, "Single": 1}).fillna(1)
    df["Household_Size"] = adults + df["Number of Children"]
    df["Income_Per_Capita"] = df["Income"] / df["Household_Size"]
    return df


def save_model_comparison_chart(metrics: dict, output_path: str) -> None:
    """Create a side-by-side accuracy and ROC-AUC graph for trained models."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    chart_width = 900
    chart_height = 520
    left = 92
    top = 82
    plot_width = 720
    plot_height = 310
    baseline = top + plot_height
    model_names = list(metrics.keys())
    group_centers = [260, 610]
    bar_width = 58
    bar_gap = 16

    bars = []
    for model_name, center in zip(model_names, group_centers):
        accuracy = metrics[model_name]["accuracy"]
        roc_auc = metrics[model_name]["roc_auc"]
        for label, value, color, offset in [
            ("Accuracy", accuracy, "#059669", -(bar_width + bar_gap) / 2),
            ("ROC-AUC", roc_auc, "#4f46e5", (bar_width + bar_gap) / 2),
        ]:
            height = value * plot_height
            x = center + offset - (bar_width / 2)
            y = baseline - height
            bars.append(
                f"""
                <rect x="{x:.1f}" y="{y:.1f}" width="{bar_width}" height="{height:.1f}" rx="8" fill="{color}" />
                <text x="{x + bar_width / 2:.1f}" y="{y - 10:.1f}" text-anchor="middle" class="value">{value:.3f}</text>
                """
            )

    grid_lines = []
    for tick in [0, 0.25, 0.5, 0.75, 1.0]:
        y = baseline - (tick * plot_height)
        grid_lines.append(
            f"""
            <line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" class="grid" />
            <text x="{left - 18}" y="{y + 5:.1f}" text-anchor="end" class="axis-label">{tick:.2f}</text>
            """
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {chart_width} {chart_height}" role="img" aria-label="Logistic Regression and Random Forest model comparison chart">
    <style>
        .title {{ font: 700 26px Arial, sans-serif; fill: #0f172a; }}
        .subtitle {{ font: 500 14px Arial, sans-serif; fill: #64748b; }}
        .axis-label {{ font: 600 12px Arial, sans-serif; fill: #64748b; }}
        .model-label {{ font: 700 16px Arial, sans-serif; fill: #0f172a; }}
        .value {{ font: 700 13px Arial, sans-serif; fill: #0f172a; }}
        .legend {{ font: 700 13px Arial, sans-serif; fill: #334155; }}
        .grid {{ stroke: #cbd5e1; stroke-width: 1; stroke-dasharray: 5 6; }}
        .axis {{ stroke: #94a3b8; stroke-width: 2; }}
    </style>
    <rect width="100%" height="100%" rx="18" fill="#ffffff" />
    <text x="{left}" y="40" class="title">Logistic Regression vs Random Forest</text>
    <text x="{left}" y="64" class="subtitle">Accuracy and multi-class ROC-AUC from the latest training run</text>
    {''.join(grid_lines)}
    <line x1="{left}" y1="{baseline}" x2="{left + plot_width}" y2="{baseline}" class="axis" />
    <line x1="{left}" y1="{top}" x2="{left}" y2="{baseline}" class="axis" />
    {''.join(bars)}
    <text x="{group_centers[0]}" y="{baseline + 38}" text-anchor="middle" class="model-label">Logistic Regression</text>
    <text x="{group_centers[1]}" y="{baseline + 38}" text-anchor="middle" class="model-label">Random Forest</text>
    <rect x="610" y="38" width="16" height="16" rx="4" fill="#059669" />
    <text x="634" y="51" class="legend">Accuracy</text>
    <rect x="714" y="38" width="16" height="16" rx="4" fill="#4f46e5" />
    <text x="738" y="51" class="legend">ROC-AUC</text>
</svg>
"""

    with open(output_path, "w", encoding="utf-8") as chart_file:
        chart_file.write(svg)


def save_confusion_matrix_chart(y_true, y_pred, class_names, output_path: str) -> None:
    """Create a confusion matrix heatmap as an SVG chart."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    matrix = confusion_matrix(y_true, y_pred)
    max_value = matrix.max() if matrix.size else 1
    width = 760
    height = 620
    cell_size = 112
    left = 190
    top = 120

    cells = []
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            intensity = value / max_value if max_value else 0
            blue = int(245 - (155 * intensity))
            green = int(248 - (96 * intensity))
            red = int(239 - (205 * intensity))
            fill = f"rgb({red},{green},{blue})"
            x = left + col_index * cell_size
            y = top + row_index * cell_size
            text_color = "#ffffff" if intensity > 0.55 else "#0f172a"
            cells.append(
                f"""
                <rect x="{x}" y="{y}" width="{cell_size}" height="{cell_size}" fill="{fill}" stroke="#ffffff" stroke-width="3" />
                <text x="{x + cell_size / 2}" y="{y + cell_size / 2 + 7}" text-anchor="middle" class="cell-value" fill="{text_color}">{value}</text>
                """
            )

    labels = []
    for index, class_name in enumerate(class_names):
        center = left + index * cell_size + cell_size / 2
        labels.append(f'<text x="{center}" y="{top - 18}" text-anchor="middle" class="tick-label">{class_name}</text>')
        labels.append(f'<text x="{left - 20}" y="{top + index * cell_size + cell_size / 2 + 5}" text-anchor="end" class="tick-label">{class_name}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Confusion matrix chart">
    <style>
        .title {{ font: 700 26px Arial, sans-serif; fill: #0f172a; }}
        .subtitle {{ font: 500 14px Arial, sans-serif; fill: #64748b; }}
        .axis-title {{ font: 700 15px Arial, sans-serif; fill: #334155; }}
        .tick-label {{ font: 700 13px Arial, sans-serif; fill: #334155; }}
        .cell-value {{ font: 800 24px Arial, sans-serif; }}
    </style>
    <rect width="100%" height="100%" rx="18" fill="#ffffff" />
    <text x="70" y="48" class="title">Confusion Matrix</text>
    <text x="70" y="74" class="subtitle">Random Forest predictions on the test split</text>
    <text x="{left + (len(class_names) * cell_size) / 2}" y="{top + len(class_names) * cell_size + 58}" text-anchor="middle" class="axis-title">Predicted</text>
    <text x="52" y="{top + (len(class_names) * cell_size) / 2}" text-anchor="middle" class="axis-title" transform="rotate(-90 52 {top + (len(class_names) * cell_size) / 2})">Actual</text>
    {''.join(labels)}
    {''.join(cells)}
</svg>
"""

    with open(output_path, "w", encoding="utf-8") as chart_file:
        chart_file.write(svg)


def clean_feature_name(feature_name: str) -> str:
    return (
        feature_name
        .replace("num__", "")
        .replace("cat__", "")
        .replace("_", " ")
    )


def save_feature_importance_chart(pipeline: Pipeline, output_path: str, top_n: int = 10) -> None:
    """Create a top feature importance SVG chart for the Random Forest model."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["classifier"].feature_importances_
    ranked_features = sorted(
        zip(feature_names, importances),
        key=lambda item: item[1],
        reverse=True,
    )[:top_n]

    width = 900
    height = 620
    left = 270
    top = 100
    bar_area_width = 540
    bar_height = 28
    row_gap = 18
    max_importance = max(value for _, value in ranked_features) if ranked_features else 1

    bars = []
    for index, (feature_name, importance) in enumerate(ranked_features):
        y = top + index * (bar_height + row_gap)
        bar_width = (importance / max_importance) * bar_area_width if max_importance else 0
        label = clean_feature_name(feature_name)
        bars.append(
            f"""
            <text x="{left - 18}" y="{y + 20}" text-anchor="end" class="feature-label">{label}</text>
            <rect x="{left}" y="{y}" width="{bar_width:.1f}" height="{bar_height}" rx="5" fill="#2563eb" />
            <text x="{left + bar_width + 10:.1f}" y="{y + 20}" class="value-label">{importance:.3f}</text>
            """
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Top feature importances chart">
    <style>
        .title {{ font: 700 26px Arial, sans-serif; fill: #0f172a; }}
        .subtitle {{ font: 500 14px Arial, sans-serif; fill: #64748b; }}
        .feature-label {{ font: 700 13px Arial, sans-serif; fill: #334155; }}
        .value-label {{ font: 700 12px Arial, sans-serif; fill: #0f172a; }}
        .axis {{ stroke: #94a3b8; stroke-width: 2; }}
    </style>
    <rect width="100%" height="100%" rx="18" fill="#ffffff" />
    <text x="70" y="48" class="title">Top {top_n} Feature Importances</text>
    <text x="70" y="74" class="subtitle">Most influential Random Forest inputs</text>
    <line x1="{left}" y1="{top - 16}" x2="{left}" y2="{top + top_n * (bar_height + row_gap) - row_gap + 10}" class="axis" />
    {''.join(bars)}
</svg>
"""

    with open(output_path, "w", encoding="utf-8") as chart_file:
        chart_file.write(svg)


def save_roc_curve_chart(y_true, probabilities, class_names, output_path: str) -> None:
    """Create a one-vs-rest ROC curve SVG chart."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    class_indexes = list(range(len(class_names)))
    y_binary = label_binarize(y_true, classes=class_indexes)
    width = 760
    height = 620
    left = 95
    top = 82
    plot_width = 520
    plot_height = 390
    colors = ["#4f46e5", "#059669", "#dc2626", "#d97706"]

    curves = []
    legends = []
    for index, class_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_binary[:, index], probabilities[:, index])
        roc_auc = auc(fpr, tpr)
        points = []
        for x_value, y_value in zip(fpr, tpr):
            x = left + x_value * plot_width
            y = top + plot_height - y_value * plot_height
            points.append(f"{x:.1f},{y:.1f}")
        color = colors[index % len(colors)]
        curves.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" />')
        legend_y = top + 20 + index * 28
        legends.append(f'<rect x="640" y="{legend_y - 12}" width="14" height="14" rx="3" fill="{color}" />')
        legends.append(f'<text x="662" y="{legend_y}" class="legend">{class_name} AUC {roc_auc:.3f}</text>')

    grid_lines = []
    for tick in [0, 0.25, 0.5, 0.75, 1.0]:
        x = left + tick * plot_width
        y = top + plot_height - tick * plot_height
        grid_lines.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_height}" class="grid" />')
        grid_lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" class="grid" />')
        grid_lines.append(f'<text x="{x:.1f}" y="{top + plot_height + 24}" text-anchor="middle" class="tick-label">{tick:.2f}</text>')
        grid_lines.append(f'<text x="{left - 18}" y="{y + 5:.1f}" text-anchor="end" class="tick-label">{tick:.2f}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="ROC curve chart">
    <style>
        .title {{ font: 700 26px Arial, sans-serif; fill: #0f172a; }}
        .subtitle {{ font: 500 14px Arial, sans-serif; fill: #64748b; }}
        .axis-title {{ font: 700 14px Arial, sans-serif; fill: #334155; }}
        .tick-label {{ font: 600 12px Arial, sans-serif; fill: #64748b; }}
        .legend {{ font: 700 13px Arial, sans-serif; fill: #334155; }}
        .grid {{ stroke: #e2e8f0; stroke-width: 1; }}
        .axis {{ stroke: #94a3b8; stroke-width: 2; }}
        .baseline {{ stroke: #94a3b8; stroke-width: 2; stroke-dasharray: 7 7; }}
    </style>
    <rect width="100%" height="100%" rx="18" fill="#ffffff" />
    <text x="70" y="42" class="title">ROC Curve</text>
    <text x="70" y="66" class="subtitle">One-vs-rest Random Forest classification performance</text>
    {''.join(grid_lines)}
    <line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" class="axis" />
    <line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" class="axis" />
    <line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top}" class="baseline" />
    {''.join(curves)}
    {''.join(legends)}
    <text x="{left + plot_width / 2}" y="{top + plot_height + 58}" text-anchor="middle" class="axis-title">False Positive Rate</text>
    <text x="30" y="{top + plot_height / 2}" text-anchor="middle" class="axis-title" transform="rotate(-90 30 {top + plot_height / 2})">True Positive Rate</text>
</svg>
"""

    with open(output_path, "w", encoding="utf-8") as chart_file:
        chart_file.write(svg)


def save_training_metrics(metrics: dict, target_encoder: LabelEncoder, dataset_records: int, output_path: str) -> None:
    best_model_name = "Random Forest"
    payload = {
        "best_model": best_model_name,
        "models": metrics,
        "dataset_records": dataset_records,
        "target_classes": target_encoder.classes_.tolist(),
        "chart_path": "img/model_comparison.svg",
        "chart_paths": {
            "model_comparison": "img/model_comparison.svg",
            "confusion_matrix": "img/confusion_matrix.svg",
            "feature_importance": "img/feature_importance.svg",
            "roc_curve": "img/roc_curve.svg",
        },
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as metrics_file:
        json.dump(payload, metrics_file, indent=2)


def launch_web_app() -> None:
    """Start the Flask app so app.py can open the browser dashboard."""
    print("\n[INFO] Starting dashboard at http://127.0.0.1:5000 ...")
    subprocess.Popen([sys.executable, "app.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    # Load dataset
    df = pd.read_csv("dataset/Credit Score Classification Dataset.csv")

    # Apply Feature Engineering
    df = engineer_features(df)

    # Encode Target Variable (Credit Score: High, Average, Low)
    target_encoder = LabelEncoder()
    df["Credit Score"] = target_encoder.fit_transform(df["Credit Score"])

    # Separate features and target
    X = df.drop("Credit Score", axis=1)
    y = df["Credit Score"]

    # Define feature groups
    categorical_features = ["Gender", "Education", "Marital Status", "Home Ownership"]
    numerical_features = ["Age", "Income", "Number of Children", "Household_Size", "Income_Per_Capita"]

    # Preprocessing ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    # Split dataset (80% train, 20% test with stratified sampling)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # -----------------------------
    # 1. Logistic Regression Pipeline
    # -----------------------------
    logistic_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    logistic_pipeline.fit(X_train, y_train)
    logistic_pred = logistic_pipeline.predict(X_test)
    logistic_prob = logistic_pipeline.predict_proba(X_test)
    logistic_accuracy = accuracy_score(y_test, logistic_pred)
    logistic_roc_auc = roc_auc_score(y_test, logistic_prob, multi_class="ovr")
    logistic_precision = precision_score(y_test, logistic_pred, average="weighted", zero_division=0)
    logistic_recall = recall_score(y_test, logistic_pred, average="weighted", zero_division=0)
    logistic_f1 = f1_score(y_test, logistic_pred, average="weighted", zero_division=0)

    print("\n" + "=" * 40)
    print("      LOGISTIC REGRESSION EVALUATION")
    print("=" * 40)
    print(f"Accuracy:  {logistic_accuracy:.4f}")
    print(f"ROC-AUC:   {logistic_roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, logistic_pred, target_names=target_encoder.classes_))

    # -----------------------------
    # 2. Random Forest Pipeline
    # -----------------------------
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )

    rf_pipeline.fit(X_train, y_train)
    rf_pred = rf_pipeline.predict(X_test)
    rf_prob = rf_pipeline.predict_proba(X_test)
    rf_accuracy = accuracy_score(y_test, rf_pred)
    rf_roc_auc = roc_auc_score(y_test, rf_prob, multi_class="ovr")
    rf_precision = precision_score(y_test, rf_pred, average="weighted", zero_division=0)
    rf_recall = recall_score(y_test, rf_pred, average="weighted", zero_division=0)
    rf_f1 = f1_score(y_test, rf_pred, average="weighted", zero_division=0)

    print("\n" + "=" * 40)
    print("       RANDOM FOREST EVALUATION")
    print("=" * 40)
    print(f"Accuracy:  {rf_accuracy:.4f}")
    print(f"ROC-AUC:   {rf_roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, rf_pred, target_names=target_encoder.classes_))

    # Save the best performing pipeline model (Random Forest)
    joblib.dump(rf_pipeline, "credit_score_model.pkl")
    joblib.dump(target_encoder, "target_encoder.pkl")

    model_metrics = {
        "Logistic Regression": {
            "accuracy": round(float(logistic_accuracy), 4),
            "roc_auc": round(float(logistic_roc_auc), 4),
            "precision": round(float(logistic_precision), 4),
            "recall": round(float(logistic_recall), 4),
            "f1_score": round(float(logistic_f1), 4),
        },
        "Random Forest": {
            "accuracy": round(float(rf_accuracy), 4),
            "roc_auc": round(float(rf_roc_auc), 4),
            "precision": round(float(rf_precision), 4),
            "recall": round(float(rf_recall), 4),
            "f1_score": round(float(rf_f1), 4),
        },
    }
    save_model_comparison_chart(model_metrics, "static/img/model_comparison.svg")
    save_confusion_matrix_chart(y_test, rf_pred, target_encoder.classes_, "static/img/confusion_matrix.svg")
    save_feature_importance_chart(rf_pipeline, "static/img/feature_importance.svg")
    save_roc_curve_chart(y_test, rf_prob, target_encoder.classes_, "static/img/roc_curve.svg")
    save_training_metrics(model_metrics, target_encoder, len(df), "static/model_metrics.json")

    print("\n[SUCCESS] Best model pipeline & target encoder successfully saved!")
    print("[SUCCESS] Model comparison graph saved to static/img/model_comparison.svg")
    print("[SUCCESS] Confusion matrix graph saved to static/img/confusion_matrix.svg")
    print("[SUCCESS] Feature importance graph saved to static/img/feature_importance.svg")
    print("[SUCCESS] ROC curve graph saved to static/img/roc_curve.svg")
    launch_web_app()


if __name__ == "__main__":
    main()
