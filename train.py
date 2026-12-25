"""Train the educational arrhythmia classifier and export a browser-ready JSON model."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "arrhythmia_dataset.csv"
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)
FEATURES = [
    "heart_rate", "pr_interval", "qrs_duration", "qt_interval",
    "rr_variability", "st_elevation", "t_wave_inversion", "lf_hf_ratio",
]


def tree_to_dict(estimator):
    tree = estimator.tree_
    return {
        "feature": tree.feature.tolist(),
        "threshold": tree.threshold.tolist(),
        "children_left": tree.children_left.tolist(),
        "children_right": tree.children_right.tolist(),
        # Two entries per node: class 0 and class 1 proportions.
        "value": tree.value.reshape(-1).tolist(),
    }


def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")
    df = pd.read_csv(DATA)
    required = FEATURES + ["arrhythmia"]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df["arrhythmia"], errors="coerce")
    valid = X.notna().all(axis=1) & y.notna()
    X, y = X.loc[valid], y.loc[valid].astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("Target column 'arrhythmia' must contain both classes 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    model = RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=42, class_weight="balanced"
    )
    model.fit(X_train_s, y_train)
    predictions = model.predict(X_test_s)

    bundle = {"model": model, "scaler": scaler, "features": FEATURES}
    joblib.dump(bundle, MODEL_DIR / "arrhythmia_model.pkl")
    exported = {
        "features": FEATURES,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "n_classes": int(model.n_classes_),
        "classes": model.classes_.tolist(),
        "estimators": [tree_to_dict(est) for est in model.estimators_],
        "n_estimators": len(model.estimators_),
    }
    (MODEL_DIR / "model.json").write_text(
        json.dumps(exported, separators=(",", ":")), encoding="utf-8"
    )
    metrics = {
        "rows_used": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }
    (MODEL_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"Rows used: {len(X)} | train: {len(X_train)} | test: {len(X_test)}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(classification_report(y_test, predictions, digits=4, zero_division=0))
    print(f"Exported {len(model.estimators_)} trees to model/model.json")


if __name__ == "__main__":
    main()
