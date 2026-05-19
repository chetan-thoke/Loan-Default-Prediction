print("🔥 FILE EXECUTED SUCCESSFULLY")

import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

# ✅ FIXED IMPORT (important)
from src.preprocess import build_preprocessor


def main():
    print("✅ MAIN FUNCTION STARTED")
    print("📂 Running file path:", os.path.abspath(__file__))

    # Load data
    try:
        df = pd.read_csv("data/Loan_default.csv")
        print("✅ Data loaded:", df.shape)
    except Exception as e:
        print("❌ Error loading data:", e)
        return

    # Drop unnecessary column
    if "LoanID" in df.columns:
        df.drop(columns=["LoanID"], inplace=True)

    # Features and target
    X = df.drop("Default", axis=1)
    y = df["Default"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        stratify=y,
        test_size=0.2,
        random_state=42
    )

    print("✅ Data split done")

    # Preprocessor
    preprocessor = build_preprocessor()

    # Models
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42
        ),
        "GradientBoosting": GradientBoostingClassifier(
            random_state=42
        )
    }

    best_score = 0
    best_pipeline = None
    best_model_name = None

    # Training loop
    for name, model in models.items():
        print(f"\n🔍 Training: {name}")

        pipeline = ImbPipeline([
            ("preprocessing", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("model", model)
        ])

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=5,
            scoring="roc_auc"
        )

        mean_score = scores.mean()
        print(f"📊 {name} ROC-AUC: {mean_score:.4f}")

        if mean_score > best_score:
            best_score = mean_score
            best_model_name = name
            best_pipeline = pipeline

    print(f"\n🏆 Best Model: {best_model_name} (ROC-AUC: {best_score:.4f})")

    # Fit best model
    best_pipeline.fit(X_train, y_train)
    print("✅ Model training completed")

    # Test evaluation
    y_pred_proba = best_pipeline.predict_proba(X_test)[:, 1]
    test_score = roc_auc_score(y_test, y_pred_proba)

    print(f"🧪 Test ROC-AUC: {test_score:.4f}")

    # Ensure models folder exists
    os.makedirs("models", exist_ok=True)

    # Save model
    joblib.dump(best_pipeline, "models/best_model.pkl")
    joblib.dump(list(X.columns), "models/features.pkl")

    print("💾 Model saved in 'models/' folder")


# ✅ FORCE EXECUTION (no dependency on __name__)
main()