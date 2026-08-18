"""
Risk Prediction Model Training Script.
"""

# Save the plots and graphs after training in the directory structure: backend/training/model_training_results/risk_model_training_results
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.model_selection import train_test_split

import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from backend.utils import get_project_root, get_data_paths, get_model_paths, ensure_directories

import pandas as pd
import numpy as np
import joblib
import warnings

import matplotlib.pyplot as plt
import seaborn as sns
import json




warnings.filterwarnings('ignore')


def save_training_results(
    results_dir,
    model,
    X_test,
    y_test,
    y_pred,
    y_proba,
    accuracy,
    report
):

    print("\n📊 Saving training visualizations...")

    # ==========================================
    # CONFUSION MATRIX
    # ==========================================

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title("Confusion Matrix")

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    plt.savefig(
        results_dir /
        "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # ==========================================
    # FEATURE IMPORTANCE
    # ==========================================

    importance_df = pd.DataFrame({

        'Feature':
        X_test.columns,

        'Importance':
        model.feature_importances_

    }).sort_values(
        by='Importance',
        ascending=False
    )

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=importance_df,
        x='Importance',
        y='Feature'
    )

    plt.title("Feature Importance")

    plt.tight_layout()

    plt.savefig(
        results_dir /
        "feature_importance.png",
        dpi=300
    )

    plt.close()

    importance_df.to_csv(
        results_dir /
        "feature_importance.csv",
        index=False
    )

    # ==========================================
    # RISK DISTRIBUTION
    # ==========================================

    plt.figure(figsize=(8, 6))

    sns.countplot(
        x=y_test
    )

    plt.title("Risk Class Distribution")

    plt.xlabel("Risk Level")

    plt.ylabel("Count")

    plt.tight_layout()

    plt.savefig(
        results_dir /
        "risk_distribution.png",
        dpi=300
    )

    plt.close()

    # ==========================================
    # ROC CURVE
    # ==========================================

    y_test_bin = label_binarize(
        y_test,
        classes=[0, 1, 2]
    )

    plt.figure(figsize=(8, 6))

    for i in range(3):

        fpr, tpr, _ = roc_curve(
            y_test_bin[:, i],
            y_proba[:, i]
        )

        roc_auc = auc(
            fpr,
            tpr
        )

        plt.plot(
            fpr,
            tpr,
            label=f"Class {i} (AUC={roc_auc:.2f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle='--'
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        results_dir /
        "roc_curve.png",
        dpi=300
    )

    plt.close()

    # ==========================================
    # CLASSIFICATION REPORT
    # ==========================================

    with open(
        results_dir /
        "classification_report.txt",
        "w"
    ) as f:

        f.write(report)

    # ==========================================
    # METRICS JSON
    # ==========================================

    metrics = {

        'accuracy':
        float(accuracy)
    }

    with open(
        results_dir /
        "metrics.json",
        "w"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    # ==========================================
    # MODEL SUMMARY
    # ==========================================

    with open(
        results_dir /
        "model_summary.txt",
        "w"
    ) as f:

        f.write(
            "RISK PREDICTION MODEL\n"
        )

        f.write(
            "=" * 50 + "\n\n"
        )

        f.write(
            f"Accuracy: {accuracy:.4f}\n"
        )

    print("✅ Training results saved successfully!")
    

def main():
    """Train risk prediction model."""
    ensure_directories()

    data_paths = get_data_paths()
    model_paths = get_model_paths()

    data_file = data_paths['raw'] / 'train_risk_final.csv'
    risk_dataset_file = data_paths['raw'] / 'construction_risk_dataset.csv'
    model_path = model_paths['models_saved'] / 'risk_model.pkl'
    results_dir = model_paths['model_training_results'] / 'risk_model_training_results'

    print("🚀 STARTING RISK PREDICTION MODEL TRAINING...")

    if not os.path.exists(data_file):
        print(f"⚠️ Training data not found at {data_file}")
        print("Please generate risk data first using data generation notebook.")
        return {'success': False}

    df = pd.read_csv(data_file)
    risk_df = pd.read_csv(risk_dataset_file)
    
    print(f"📊 Dataset Loaded: {df.shape}")
    print(f"📊 Risk Dataset Loaded: {risk_df.shape}")
    
    # ==========================================
    # ENCODE RISK INCIDENT DATASET
    # ==========================================

    risk_factor_encoder = LabelEncoder()
    subsystem_encoder = LabelEncoder()

    risk_df['risk_factor_enc'] = risk_factor_encoder.fit_transform(
        risk_df['Risk_Factor']
    )

    risk_df['subsystem_enc'] = subsystem_encoder.fit_transform(
        risk_df['Subsystem_Affected']
    )

    # Convert severity labels to numeric
    severity_map = {
        'Low': 0,
        'Medium': 1,
        'High': 2
    }

    risk_df['risk_severity_enc'] = risk_df['Risk_Severity'].map(
        severity_map
    )
    
    risk_sampled = risk_df.sample(n=len(df), replace=True, random_state=42).reset_index(drop=True)
    
    df = df.reset_index(drop=True)
    
    df['risk_factor_enc'] = risk_sampled['risk_factor_enc']
    df['subsystem_enc'] = risk_sampled['subsystem_enc']
    
    df['likelihood_score'] = risk_sampled['Likelihood_Score']
    df['severity_score'] = risk_sampled['Severity_Score']
    
    df['estimated_delay_days'] = risk_sampled['Estimated_Delay_Days']
    df['risk_severity_context'] = risk_sampled['risk_severity_enc']

    # Prepare features and targets
    feature_cols = [
        'progress_gap_pct', 'labour_shortfall_est', 'weather_impact_flag',
        'material_delay_flag', 'hist_material_delay_count',
        
        'risk_factor_enc', 'subsystem_enc',
        'likelihood_score', 'severity_score',
        
        'estimated_delay_days', 'risk_severity_context'
    ]

    X = df[feature_cols].copy()
    y = df['delay_risk'].copy()  # 0=Low, 1=Medium, 2=High

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # Train model
    print("🔧 Training RandomForest classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # ==========================================
    # PREDICTIONS
    # ==========================================

    y_pred = model.predict(X_test)

    y_proba = model.predict_proba(X_test)

    # ==========================================
    # EVALUATION
    # ==========================================
    
    accuracy = accuracy_score(
        y_test,
        y_pred
    )
    
    print(f"✅ Model Accuracy: {accuracy:.4f}")
    
    report = classification_report(
        y_test,
        y_pred
    )
    
    print("\nClassification Report:")
    print(report)

    # Save
    joblib.dump(model, model_path)
    joblib.dump(
        risk_factor_encoder,
        model_paths['models_saved'] / 'risk_factor_encoder.pkl'
    )
    joblib.dump(
        subsystem_encoder,
        model_paths['models_saved'] / 'subsystem_encoder.pkl'
    )
    
    print(f"💾 Model saved to {model_path}")
    save_training_results(
        results_dir,
        model,
        X_test,
        y_test,
        y_pred,
        y_proba,
        accuracy,
        report
    )

    return {'success': True, 'accuracy': accuracy}


if __name__ == "__main__":
    result = main()
    if not result['success']:
        print("⚠️ Risk model training skipped or failed.")
