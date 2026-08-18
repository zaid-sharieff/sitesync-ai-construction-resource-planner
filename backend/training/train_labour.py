"""
Labour Requirement Prediction Model Training Script.
"""

# Save the plots and graphs after training in the directory structure: backend/training/model_training_results/labour_model_training_results
from sklearn.metrics import mean_absolute_error, r2_score
from lightgbm import LGBMRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import LabelEncoder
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
from pathlib import Path
from sklearn.metrics import mean_squared_error




warnings.filterwarnings('ignore')


def save_training_results(
    results_dir,
    model,
    X_test,
    y_test_orig,
    pred_orig,
    score
):

    print("\n📊 Saving training visualizations...")

    target_names = [
        "skilled_labour",
        "unskilled_labour"
    ]

    # ==========================================
    # ACTUAL VS PREDICTED
    # ==========================================

    for i, name in enumerate(target_names):

        plt.figure(figsize=(8, 6))

        plt.scatter(
            y_test_orig.iloc[:, i],
            pred_orig[:, i],
            alpha=0.6
        )

        plt.plot(
            [
                y_test_orig.iloc[:, i].min(),
                y_test_orig.iloc[:, i].max()
            ],
            [
                y_test_orig.iloc[:, i].min(),
                y_test_orig.iloc[:, i].max()
            ],
            'r--'
        )

        plt.xlabel("Actual Values")
        plt.ylabel("Predicted Values")

        plt.title(
            f"Actual vs Predicted - {name}"
        )

        plt.tight_layout()

        plt.savefig(
            results_dir /
            f"actual_vs_predicted_{name}.png",
            dpi=300
        )

        plt.close()

    # ==========================================
    # RESIDUAL PLOTS
    # ==========================================

    for i, name in enumerate(target_names):

        residuals = (
            y_test_orig.iloc[:, i] -
            pred_orig[:, i]
        )

        plt.figure(figsize=(8, 6))

        plt.scatter(
            pred_orig[:, i],
            residuals,
            alpha=0.6
        )

        plt.axhline(
            0,
            linestyle='--'
        )

        plt.xlabel("Predicted")
        plt.ylabel("Residuals")

        plt.title(
            f"Residual Plot - {name}"
        )

        plt.tight_layout()

        plt.savefig(
            results_dir /
            f"residual_plot_{name}.png",
            dpi=300
        )

        plt.close()

    # ==========================================
    # FEATURE IMPORTANCE
    # ==========================================

    try:

        estimator = model.estimators_[0]

        importance_df = pd.DataFrame({

            'Feature':
            X_test.columns,

            'Importance':
            estimator.feature_importances_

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

    except Exception as e:

        print(
            f"⚠️ Feature importance failed: {e}"
        )

    # ==========================================
    # METRICS JSON
    # ==========================================

    metrics = {
        'average_r2_score':
        float(score)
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
            "LABOUR REQUIREMENT MODEL\n"
        )

        f.write(
            "=" * 50 + "\n\n"
        )

        f.write(
            f"Average R² Score: {score:.4f}\n"
        )

    print("✅ Training results saved successfully!")


def main():
    """Train labour model."""
    ensure_directories()

    data_paths = get_data_paths()
    model_paths = get_model_paths()

    data_file = data_paths['raw'] / 'train_labour_final.csv'
    model_path = model_paths['models_saved'] / 'labour_model.pkl'
    results_dir = model_paths['model_training_results'] / 'labour_model_training_results'
    market_rates_path = data_paths['raw'] / 'large_construction_material_labour_dataset.csv'

    print("🚀 STARTING LABOUR MODEL TRAINING...")

    if not os.path.exists(data_file):
        print(f"⚠️ Training data not found at {data_file}")
        print("Please generate labour data first using data generation notebook.")
        return {'success': False}

    df = pd.read_csv(data_file)
    market_df = pd.read_csv(market_rates_path)
    
    print(f"📊 Dataset Loaded: {df.shape}")
    print(f"📊 Material Rates Dataset Loaded: {market_df.shape}")
    
    market_sampled = market_df.sample(n=len(df), replace=True, random_state=42).reset_index(drop=True)
    
    df = df.reset_index(drop=True)
    
    df['skilled_labour_daily_wage'] = market_sampled['skilled_labour_daily_wage']
    df['unskilled_labour_daily_wage'] = market_sampled['unskilled_labour_daily_wage']

    # Prepare features and targets
    feature_cols = [
        'project_id', 'week_number', 'construction_stage',
        'site_area_sqft', 'is_complex_design', 'floors_completed',
        'req_cement_bags', 'req_bricks_nos', 'req_steel_kg', 'req_sand_tons',
        'skilled_labour_daily_wage', 'unskilled_labour_daily_wage'
    ]

    target_cols = ['req_skilled_labour', 'req_unskilled_labour']

    X = df[feature_cols].copy()
    y = df[target_cols].copy()

    # Apply log transformation to targets
    y_log = np.log1p(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=0.2, random_state=42)

    # Train model
    print("🔧 Training LightGBM model...")
    model = MultiOutputRegressor(
        LGBMRegressor(n_estimators=200, learning_rate=0.05,
                      random_state=42, verbose=-1)
    )
    model.fit(X_train, y_train)
    
    # ==========================================
    # PREDICTIONS
    # ==========================================

    pred_log = model.predict(X_test)

    pred_orig = np.expm1(pred_log)

    y_test_orig = np.expm1(y_test)

    # ==========================================
    # EVALUATION
    # ==========================================

    target_names = [
        "Skilled Labour",
        "Unskilled Labour"
    ]

    all_r2 = []

    for i, name in enumerate(target_names):

        mae = mean_absolute_error(
            y_test_orig.iloc[:, i],
            pred_orig[:, i]
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test_orig.iloc[:, i],
                pred_orig[:, i]
            )
        )

        r2 = r2_score(
            y_test_orig.iloc[:, i],
            pred_orig[:, i]
        )

        all_r2.append(r2)

        print(
            f"{name:20} | "
            f"MAE: {mae:8.2f} | "
            f"RMSE: {rmse:8.2f} | "
            f"R²: {r2:.4f}"
        )

    score = np.mean(all_r2)

    print(f"\n🌟 Average R² Score: {score:.4f}")

    # Save
    joblib.dump(model, model_path)
    save_training_results(
        results_dir,
        model,
        X_test,
        y_test_orig,
        pred_orig,
        score
    )
    print(f"💾 Model saved to {model_path}")

    return {'success': True, 'r2_score': score}


if __name__ == "__main__":
    result = main()
    if not result['success']:
        print("⚠️ Labour model training skipped or failed.")
