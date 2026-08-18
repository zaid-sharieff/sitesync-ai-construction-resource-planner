"""
Material Requirement Prediction Model Training Script.
Fixed version for standalone execution (no Jupyter/Colab dependencies).
"""

# Save the plots and graphs after training in the directory structure: backend/training/model_training_results/material_model_training_results
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from lightgbm import LGBMRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, RandomizedSearchCV

import os
import sys

# Add backend to path for imports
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




warnings.filterwarnings('ignore')

# ==========================================
# 1. SETUP & PATHS (Fixed for standalone)
# ==========================================


def setup_paths():
    """Setup all necessary paths."""
    ensure_directories()

    root = get_project_root()
    data_paths = get_data_paths()
    model_paths = get_model_paths()

    return {
        'data_path': data_paths['raw'] / 'train_materials_final.csv',
        'market_rates_path': data_paths['raw'] / 'large_construction_material_labour_dataset.csv',
        'model_dir': model_paths['models_saved'],
        'results_dir': model_paths['model_training_results'] / 'material_model_training_results',
        'model_path': model_paths['models_saved'] / 'material_model.pkl',
        'site_encoder_path': model_paths['models_saved'] / 'site_dim_encoder.pkl',
        'prop_encoder_path': model_paths['models_saved'] / 'prop_type_encoder.pkl',
    }

# ==========================================
# 2. LOAD & PREPROCESS DATA
# ==========================================


def load_and_prepare_data(data_path, market_rates_path):
    """Load CSV and prepare features for model."""
    print(f"📂 Loading data from: {data_path}")
    print(f"📂 Loading data from: {market_rates_path}")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at {data_path}")

    df = pd.read_csv(data_path)
    market_df = pd.read_csv(market_rates_path)
    
    print(f"📊 Dataset Loaded: {df.shape}")
    print(f"📊 Material Rates Dataset Loaded: {market_df.shape}")
    
    market_sampled = market_df.sample(n=len(df), replace=True, random_state=42).reset_index(drop=True)
    
    df = df.reset_index(drop=True)
    
    df['cement_price_per_ton'] = market_sampled['cement_price_per_ton']
    df['steel_price_per_ton'] = market_sampled['steel_price_per_ton']
    df['sand_price_per_ton'] = market_sampled['sand_price_per_ton']
    df['brick_price_per_1000'] = market_sampled['brick_price_per_1000']

    # Add labour wage context
    df['skilled_labour_daily_wage'] = market_sampled['skilled_labour_daily_wage']
    df['unskilled_labour_daily_wage'] = market_sampled['unskilled_labour_daily_wage']

    # Features & Targets (from your notebook)
    features = [
        "week_number", "site_area_sqft", "total_floors", "floors_completed",
        "construction_stage", "lost_days", "weather_factor", "site_dimensions",
        "work_pace", "weather_condition", "property_type", "cement_price_per_ton",
        "steel_price_per_ton", "sand_price_per_ton", "brick_price_per_1000",
        "skilled_labour_daily_wage", "unskilled_labour_daily_wage"
    ]

    targets = ["req_cement_bags", "req_steel_kg",
               "req_bricks_nos", "req_sand_tons"]

    df_model = df[features + targets].copy()

    # --- ENCODING ---
    # Work Pace
    df_model["work_pace_enc"] = df_model["work_pace"].map(
        {"Normal": 0, "Fast_Track": 1})

    # Weather
    weather_map = {
        "Normal": 0, "Light_Rain": 1, "High_Wind": 2,
        "Heatwave": 3, "Heavy_Rain": 4
    }
    df_model["weather_enc"] = df_model["weather_condition"].map(weather_map)

    # Site Dimensions
    le_site = LabelEncoder()
    df_model["site_dim_enc"] = le_site.fit_transform(
        df_model["site_dimensions"])

    # Property Type
    le_prop = LabelEncoder()
    df_model["prop_type_enc"] = le_prop.fit_transform(
        df_model["property_type"])

    # Drop raw categorical
    df_model.drop(
        columns=["work_pace", "weather_condition",
                 "site_dimensions", "property_type"],
        inplace=True
    )

    # --- TARGET TRANSFORMATION (Log1p) ---
    target_trans_cols = []
    for col in targets:
        trans_col = f"{col}_log"
        df_model[trans_col] = np.log1p(df_model[col])
        target_trans_cols.append(trans_col)

    X = df_model.drop(columns=targets + target_trans_cols)
    y = df_model[target_trans_cols]

    return X, y, targets, le_site, le_prop

# ==========================================
# 3. TRAIN MODEL
# ==========================================


def train_material_model(X, y, targets):
    """Train the material prediction model."""
    print("\n🚀 STARTING MATERIAL MODEL TRAINING...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"🔹 Training Samples: {X_train.shape[0]}")
    print(f"🔹 Testing Samples: {X_test.shape[0]}")

    # Hyperparameter tuning
    param_dist = {
        'estimator__n_estimators': [500, 1000, 1500],
        'estimator__learning_rate': [0.01, 0.03, 0.05],
        'estimator__num_leaves': [31, 50, 70],
        'estimator__max_depth': [-1, 10, 20],
        'estimator__min_child_samples': [20, 30, 50],
        'estimator__reg_alpha': [0, 0.1, 1.0],
        'estimator__reg_lambda': [0, 0.1, 1.0]
    }

    print("\n🔧 Running Randomized Search (MAE Optimized)...")

    lgbm = LGBMRegressor(
        objective='regression_l1',
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    model = MultiOutputRegressor(lgbm)

    search = RandomizedSearchCV(
        model,
        param_distributions=param_dist,
        n_iter=30,
        scoring='neg_mean_absolute_error',
        cv=3,
        verbose=1,
        random_state=42,
        n_jobs=-1
    )

    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    print(f"✅ Best Params: {search.best_params_}")

    # Evaluation
    print("\n===== 🏁 PERFORMANCE (Test Set) =====")
    pred_log = best_model.predict(X_test)
    pred_orig = np.expm1(pred_log)
    y_test_orig = np.expm1(y_test).values

    targets_names = ["Cement (Bags)", "Steel (Kg)",
                     "Bricks (Nos)", "Sand (Tons)"]

    all_r2 = []
    for i, name in enumerate(targets_names):
        mae = mean_absolute_error(y_test_orig[:, i], pred_orig[:, i])
        rmse = np.sqrt(mean_squared_error(y_test_orig[:, i], pred_orig[:, i]))
        r2 = r2_score(y_test_orig[:, i], pred_orig[:, i])
        all_r2.append(r2)
        print(f"{name:15} | MAE: {mae:8.2f} | RMSE: {rmse:8.2f} | R²: {r2:.4f}")

    avg_r2 = np.mean(all_r2)
    print(f"\n🌟 AVERAGE MODEL ACCURACY (R²): {avg_r2:.4f}")
    return best_model, X_test, y_test, pred_orig, y_test_orig, avg_r2



# ==========================================
# 3.1 VISUALIZATION
# ==========================================

def save_training_results(
    results_dir,
    best_model,
    X_test,
    y_test_orig,
    pred_orig,
    avg_r2
):

    print("\n📊 Saving training visualizations...")

    target_names = [
        "cement",
        "steel",
        "bricks",
        "sand"
    ]

    # ==========================================
    # ACTUAL VS PREDICTED
    # ==========================================

    for i, name in enumerate(target_names):

        plt.figure(figsize=(8, 6))

        plt.scatter(
            y_test_orig[:, i],
            pred_orig[:, i],
            alpha=0.6
        )

        plt.plot(
            [
                y_test_orig[:, i].min(),
                y_test_orig[:, i].max()
            ],
            [
                y_test_orig[:, i].min(),
                y_test_orig[:, i].max()
            ],
            'r--'
        )

        plt.xlabel("Actual Values")
        plt.ylabel("Predicted Values")

        plt.title(
            f"Actual vs Predicted - {name.capitalize()}"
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
            y_test_orig[:, i] -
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
            f"Residual Plot - {name.capitalize()}"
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

        estimator = best_model.estimators_[0]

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
        float(avg_r2)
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
            "MATERIAL REQUIREMENT MODEL\n"
        )

        f.write(
            "=" * 50 + "\n\n"
        )

        f.write(
            f"Average R² Score: {avg_r2:.4f}\n"
        )

    print("✅ Training results saved successfully!")
    

# ==========================================
# 4. MAIN EXECUTION
# ==========================================


def main():
    """Main training pipeline."""
    try:
        # Setup paths
        paths = setup_paths()

        # Load and prepare data
        X, y, targets, le_site, le_prop = load_and_prepare_data(
            paths['data_path'],
            paths['market_rates_path']
        )

        # Train model
        best_model, X_test, y_test, pred_orig, y_test_orig, avg_r2 = train_material_model(
            X, y, targets)

        # Save artifacts
        print(f"\n💾 Saving artifacts to {paths['model_dir']}...")
        joblib.dump(best_model, paths['model_path'])
        joblib.dump(le_site, paths['site_encoder_path'])
        joblib.dump(le_prop, paths['prop_encoder_path'])
        
        save_training_results(
            paths['results_dir'],
            best_model,
            X_test,
            y_test_orig,
            pred_orig,
            avg_r2
        )

        print("✅ Training Complete!")
        print(f"📊 Final Model Accuracy (R²): {avg_r2:.4f}")

        return {
            'success': True,
            'model_path': str(paths['model_path']),
            'accuracy': avg_r2
        }

    except Exception as e:
        print(f"❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        return {'success': False, 'error': str(e)}


if __name__ == "__main__":
    result = main()
    if not result['success']:
        sys.exit(1)
