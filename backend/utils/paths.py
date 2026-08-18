"""
Backend utilities for the Construction Resource Planner.
"""
import os
from pathlib import Path

# ==========================================
# PROJECT PATHS (Cross-platform Compatible)
# ==========================================


def get_project_root():
    """Get the root directory of the project."""
    return Path(__file__).parent.parent.parent


def get_data_paths():
    """Get all data directory paths."""
    root = get_project_root()
    return {
        'raw': root / 'data' / 'raw',
        'processed': root / 'data' / 'processed',
        'large_construction_material_labour_dataset': root / 'data' / 'raw' / 'large_construction_material_labour_dataset.csv',
        'construction_risk_dataset': root / 'data' / 'raw' / 'construction_risk_dataset.csv'
    }


def get_model_paths():
    """Get all model directory paths."""
    root = get_project_root()
    return {
        'models_saved': root / 'models_saved',
        'training': root / 'backend' / 'training',
        'model_training_results': root / 'backend' / 'training' / 'model_training_results'
    }


def ensure_directories():
    """Ensure all required directories exist."""
    root = get_project_root()
    dirs = [
        root / 'data' / 'raw',
        root / 'data' / 'processed',
        root / 'models_saved',
        root / 'backend' / 'models',
        root / 'backend' / 'training',
        root / 'backend' / 'training' / 'model_training_results' / 'crack_detection_training_results',
        root / 'backend' / 'training' / 'model_training_results' / 'material_model_training_results',
        root / 'backend' / 'training' / 'model_training_results' / 'labour_model_training_results',
        root / 'backend' / 'training' / 'model_training_results' / 'risk_model_training_results',
        root / 'frontend' / 'pages',
        root / 'frontend' / 'components',
    ]

    for dir_path in dirs:
        dir_path.mkdir(parents=True, exist_ok=True)


# Initialize directories on module import
ensure_directories()
