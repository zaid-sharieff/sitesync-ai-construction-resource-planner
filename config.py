# Configuration file for Construction Resource Planner

import os
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================
PROJECT_ROOT = Path(__file__).parent.absolute()

PATHS = {
    'data_raw': PROJECT_ROOT / 'data' / 'raw',
    'data_processed': PROJECT_ROOT / 'data' / 'processed',
    'models_saved': PROJECT_ROOT / 'models_saved',
    'backend': PROJECT_ROOT / 'backend',
    'frontend': PROJECT_ROOT / 'frontend',
    'notebooks': PROJECT_ROOT / 'notebooks',
}

# ==========================================
# MODEL PATHS
# ==========================================
MODELS = {
    'material': PATHS['models_saved'] / 'material_model.pkl',
    'labour': PATHS['models_saved'] / 'labour_model.pkl',
    'risk': PATHS['models_saved'] / 'risk_model.pkl',
    'crack_detection': PATHS['models_saved'] / 'crack_detection_model.h5',
}

ENCODERS = {
    'site_dim': PATHS['models_saved'] / 'site_dim_encoder.pkl',
    'property_type': PATHS['models_saved'] / 'prop_type_encoder.pkl',
}

# ==========================================
# DATA PATHS
# ==========================================
DATA_FILES = {
    'materials': PATHS['data_raw'] / 'train_materials_final.csv',
    'labour': PATHS['data_raw'] / 'train_labour_final.csv',
    'risk': PATHS['data_raw'] / 'train_risk_final.csv',
}

# ==========================================
# STREAMLIT CONFIG
# ==========================================
STREAMLIT_CONFIG = {
    'theme': 'light',
    'layout': 'wide',
}

# ==========================================
# ML MODEL PARAMETERS
# ==========================================
MODEL_PARAMS = {
    'material': {
        'n_estimators': 1000,
        'learning_rate': 0.03,
        'num_leaves': 50,
        'objective': 'regression_l1',
    },
    'labour': {
        'n_estimators': 200,
        'learning_rate': 0.05,
    },
    'risk': {
        'n_estimators': 100,
        'random_state': 42,
    },
}

# ==========================================
# CONSTANTS
# ==========================================
SITE_DIMENSIONS = ["20x30", "20x40", "30x40", "40x60", "80x60", "100x100"]

PROPERTY_TYPES = [
    "1BHK", "2BHK", "3BHK", "Godown",
    "2x1BHK", "3x1BHK", "2x2BHK",
    "6x1BHK", "3x2BHK", "2x3BHK",
    "8x1BHK", "6x2BHK", "4x3BHK"
]

WORK_PACE_OPTIONS = ["Normal", "Fast_Track"]

WEATHER_CONDITIONS = [
    "Normal", "Light_Rain", "Heavy_Rain", "Heatwave", "High_Wind"
]

CONSTRUCTION_STAGES = {
    1: "Foundation",
    2: "Plinth",
    3: "Structure",
    4: "Masonry",
    5: "Finishing",
}

RISK_LEVELS = {
    0: "🟢 LOW",
    1: "🟡 MEDIUM",
    2: "🔴 HIGH",
}

# ==========================================
# CRACK SEVERITY LEVELS
# ==========================================
CRACK_SEVERITY = {
    'low': 'Low-severity crack; monitor and inspect soon.',
    'medium': 'Medium-severity crack; assess and repair within days.',
    'high': 'High-severity crack; immediate structural evaluation recommended.',
}

# ==========================================
# API CONFIGURATION (Future)
# ==========================================
API_CONFIG = {
    'host': '0.0.0.0',
    'port': 8000,
    'debug': False,
}
