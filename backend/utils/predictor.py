"""
Model utilities for loading and using trained models.
"""
import joblib
import numpy as np

import torch
import torch.nn as nn
from torchvision import models, transforms

from pathlib import Path
from sklearn.preprocessing import LabelEncoder


class MaterialPredictor:
    """Material requirement prediction model wrapper."""

    def __init__(self, model_path, site_encoder_path, prop_encoder_path):
        """
        Initialize the material predictor.

        Args:
            model_path: Path to the trained model pickle file
            site_encoder_path: Path to site dimension encoder
            prop_encoder_path: Path to property type encoder
        """
        self.model = joblib.load(model_path)
        self.site_encoder = joblib.load(site_encoder_path)
        self.prop_encoder = joblib.load(prop_encoder_path)

    def predict(self, features_dict):
        """
        Make predictions on material requirements.

        Args:
            features_dict: Dictionary containing feature values

        Returns:
            Dictionary with predictions for cement, steel, bricks, sand
        """
        import pandas as pd

        # Create feature array with proper encoding
        feature_values = self._prepare_features(features_dict)

        # Predict in log scale
        pred_log = self.model.predict([feature_values])[0]

        # Inverse transform to original units
        pred_original = np.expm1(pred_log)

        return {
            'cement_bags': max(0, int(pred_original[0])),
            'steel_kg': max(0, round(pred_original[1], 2)),
            'bricks_nos': max(0, int(pred_original[2])),
            'sand_tons': max(0, round(pred_original[3], 2)) 
        }

    def _prepare_features(self, features_dict):
        """Prepare and encode features for model input."""
        # Map weather to ordinal
        weather_map = {
            "Normal": 0,
            "Light_Rain": 1,
            "High_Wind": 2,
            "Heatwave": 3,
            "Heavy_Rain": 4
        }

        work_pace_map = {"Normal": 0, "Fast_Track": 1}

        # Prepare feature array in the correct order
        feature_array = [
            features_dict.get('week_number', 1),
            features_dict.get('site_area_sqft', 600),
            features_dict.get('total_floors', 1),
            features_dict.get('floors_completed', 1),
            features_dict.get('construction_stage', 1),
            features_dict.get('lost_days', 0),
            features_dict.get('weather_factor', 1.0),
            self.site_encoder.transform(
                [features_dict.get('site_dimensions', '20x30')])[0],
            work_pace_map.get(features_dict.get('work_pace', 'Normal'), 0),
            weather_map.get(features_dict.get(
                'weather_condition', 'Normal'), 0),
            self.prop_encoder.transform(
                [features_dict.get('property_type', '1BHK')])[0],
            
            features_dict.get('cement_price_per_ton', 8500),
            features_dict.get('steel_price_per_ton', 72000),
            features_dict.get('sand_price_per_ton', 2400),
            features_dict.get('brick_price_per_1000', 9500),
            
            features_dict.get('skilled_labour_daily_wage', 1300),
            features_dict.get('unskilled_labour_daily_wage', 850),
        ]

        return np.array(feature_array, dtype=float)


class LabourPredictor:
    """Labour requirement prediction model wrapper."""

    def __init__(self, model_path):
        """
        Initialize the labour predictor.

        Args:
            model_path: Path to the trained model pickle file
        """
        self.model = joblib.load(model_path)

    def predict(self, features_dict):
        """
        Make predictions on labour requirements.

        Args:
            features_dict: Dictionary containing feature values

        Returns:
            Dictionary with skilled and unskilled labour predictions
        """
        import pandas as pd

        # Prepare features in the correct order
        feature_values = [
            features_dict.get('project_id', 1),
            features_dict.get('week_number', 1),
            features_dict.get('construction_stage', 1),
            features_dict.get('site_area_sqft', 600),
            features_dict.get('is_complex_design', False),
            features_dict.get('floors_completed', 1),
            features_dict.get('req_cement_bags', 100),
            features_dict.get('req_bricks_nos', 5000),
            features_dict.get('req_steel_kg', 1000),
            features_dict.get('req_sand_tons', 50),
            
            features_dict.get('skilled_labour_daily_wage', 1300),
            features_dict.get('unskilled_labour_daily_wage', 850),
        ]

        # Predict in log scale
        pred_log = self.model.predict([feature_values])[0]

        # Inverse transform to original units
        pred_original = np.expm1(pred_log)

        return {
            'skilled_labour': max(0, int(pred_original[0])),
            'unskilled_labour': max(0, int(pred_original[1]))
        }


class RiskPredictor:
    """Delay risk prediction model wrapper."""

    def __init__(self, model_path, risk_factor_encoder_path, subsystem_encoder_path):
        """
        Initialize the risk predictor.

        Args:
            model_path: Path to the trained model pickle file
        """
        self.model = joblib.load(model_path)
        self.risk_factor_encoder = joblib.load(risk_factor_encoder_path)
        self.subsystem_encoder = joblib.load(subsystem_encoder_path)

    def predict(self, features_dict):
        """
        Make predictions on delay risk.

        Args:
            features_dict: Dictionary containing feature values

        Returns:
            Dictionary with risk prediction results
        """
        
        
        # ==========================================
        # ENCODE RISK CONTEXT
        # ==========================================
        
        risk_factor_enc = self.risk_factor_encoder.transform([
            features_dict.get(
                'risk_factor',
                'Weather Disturbances'
            )
        ])[0]
        
        subsystem_enc = self.subsystem_encoder.transform([
            features_dict.get(
                'subsystem_affected',
                'Concrete Pouring Operations'
            )
        ])[0]
        
        severity_map = {
            'Low': 0,
            'Medium': 1,
            'High': 2
        }
        
        risk_severity_context = severity_map.get(
            features_dict.get(
                'risk_severity_context',
                'Low'
            ),
            0
        )
        
        # Final feature array in the correct order
        feature_values = [
            features_dict.get('progress_gap_pct', 10),
            features_dict.get('labour_shortfall_est', 5),
            features_dict.get('weather_impact_flag', 0),
            features_dict.get('material_delay_flag', False),
            features_dict.get('hist_material_delay_count', 2),
            
            risk_factor_enc,
            subsystem_enc,
            
            features_dict.get('likelihood_score', 0.3),
            features_dict.get('severity_score', 3),
            
            features_dict.get('estimated_delay_days', 10),
            risk_severity_context
        ]

        # Predict risk level (0=Low, 1=Medium, 2=High)
        risk_level = self.model.predict([feature_values])[0]
        risk_proba = self.model.predict_proba([feature_values])[0]

        risk_names = {0: 'Low', 1: 'Medium', 2: 'High'}
        risk_colors = {0: '🟢', 1: '🟡', 2: '🔴'}

        return {
            'risk_level': risk_names[risk_level],
            'risk_score': risk_level,
            'risk_color': risk_colors[risk_level],
            'probabilities': {
                'Low': risk_proba[0],
                'Medium': risk_proba[1],
                'High': risk_proba[2]
            },
            'confidence': max(risk_proba)
        }


class CrackDetectionModel(nn.Module):
    """ResNet18-based model wrapper for crack detection."""

    def __init__(self, num_classes=2):
        super(CrackDetectionModel, self).__init__()
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.resnet(x)


class CrackDetector:
    """Crack detection model wrapper using ResNet18."""

    def __init__(self, model_path, label_encoder_path):
        """
        Initialize the crack detector.

        Args:
            model_path: Path to the trained PyTorch model (.pth file)
            label_encoder_path: Path to the label encoder pickle file
        """

        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')

        # Load model architecture
        self.model = CrackDetectionModel(num_classes=2)

        # Load trained weights
        self.model.load_state_dict(torch.load(
            model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

        # Load label encoder
        self.label_encoder = joblib.load(label_encoder_path)

        # Define image transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[
                                 0.229, 0.224, 0.225]),
        ])

    def _severity_from_probability(self, crack_prob: float) -> str:
        if crack_prob < 0.60:
            return "Low"
        if crack_prob < 0.85:
            return "Medium"
        return "High"

    def _calculate_crack_metrics(self, image):
        """
        Calculate crack metrics from the image.

        Args:
            image: PIL Image

        Returns:
            tuple: (area_percent, length_ratio, thickness_score)
        """
        import cv2
        import numpy as np
        from PIL import Image

        # Convert PIL to numpy array
        img_array = np.array(image)

        # Convert to grayscale if needed
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Use Canny edge detection to find crack edges
        edges = cv2.Canny(blurred, 50, 150)

        # Use a small dilation to account for crack thickness without over-inflating area
        kernel = np.ones((3, 3), np.uint8)
        connected = cv2.dilate(edges, kernel, iterations=1)

        total_pixels = gray.shape[0] * gray.shape[1]
        crack_pixels = np.sum(connected > 0)
        area_pct = (crack_pixels / total_pixels) * 100

        contours, _ = cv2.findContours(
            connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return area_pct, 0.0, 0.0

        lengths = [cv2.arcLength(cnt, False) for cnt in contours]
        max_length = max(lengths)

        diagonal = np.sqrt(gray.shape[0]**2 + gray.shape[1]**2)
        length_ratio = min(max_length / diagonal, 1.0)

        thickness_pixels = crack_pixels / max(max_length, 1.0)

        return area_pct, length_ratio, thickness_pixels

    def _severity_from_metrics(self, area_pct: float, length_ratio: float, thickness_pixels: float) -> str:
        """
        Determine severity using crack area, length, and thickness.

        Args:
            area_pct: Crack area percentage of the image
            length_ratio: Largest crack extent relative to image diagonal
            thickness_pixels: Approximate crack width in pixels

        Returns:
            str: Severity level
        """
        if area_pct <= 2.5 and thickness_pixels <= 4.5:
            return "Low"
        if area_pct <= 7.0 and thickness_pixels <= 7.5:
            return "Medium"
        return "High"

    def predict(self, image):
        """
        Predict crack presence in an image.

        Args:
            image: PIL Image or numpy array

        Returns:
            Dictionary with prediction results
        """

        from PIL import Image

        # Ensure image is PIL Image
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        # Apply transforms
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Make prediction
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)

        # Get class name
        class_names = {v: k for k, v in self.label_encoder.items()}
        predicted_label = class_names[predicted_class.item()]

        crack_prob = probabilities[0][1].item()

        # Calculate crack metrics for severity assessment
        if predicted_label == 'crack':
            crack_area, length_ratio, thickness_score = self._calculate_crack_metrics(
                image)
            severity = self._severity_from_metrics(
                crack_area, length_ratio, thickness_score)
        else:
            crack_area, length_ratio, thickness_score = 0.0, 0.0, 0.0
            severity = 'None'

        return {
            'prediction': predicted_label,
            'confidence': confidence.item(),
            'is_crack': predicted_class.item() == 1,
            'severity': severity,
            'crack_area_percentage': crack_area,
            'crack_length_ratio': length_ratio,
            'crack_thickness_score': thickness_score,
            'probabilities': {
                'no_crack': probabilities[0][0].item(),
                'crack': crack_prob
            }
        }

    def predict_from_file(self, image_path):
        """
        Predict crack presence from image file path.

        Args:
            image_path: Path to the image file

        Returns:
            Dictionary with prediction results
        """
        from PIL import Image
        image = Image.open(image_path).convert('RGB')
        return self.predict(image)
