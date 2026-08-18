"""
Crack Detection Model Training Script.
Trains a ResNet18-based CNN for binary classification of crack vs no-crack images.
"""

# Save the plots and graphs after training in the directory structure: backend/training/model_training_results/crack_detection_training_results

import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path

# Add backend to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from backend.utils import get_project_root, get_data_paths, get_model_paths, ensure_directories

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image
import numpy as np

import warnings
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_curve, auc, precision_recall_curve
import joblib
from tqdm import tqdm




warnings.filterwarnings('ignore')

# ==========================================
# 1. SETUP & PATHS
# ==========================================


def setup_paths():
    """Setup all necessary paths."""
    ensure_directories()

    data_paths = get_data_paths()
    model_paths = get_model_paths()

    # Crack detection dataset path
    crack_data_path = data_paths['raw'] / 'crack_detection'

    return {
        'data_path': crack_data_path,
        'model_dir': model_paths['models_saved'],
        'results_dir': model_paths['model_training_results'] / 'crack_detection_training_results',
        'model_path': model_paths['models_saved'] / 'crack_detection_model.pth',
        'label_encoder_path': model_paths['models_saved'] / 'crack_label_encoder.pkl',
    }

# ==========================================
# 2. DATASET CLASS
# ==========================================


class CrackDataset(Dataset):
    """Custom dataset for crack detection images."""

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]

        # Load image
        image = Image.open(image_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label

# ==========================================
# 3. MODEL CLASS
# ==========================================


class CrackDetectionModel(nn.Module):
    """ResNet18-based model for crack detection."""

    def __init__(self, num_classes=2):
        super(CrackDetectionModel, self).__init__()
        
        # Load pre-trained ResNet18
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        
        for param in self.resnet.parameters():
            param.requires_grad = False

        # Replace the final fully connected layer
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.resnet(x)

# ==========================================
# 4. TRAINING FUNCTIONS
# ==========================================


def load_data(data_path):
    """Load and prepare the dataset."""
    crack_dir = data_path / 'crack'
    no_crack_dir = data_path / 'no_crack'

    def list_images(path):
        images = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            images.extend(path.glob(ext))
        return sorted(images)

    crack_images = list_images(crack_dir)
    no_crack_images = list_images(no_crack_dir)

    if not crack_images or not no_crack_images:
        raise FileNotFoundError(
            f"Expected images in {crack_dir} and {no_crack_dir}."
        )

    # Create image paths and labels
    image_paths = crack_images + no_crack_images
    labels = [1] * len(crack_images) + [0] * len(no_crack_images)

    return image_paths, labels


def create_data_loaders(image_paths, labels, batch_size=32, test_size=0.2):
    """Create train and validation data loaders."""
    from sklearn.model_selection import train_test_split

    # Split data
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=test_size, random_state=42, stratify=labels
    )

    # Data transforms
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2,
                               saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[
                             0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[
                             0.229, 0.224, 0.225]),
    ])

    # Create datasets
    train_dataset = CrackDataset(
        train_paths, train_labels, transform=train_transform)
    val_dataset = CrackDataset(val_paths, val_labels, transform=val_transform)

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, val_loader


def train_model(model, train_loader, val_loader, num_epochs=5, device='cuda'):
    """Train the model."""
    model.to(device)

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    best_accuracy = 0.0
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        train_bar = tqdm(
            train_loader,
            desc=f'Epoch {epoch+1}/{num_epochs} [Training]'
        )

        for images, labels in train_bar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            train_accuracy = 100 * train_correct / train_total
            
            train_bar.set_postfix({
                'Training Loss': f'{loss.item():.4f}',
                'Training Accuracy': f'{train_accuracy:.2f}%'
            })

        # Validation phase
        model.eval()
        
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        val_bar = tqdm(
            val_loader,
            desc=f'Epoch {epoch+1}/{num_epochs} [Validation]'
        )

        with torch.no_grad():
            for images, labels in val_bar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                val_accuracy = 100 * val_correct / val_total
                
                val_bar.set_postfix({
                    'Validation Loss': f'{loss.item():.4f}',
                    'Validation Accuracy': f'{val_accuracy:.2f}%'
                })
                
        print("\n")
        print(f'Epoch [{epoch+1}/{num_epochs}]')
        print(f'Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_accuracy:.2f}%')
        print(f'Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_accuracy:.2f}%')
        
        history['train_loss'].append(train_loss / len(train_loader))
        history['train_acc'].append(train_accuracy)
        history['val_loss'].append(val_loss / len(val_loader))
        history['val_acc'].append(val_accuracy)

        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), 'models_saved/best_crack_model.pth')
            
            print("Best model saved")

    return model, history


def evaluate_model(model, val_loader, device='cuda'):
    """Evaluate the model and return metrics."""

    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():

        for images, labels in val_loader:

            images, labels = (
                images.to(device),
                labels.to(device)
            )

            outputs = model(images)

            probs = torch.softmax(
                outputs,
                dim=1
            )

            _, predicted = torch.max(
                outputs.data,
                1
            )

            all_preds.extend(
                predicted.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_probs.extend(
                probs[:, 1].cpu().numpy()
            )

    accuracy = accuracy_score(
        all_labels,
        all_preds
    )

    report = classification_report(
        all_labels,
        all_preds,
        target_names=['no_crack', 'crack']
    )

    return (
        accuracy,
        report,
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs)
    )


# ==========================================
# Visualization function
# ==========================================


def save_training_results(
    results_dir,
    history,
    y_true,
    y_pred,
    y_probs,
    accuracy,
    report
):

    print("\n📊 Saving training visualizations...")

    # ==========================================
    # TRAINING CURVES
    # ==========================================

    plt.figure(figsize=(8, 6))

    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title("Training vs Validation Loss")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        results_dir / "loss_curve.png",
        dpi=300
    )

    plt.close()

    plt.figure(figsize=(8, 6))

    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_acc'], label='Validation Accuracy')

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")

    plt.title("Training vs Validation Accuracy")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        results_dir / "accuracy_curve.png",
        dpi=300
    )

    plt.close()

    # ==========================================
    # CONFUSION MATRIX
    # ==========================================

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['No Crack', 'Crack'],
        yticklabels=['No Crack', 'Crack']
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.title("Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        results_dir / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # ==========================================
    # ROC CURVE
    # ==========================================

    fpr, tpr, _ = roc_curve(
        y_true,
        y_probs
    )

    roc_auc = auc(
        fpr,
        tpr
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {roc_auc:.2f}"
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
        results_dir / "roc_curve.png",
        dpi=300
    )

    plt.close()

    # ==========================================
    # PRECISION-RECALL CURVE
    # ==========================================

    precision, recall, _ = precision_recall_curve(
        y_true,
        y_probs
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall,
        precision
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")

    plt.title("Precision-Recall Curve")

    plt.tight_layout()

    plt.savefig(
        results_dir / "precision_recall_curve.png",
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
        'accuracy': float(accuracy),
        'roc_auc': float(roc_auc)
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
            "CRACK DETECTION MODEL\n"
        )

        f.write(
            "=" * 50 + "\n\n"
        )

        f.write(
            f"Validation Accuracy: {accuracy:.4f}\n"
        )

        f.write(
            f"ROC-AUC Score: {roc_auc:.4f}\n"
        )

    print("✅ Training results saved successfully!")
    

# ==========================================
# 5. MAIN TRAINING FUNCTION
# ==========================================


def main():
    """Main training function."""
    print("🚀 Starting Crack Detection Model Training...")

    # Setup paths
    paths = setup_paths()

    # Check if data exists
    if not paths['data_path'].exists():
        print(f"❌ Dataset not found at {paths['data_path']}")
        print("Please run generate_dataset.py first")
        return

    # Load data
    print("📂 Loading dataset...")
    image_paths, labels = load_data(paths['data_path'])
    print(
        f"Found {len(image_paths)} images ({sum(labels)} cracks, {len(labels)-sum(labels)} no-cracks)")

    # Create data loaders
    train_loader, val_loader = create_data_loaders(image_paths, labels)

    # Create model
    model = CrackDetectionModel(num_classes=2)

    # Check for GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Train model
    print("🏋️ Training model...")
    trained_model, history = train_model(
        model, train_loader, val_loader, num_epochs=5, device=device)

    # Load best model
    trained_model.load_state_dict(torch.load(
        'models_saved/best_crack_model.pth', map_location=device))

    # Evaluate
    print("📊 Evaluating model...")
    accuracy, report, y_true, y_pred, y_probs = evaluate_model(trained_model, val_loader, device=device)
    print(f"Validation Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(report)

    # Save model
    print("💾 Saving model...")
    torch.save(trained_model.state_dict(), paths['model_path'])

    # Save label encoder (though not needed for binary classification)
    label_encoder = {'no_crack': 0, 'crack': 1}
    joblib.dump(label_encoder, paths['label_encoder_path'])
    
    save_training_results(
        paths['results_dir'],
        history,
        y_true,
        y_pred,
        y_probs,
        accuracy,
        report
    )

    print("✅ Training complete!")
    print(f"Model saved to: {paths['model_path']}")
    print(f"Label encoder saved to: {paths['label_encoder_path']}")


if __name__ == "__main__":
    main()
