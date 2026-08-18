#!/bin/bash
# Quick setup script for macOS/Linux

echo "🚀 Construction Resource Planner - Setup Script"
echo "================================================"

# Check Python version
python_version=$(python3 --version)
echo "✓ Found Python: $python_version"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Install requirements
echo ""
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Setup project
echo ""
echo "Setting up project directories..."
python3 setup.py

echo ""
echo "✅ Setup Complete!"
echo ""
echo "Next steps:"
echo "  1. Activate virtual environment: source venv/bin/activate"
echo "  2. Copy CSV files to data/raw/"
echo "  3. Train models: python backend/training/train_materials.py"
echo "  4. Run app: streamlit run frontend/app.py"
