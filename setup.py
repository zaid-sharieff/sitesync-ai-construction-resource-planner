"""
Setup script for initial project configuration.
Run this after cloning to ensure all directories and files are ready.
"""
import os
import sys
from pathlib import Path


def setup_project():
    """Initialize project directories and files."""
    project_root = Path(__file__).parent.absolute()

    print("🔧 Setting up Construction Resource Planner...")

    # Create directories
    directories = [
        'data/raw',
        'data/processed',
        'models_saved',
        'backend/models',
        'backend/training',
        'backend/utils',
        'frontend/pages',
        'frontend/components',
        'notebooks',
        'logs',
    ]

    for directory in directories:
        path = project_root / directory
        path.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {directory}/")

    # Create __init__.py files
    init_files = [
        'backend/__init__.py',
        'backend/models/__init__.py',
        'backend/training/__init__.py',
        'backend/utils/__init__.py',
        'frontend/__init__.py',
        'frontend/pages/__init__.py',
        'frontend/components/__init__.py',
    ]

    for init_file in init_files:
        path = project_root / init_file
        if not path.exists():
            path.touch()
            print(f"  ✓ {init_file}")

    print("\n✅ Project setup complete!")
    print("\n📝 Next steps:")
    print("  1. Place your CSV files in data/raw/")
    print("  2. Run: python backend/training/train_materials.py")
    print("  3. Run: python frontend/app.py (or python run_app.py)")

    return True


if __name__ == "__main__":
    try:
        setup_project()
    except Exception as e:
        print(f"❌ Setup failed: {e}")
        sys.exit(1)
