@echo off
REM Quick setup script for Windows

echo.
echo 🚀 Construction Resource Planner - Setup Script
echo ================================================
echo.

REM Check Python version
python --version

REM Create virtual environment
echo.
echo Creating virtual environment...
python -m venv venv
call venv\Scripts\activate.bat

REM Install requirements
echo.
echo Installing dependencies...
python -m pip install --upgrade pip
pip install -r requirements.txt

REM Setup project
echo.
echo Setting up project directories...
python setup.py

echo.
echo ✅ Setup Complete!
echo.
echo Next steps:
echo   1. Activate virtual environment: venv\Scripts\activate.bat
echo   2. Copy CSV files to data\raw\
echo   3. Train models: python backend\training\train_materials.py
echo   4. Run app: streamlit run frontend\app.py
echo.
pause
