# AI-Based Intelligent Construction Resource Planner with Crack Detection

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Streamlit-red.svg)](https://streamlit.io/)
[![Machine
Learning](https://img.shields.io/badge/ML-LightGBM%20%7C%20Random%20Forest-green.svg)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen.svg)](README.md)

An AI/ML-powered **Smart Construction Resource Planner** that combines
construction resource prediction, labour estimation, project risk
analysis, and structural crack detection into a single interactive
Streamlit application.

The system is designed as an academic/engineering project to demonstrate
how machine learning can support construction planning and structural
maintenance workflows.

------------------------------------------------------------------------

## 📋 Overview

Construction projects require effective planning of materials, labour,
project schedules, and structural maintenance.

This project brings these tasks together into a single application with
four major analytical modules:

``` text
Construction Project Information
            │
            ├───────────────┐
            ↓               ↓
   Material Prediction   Labour Estimation
            │               │
            └───────┬───────┘
                    ↓
              Risk Analysis
                    │
                    ↓
        Construction Decision Support


Structural Image
        │
        ↓
  Crack Detection
        │
        ↓
Severity Assessment
        │
        ↓
Maintenance Recommendation
```

The application provides an interactive Streamlit interface through
which users can access the different prediction and analysis modules.

------------------------------------------------------------------------

# ✨ Key Features

## 🧱 Material Requirement Prediction

Estimates construction material requirements based on project
characteristics such as:

-   Site dimensions
-   Site area
-   Number of floors
-   Property type
-   Construction stage
-   Work pace
-   Project conditions

### Outputs

-   Cement requirement in bags
-   Steel requirement in kilograms
-   Brick requirement in numbers
-   Sand requirement in tons

------------------------------------------------------------------------

## 👷 Labour Estimation

Estimates the required workforce for construction activities.

The module considers factors such as:

-   Material requirements
-   Construction stage
-   Task characteristics
-   Site area
-   Project timeline
-   Productivity-related parameters
-   Building characteristics

### Outputs

-   Skilled labour requirement
-   Unskilled labour requirement

------------------------------------------------------------------------

## ⚠️ Construction Risk Analysis

Analyzes project conditions to estimate the potential risk of
construction delays.

The analysis considers factors such as:

-   Planned project progress
-   Actual project progress
-   Progress gaps
-   Material availability
-   Labour availability
-   Weather conditions
-   Material-related delays
-   Labour shortages
-   Historical delay-related information

### Outputs

-   Risk level
-   Delay-risk prediction
-   Supporting project-risk information

------------------------------------------------------------------------

## 🔍 Structural Crack Detection

The crack detection module analyzes structural images to identify and
assess visible cracks.

The module is intended to support preliminary structural maintenance
assessment.

### Capabilities

-   Crack detection
-   Crack localization
-   Severity assessment
-   Visual analysis of detected regions
-   Maintenance-oriented recommendations

### Input

Supported image formats include:

``` text
JPG
JPEG
PNG
BMP
```

### Output

The system can provide information such as:

-   Detected crack regions
-   Crack severity
-   Location-related information
-   Recommended maintenance actions

> **Note:** Crack analysis is intended as an engineering/academic
> decision-support feature and should not replace inspection by a
> qualified structural engineer.

------------------------------------------------------------------------

# 🏗️ System Architecture

The overall application follows a modular architecture:

``` text
                         ┌─────────────────────┐
                         │   Streamlit UI      │
                         └──────────┬──────────┘
                                    │
                ┌───────────────────┼───────────────────┐
                │                   │                   │
                ↓                   ↓                   ↓
        Material Predictor   Labour Estimator    Risk Analyzer
                │                   │                   │
                └───────────────────┼───────────────────┘
                                    ↓
                         Construction Insights


                         ┌─────────────────────┐
                         │ Structural Image    │
                         └──────────┬──────────┘
                                    ↓
                         ┌─────────────────────┐
                         │ Crack Detection     │
                         └──────────┬──────────┘
                                    ↓
                         ┌─────────────────────┐
                         │ Severity Assessment │
                         └──────────┬──────────┘
                                    ↓
                         ┌─────────────────────┐
                         │ Recommendations     │
                         └─────────────────────┘
```

The project separates application logic, data, models, notebooks, and
frontend components to make the codebase easier to maintain.

------------------------------------------------------------------------

# 📁 Project Structure

``` text
construction_resource_planner/
│
├── .streamlit/
│   └── Streamlit configuration
│
├── backend/
│   ├── models/
│   │   └── Model implementations
│   │
│   ├── training/
│   │   ├── train_materials.py
│   │   ├── train_labour.py
│   │   └── train_risk.py
│   │
│   └── utils/
│       ├── paths.py
│       ├── predictor.py
│       └── __init__.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── frontend/
│   ├── app.py
│   ├── pages/
│   ├── components/
│   └── __init__.py
│
├── models_saved/
│   └── Trained model artifacts
│
├── notebooks/
│   └── Jupyter notebooks
│
├── .gitignore
├── config.py
├── GETTING_STARTED.md
├── NOTEBOOK_INTEGRATION.md
├── QUICKSTART.md
├── README.md
├── requirements.txt
├── run_app.py
├── SETUP_COMPLETE.md
├── setup.py
├── setup.bat
└── setup.sh
```

------------------------------------------------------------------------

# 🛠️ Technology Stack

  -----------------------------------------------------------------------
  Technology                          Purpose
  ----------------------------------- -----------------------------------
  Python                              Application and ML development

  Streamlit                           Interactive web application

  Pandas                              Data processing

  NumPy                               Numerical computation

  Scikit-learn                        Machine learning utilities

  LightGBM                            Material and labour prediction

  Random Forest                       Risk classification

  TensorFlow / PyTorch                Deep-learning experimentation for
                                      crack detection

  OpenCV                              Image processing

  Pillow                              Image handling

  Matplotlib                          Visualization

  Seaborn                             Statistical visualization

  Plotly                              Interactive visualization

  Jupyter                             Data exploration and
                                      experimentation
  -----------------------------------------------------------------------

The exact package versions are defined in `requirements.txt`.

------------------------------------------------------------------------

# 🤖 Machine Learning Components

## Material Prediction Model

The material prediction module uses a **LightGBM Regressor** for
estimating construction material requirements.

### Prediction targets

``` text
Cement
Steel
Bricks
Sand
```

The model uses engineered project and construction features to generate
material estimates.

------------------------------------------------------------------------

## Labour Estimation Model

The labour module uses a **multi-output LightGBM-based approach** to
estimate:

``` text
Skilled Labour
Unskilled Labour
```

The prediction considers project and construction workload
characteristics.

------------------------------------------------------------------------

## Risk Analysis Model

The risk module uses a **Random Forest Classifier** for project-delay
risk analysis.

The model is designed around risk classes such as:

``` text
Low
Medium
High
```

The prediction incorporates project progress, resource availability,
weather-related conditions, and delay-related indicators.

------------------------------------------------------------------------

## Crack Detection

The crack detection component uses computer-vision/deep-learning
techniques for structural image analysis.

The project documentation identifies ResNet-based/custom CNN approaches
and TensorFlow/PyTorch as the relevant framework stack for this
component.

The exact trained architecture and final performance depend on the model
version present in the project.

------------------------------------------------------------------------

# 📊 Data

The project uses structured construction data for the resource-planning
modules.

The documented datasets include separate data for:

``` text
Material Requirements
Labour Requirements
Risk Analysis
```

Example material-prediction fields include:

``` text
project_id
week_number
site_dimensions
site_area_sqft
construction_stage
floors_completed
total_floors
property_type
work_pace
weather_condition
lost_days
weather_factor
req_cement_bags
req_steel_kg
req_bricks_nos
req_sand_tons
```

Example labour-related fields include:

``` text
project_id
week_number
construction_stage
task_type
site_area_sqft
productivity_rate
is_complex_design
floors_completed
req_cement_bags
req_bricks_nos
req_steel_kg
req_sand_tons
req_skilled_labour
req_unskilled_labour
```

Example risk-analysis fields include:

``` text
project_id
week_number
construction_stage
planned_progress_pct
actual_progress_pct
progress_gap_pct
material_avail_status
labour_avail_status
weather_condition
weather_impact_flag
material_delay_flag
hist_material_delay_count
labour_shortfall_est
risk_score_debug
delay_risk
```

Raw and processed datasets are kept under the `data/` directory.

------------------------------------------------------------------------

# 🚀 Installation

## Prerequisites

Make sure the following are installed:

-   Python 3.8 or later
-   pip
-   Git
-   A virtual environment (recommended)

## 1. Clone the Repository

``` bash
git clone <repository-url>
cd construction_resource_planner
```

## 2. Create a Virtual Environment

### Windows

``` bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux

``` bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Install Dependencies

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

# ▶️ Running the Application

Launch the Streamlit application with:

``` bash
streamlit run frontend/app.py
```

The application should become available at:

``` text
http://localhost:8501
```

You can also use the project launcher:

``` bash
python run_app.py
```

------------------------------------------------------------------------

# 🧪 Training the Models

The documented training scripts are located under:

``` text
backend/training/
```

### Material model

``` bash
python backend/training/train_materials.py
```

### Labour model

``` bash
python backend/training/train_labour.py
```

### Risk model

``` bash
python backend/training/train_risk.py
```

Generated model artifacts are stored under:

``` text
models_saved/
```

Actual model files are intentionally excluded from version control
through `.gitignore`.

------------------------------------------------------------------------

# ⚙️ Configuration

Project-level configuration is handled through:

``` text
config.py
```

Configuration can be used for parameters such as:

-   Model paths
-   Machine-learning parameters
-   Construction-related categories
-   Risk levels
-   Application settings
-   API-related configuration where applicable

Sensitive credentials should not be committed to the repository.

------------------------------------------------------------------------

# 🖥️ Application Workflow

The intended user workflow is:

``` text
1. Launch Streamlit application
              ↓
2. Select required construction module
              ↓
      ┌───────┼────────┐
      ↓       ↓        ↓
   Material Labour    Risk
   Prediction         Analysis
      │       │        │
      └───────┼────────┘
              ↓
       Construction
       Decision Support

              OR

        Upload Structural
             Image
              ↓
       Crack Detection
              ↓
      Severity Assessment
              ↓
      Maintenance Guidance
```

------------------------------------------------------------------------

# 🧱 Material Prediction Workflow

``` text
Project Information
        ↓
Feature Preparation
        ↓
Machine Learning Model
        ↓
Material Prediction
        ↓
Cement / Steel / Bricks / Sand
```

The output can assist with preliminary construction resource planning.

------------------------------------------------------------------------

# 👷 Labour Estimation Workflow

``` text
Project & Construction Information
                ↓
          Feature Preparation
                ↓
       Labour Prediction Model
                ↓
       ┌────────┴────────┐
       ↓                 ↓
 Skilled Labour    Unskilled Labour
```

------------------------------------------------------------------------

# ⚠️ Risk Analysis Workflow

``` text
Project Progress
      +
Material Availability
      +
Labour Availability
      +
Weather Conditions
      +
Historical Indicators
      ↓
Risk Classification
      ↓
Low / Medium / High
```

------------------------------------------------------------------------

# 🔍 Crack Detection Workflow

``` text
Structural Image
       ↓
Image Preprocessing
       ↓
Crack Detection
       ↓
Crack Localization
       ↓
Severity Assessment
       ↓
Maintenance Recommendation
```

The crack-detection component is intended to assist with preliminary
visual assessment of structural defects.

------------------------------------------------------------------------

# 📓 Notebooks

The `notebooks/` directory contains notebooks used for:

-   Data exploration
-   Model experimentation
-   Feature analysis
-   Training experiments
-   Development and testing

Notebook-specific integration and setup information is documented
separately in:

``` text
NOTEBOOK_INTEGRATION.md
```

------------------------------------------------------------------------

# 📚 Project Documentation

Additional documentation is available in the repository:

  File                        Purpose
  --------------------------- -----------------------------------------
  `README.md`                 Project overview and main documentation
  `GETTING_STARTED.md`        Getting started instructions
  `QUICKSTART.md`             Quick setup and execution guide
  `NOTEBOOK_INTEGRATION.md`   Notebook integration information
  `SETUP_COMPLETE.md`         Setup-related documentation

------------------------------------------------------------------------

# 🔐 Data and Model Management

The repository intentionally excludes large or generated artifacts from
Git version control.

Ignored resources include:

``` text
data/raw/
data/processed/
models_saved/
.streamlit/
logs/
*.log
.env
```

This keeps the source repository lightweight while allowing datasets and
trained models to be managed separately.

------------------------------------------------------------------------

# ⚠️ Limitations

This project is an academic/engineering prototype and should not be
treated as a production-grade construction management or structural
safety system.

Important limitations include:

-   Predictions depend on the quality and representativeness of the
    training data.
-   Material and labour estimates are model-based estimates.
-   Risk predictions are not guarantees of actual project outcomes.
-   Crack detection is intended for preliminary visual assessment.
-   Structural decisions should be validated by qualified professionals.
-   Model performance can vary across datasets and real-world
    conditions.
-   Environmental and site-specific conditions may not be completely
    represented by the available features.

------------------------------------------------------------------------

# 🔮 Future Improvements

Potential extensions include:

-   Real-time weather API integration
-   More comprehensive construction datasets
-   Improved material-cost estimation
-   Advanced labour productivity modelling
-   More detailed project-risk analysis
-   Improved crack segmentation and localization
-   Larger and more diverse structural-image datasets
-   Advanced deep-learning architectures for crack analysis
-   REST API deployment using FastAPI
-   Database integration
-   Model monitoring and versioning
-   Multi-user authentication
-   Cloud deployment
-   Mobile-friendly interface
-   Multi-language support
-   Automated project reporting

------------------------------------------------------------------------

# 🎓 Academic Purpose

This project demonstrates the application of **machine learning,
computer vision, and interactive web technologies to construction
engineering**.

It combines multiple ML-driven tasks into one application:

``` text
Machine Learning
       +
Data Processing
       +
Computer Vision
       +
Construction Engineering
       +
Interactive Visualization
```

The project is intended to demonstrate how AI-based decision-support
tools can be developed for construction resource planning and
preliminary structural maintenance analysis.

------------------------------------------------------------------------

# 👨‍💻 Author

**Zaid Sharieff**

AI/ML Student\
RV College of Engineering, Bengaluru

------------------------------------------------------------------------

# 📄 License

This project is intended for academic and educational use.

If a license is added to the repository, the README should be updated to
reference the corresponding license file.

------------------------------------------------------------------------

# 🙌 Acknowledgements

The project makes use of open-source technologies and libraries
including:

-   Python
-   Streamlit
-   Scikit-learn
-   LightGBM
-   TensorFlow
-   PyTorch
-   OpenCV
-   Pandas
-   NumPy
-   Matplotlib
-   Plotly
-   Jupyter

------------------------------------------------------------------------

## ⭐ Project Summary

**AI-Based Intelligent Construction Resource Planner with Crack
Detection** combines construction resource prediction and structural
image analysis into a unified Streamlit application.

The system provides:

``` text
🧱 Material Prediction
        +
👷 Labour Estimation
        +
⚠️ Risk Analysis
        +
🔍 Crack Detection
        ↓
🏗️ Construction Decision Support
```

Built as an academic AI/ML project to explore practical applications of
machine learning and computer vision in construction engineering.
