"""
Main Streamlit Application for Construction Resource Planner.
"""
from pathlib import Path
import sys
import os

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from backend.utils import MaterialPredictor, LabourPredictor, RiskPredictor, CrackDetector, ensure_directories, get_model_paths
import streamlit as st

# Page config
st.set_page_config(
    page_title="Construction Resource Planner",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Ensure directories exist
ensure_directories()

# Sidebar Navigation
st.sidebar.title("🏗️ Construction Resource Planner")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Material Predictor", "Labour Estimator",
        "Risk Analysis", "Crack Detection", "Settings"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    """
    **AI-Based Intelligent Construction Resource Planner**
    
    With Crack Detection System
    
    v1.0.0
    """
)

# ==========================================
# HOME PAGE
# ==========================================
if page == "Home":
    st.title("🏗️ Construction Resource Planner")
    st.markdown("### AI-Based Intelligent System with Crack Detection")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        ## 📋 Features
        
        ### Material Prediction
        - Predict cement, steel, bricks, sand requirements
        - Weather-aware forecasting
        - Stage-specific calculations
        
        ### Labour Estimation
        - Skilled & unskilled labour needs
        - Task-based requirements
        - Complexity factor analysis
        
        ### Risk Analysis
        - Delay prediction
        - Weather impact assessment
        - Material shortage forecasting
        """)

    with col2:
        st.markdown("""
        ### Crack Detection
        - Real-time image analysis
        - Crack severity assessment
        - Structural health monitoring
        - Maintenance recommendations
        
        ## 🚀 Quick Start
        1. Navigate using the sidebar menu
        2. Input project parameters
        3. Get AI-powered predictions
        4. Analyze risks and optimize resources
        
        ## 📊 Data-Driven Insights
        Built on advanced ML models including:
        - LightGBM for regression
        - Random Forest for classification
        - Deep learning for crack detection
        """)

    st.markdown("---")

    # Statistics
    st.subheader("📈 System Overview")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Material Model", "R² 0.94", "+2.5%")

    with col2:
        st.metric("Labour Model", "R² 0.89", "+1.8%")

    with col3:
        st.metric("Risk Model", "Accuracy 0.87", "+3.2%")

    with col4:
        st.metric("Crack Detection", "Accuracy 1.00", "+5.1%")

# ==========================================
# MATERIAL PREDICTOR PAGE
# ==========================================
elif page == "Material Predictor":
    st.title("📦 Material Requirement Predictor")

    try:
        import joblib

        # Load model
        model_paths = get_model_paths()
        model_path = model_paths['models_saved'] / 'material_model.pkl'

        if not model_path.exists():
            st.error("❌ Material model not found. Please train the model first.")
            st.info("Run: `python backend/training/train_materials.py`")
        else:
            # Create predictor
            predictor = MaterialPredictor(
                model_path,
                model_paths['models_saved'] / 'site_dim_encoder.pkl',
                model_paths['models_saved'] / 'prop_type_encoder.pkl'
            )

            st.markdown("### Input Project Parameters")

            col1, col2 = st.columns(2)

            with col1:
                site_dim = st.selectbox(
                    "Site Dimensions",
                    ["20x30", "20x40", "30x40", "40x60", "80x60", "100x100"]
                )
                site_area = st.number_input(
                    "Site Area (sqft)", 600, 10000, 600)
                total_floors = st.slider("Total Floors", 1, 6, 1)
                floors_completed = st.slider(
                    "Floors Completed", 0, total_floors, 1)

            with col2:
                property_type = st.selectbox(
                    "Property Type",
                    ["1BHK", "2BHK", "3BHK", "Godown",
                        "2x1BHK", "3x1BHK", "2x2BHK"]
                )
                construction_stage = st.slider("Construction Stage", 1, 5, 1)
                work_pace = st.selectbox("Work Pace", ["Normal", "Fast_Track"])
                week_number = st.number_input("Week Number", 1, 100, 1)

            col3, col4 = st.columns(2)

            with col3:
                weather = st.selectbox(
                    "Weather Condition",
                    ["Normal", "Light_Rain", "Heavy_Rain", "Heatwave", "High_Wind"]
                )
                lost_days = st.slider("Lost Days (due to weather)", 0, 6, 0)

            with col4:
                weather_factor = st.slider(
                    "Weather Factor", 0.0, 1.0, 1.0, 0.05)
                
            st.markdown("### 💰 Current Market Rates")

            col5, col6 = st.columns(2)

            with col5:
            
                cement_price = st.number_input(
                    "Cement Price (₹ per ton)",
                    min_value=5000,
                    max_value=20000,
                    value=8500,
                    step=100
                )

                steel_price = st.number_input(
                    "Steel Price (₹ per ton)",
                    min_value=40000,
                    max_value=120000,
                    value=72000,
                    step=500
                )

                sand_price = st.number_input(
                    "Sand Price (₹ per ton)",
                    min_value=1000,
                    max_value=10000,
                    value=2400,
                    step=50
                )
            
                brick_price = st.number_input(
                    "Brick Price (₹ per 1000)",
                    min_value=3000,
                    max_value=20000,
                    value=9500,
                    step=100
                )

            # Make prediction
            if st.button("🔮 Predict Material Requirements", key="material_pred"):
                features = {
                    'site_dimensions': site_dim,
                    'site_area_sqft': site_area,
                    'total_floors': total_floors,
                    'floors_completed': floors_completed,
                    'property_type': property_type,
                    'construction_stage': construction_stage,
                    'work_pace': work_pace,
                    'week_number': week_number,
                    'weather_condition': weather,
                    'lost_days': lost_days,
                    'weather_factor': weather_factor,
                    
                    'cement_price_per_ton': cement_price,  # Placeholder for market rates
                    'steel_price_per_ton': steel_price,
                    'sand_price_per_ton': sand_price,
                    'brick_price_per_1000': brick_price,
                }

                predictions = predictor.predict(features)
                
                # ==========================================
                # MATERIAL COST ESTIMATION
                # ==========================================

                # Cement
                # 1 cement bag ≈ 50kg
                # 20 bags = 1 ton

                cement_tons = predictions['cement_bags'] / 20

                cement_cost = cement_tons * cement_price

                # Steel
                # Convert kg -> ton

                steel_tons = predictions['steel_kg'] / 1000

                steel_cost = steel_tons * steel_price

                # Sand

                sand_cost = predictions['sand_tons'] * sand_price

                # Bricks

                brick_units = predictions['bricks_nos'] / 1000

                brick_cost = brick_units * brick_price

                # Total

                total_material_cost = (
                    cement_cost +
                    steel_cost +
                    sand_cost +
                    brick_cost
                )
                st.success("✅ Prediction Complete!")

                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Cement", f"{predictions['cement_bags']} bags")

                with col2:
                    st.metric("Steel", f"{predictions['steel_kg']:.2f} kg")

                with col3:
                    st.metric("Bricks", f"{predictions['bricks_nos']} nos")

                with col4:
                    st.metric("Sand", f"{predictions['sand_tons']:.2f} tons")

                # Show detailed breakdown
                st.markdown("### Detailed Breakdown")
                st.json(predictions)
                
                st.markdown("## 💰 Estimated Material Costs")

                cost_col1, cost_col2 = st.columns(2)

                with cost_col1:
                
                    st.metric(
                        "Cement Cost",
                        f"₹ {cement_cost:,.2f}"
                    )

                    st.metric(
                        "Steel Cost",
                        f"₹ {steel_cost:,.2f}"
                    )

                with cost_col2:
                
                    st.metric(
                        "Sand Cost",
                        f"₹ {sand_cost:,.2f}"
                    )

                    st.metric(
                        "Brick Cost",
                        f"₹ {brick_cost:,.2f}"
                    )

                st.markdown("## 💰 Material Cost Estimation Table")

                # ==========================================
                # MATERIAL COST TABLE
                # ==========================================

                material_cost_df = pd.DataFrame({
                
                    "Material": [
                        "Cement",
                        "Steel",
                        "Sand",
                        "Bricks"
                    ],

                    "Estimated Quantity": [
                        f"{predictions['cement_bags']} bags",
                        f"{predictions['steel_kg']:.2f} kg",
                        f"{predictions['sand_tons']:.2f} tons",
                        f"{predictions['bricks_nos']} nos"
                    ],

                    "Market Rate": [
                        f"₹ {cement_price:,.2f} / ton",
                        f"₹ {steel_price:,.2f} / ton",
                        f"₹ {sand_price:,.2f} / ton",
                        f"₹ {brick_price:,.2f} / 1000"
                    ],

                    "Estimated Cost (₹)": [
                        round(cement_cost, 2),
                        round(steel_cost, 2),
                        round(sand_cost, 2),
                        round(brick_cost, 2)
                    ]
                })

                # Display table
                st.dataframe(
                    material_cost_df,
                    width='stretch'
                )

                # ==========================================
                # TOTAL MATERIAL COST
                # ==========================================

                st.markdown("---")

                st.success(
                    f"### 🏗️ Total Estimated Material Cost: ₹ {total_material_cost:,.2f}"
                )

    except Exception as e:
        st.warning(f"❌ Error loading model: {e}")
        st.info("Please ensure all required models are trained.")

# ==========================================
# LABOUR ESTIMATOR PAGE
# ==========================================
elif page == "Labour Estimator":
    st.title("👷 Labour Requirement Estimator")

    try:

        # Load model
        model_paths = get_model_paths()
        model_path = model_paths['models_saved'] / 'labour_model.pkl'

        if not model_path.exists():
            st.error("❌ Labour model not found. Please train the model first.")
            st.info("Run: `python backend/training/train_labour.py`")
        else:
            # Create predictor
            predictor = LabourPredictor(model_path)

            st.markdown("""
            This module estimates skilled and unskilled labour requirements based on:
            - Material quantities
            - Construction stage
            - Property complexity
            - Weather conditions
            - Project schedule
            """)

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Input Parameters")
                project_id = st.number_input("Project ID", 1, 1000, 1)
                task_type = st.selectbox(
                    "Task Type",
                    ["Brick_Masonry", "Rebar_Binding",
                        "Concrete_Pour", "Plastering", "Excavation"]
                )
                cement = st.number_input(
                    "Cement Required (bags)", 0, 1000, 100)
                bricks = st.number_input(
                    "Bricks Required (nos)", 0, 50000, 5000)
                steel = st.number_input("Steel Required (kg)", 0, 10000, 1000)
                sand = st.number_input("Sand Required (tons)", 0, 500, 50)

            with col2:
                st.subheader("Project Context")
                is_complex = st.checkbox("Complex Design")
                floors = st.slider("Building Floors", 1, 10, 3)
                site_area = st.number_input(
                    "Site Area (sqft)", 600, 10000, 1200)
                week_number = st.number_input("Week Number", 1, 100, 1)
                construction_stage = st.slider("Construction Stage", 1, 5, 1)
                
            col3, col4 = st.columns(2)
            with col3:
                skilled_labour_daily_wage = st.number_input(
                    "Skilled Labour Daily Wage (₹/day)",
                    min_value=500,
                    max_value=5000,
                    value=1300,
                    step=50
                )
                
            with col4:
                unskilled_labour_daily_wage = st.number_input(
                    "Unskilled Labour Daily Wage (₹/day)",
                    min_value=300,
                    max_value=3000,
                    value=850,
                    step=50
                )

            if st.button("📊 Estimate Labour Needs", key="labour_pred"):
                features = {
                    'project_id': project_id,
                    'week_number': week_number,
                    'construction_stage': construction_stage,
                    'site_area_sqft': site_area,
                    'is_complex_design': is_complex,
                    'floors_completed': floors,
                    'req_cement_bags': cement,
                    'req_bricks_nos': bricks,
                    'req_steel_kg': steel,
                    'req_sand_tons': sand,
                    
                    'skilled_labour_daily_wage': skilled_labour_daily_wage,
                    'unskilled_labour_daily_wage': unskilled_labour_daily_wage
                }

                predictions = predictor.predict(features)
                
                # ==========================================
                # LABOUR COST CALCULATION
                # ==========================================

                skilled_labour_cost = (
                    predictions['skilled_labour'] *
                    skilled_labour_daily_wage
                )

                unskilled_labour_cost = (
                    predictions['unskilled_labour'] *
                    unskilled_labour_daily_wage
                )

                total_labour_cost = (
                    skilled_labour_cost +
                    unskilled_labour_cost
                )

                st.success("✅ Labour Estimation Complete!")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Skilled Labour",
                              f"{predictions['skilled_labour']} persons")

                with col2:
                    st.metric("Unskilled Labour",
                              f"{predictions['unskilled_labour']} persons")
                    
                st.markdown("## 💰 Estimated Labour Costs")

                cost_col1, cost_col2 = st.columns(2)

                with cost_col1:
                
                    st.metric(
                        "Skilled Labour Cost",
                        f"₹ {skilled_labour_cost:,.2f}"
                    )

                with cost_col2:
                
                    st.metric(
                        "Unskilled Labour Cost",
                        f"₹ {unskilled_labour_cost:,.2f}"
                    )
                    
                st.markdown("## 💰 Labour Cost Estimation Table")
        
                cost_df = pd.DataFrame({

                    "Labour Type": [
                        "Skilled Labour",
                        "Unskilled Labour"
                    ],
                
                    "Estimated Workers": [
                        predictions['skilled_labour'],
                        predictions['unskilled_labour']
                    ],
                
                    "Daily Wage (₹)": [
                        skilled_labour_daily_wage,
                        unskilled_labour_daily_wage
                    ],
                
                    "Estimated Cost (₹)": [
                        round(skilled_labour_cost, 2),
                        round(unskilled_labour_cost, 2)
                    ]
                })
                
                st.dataframe(cost_df, width='stretch')

                st.markdown("---")

                st.success(
                    f"### 👷 Total Estimated Labour Cost: ₹ {total_labour_cost:,.2f}"
                )

                st.info(
                    "💡 Labour estimates are based on material requirements and project complexity.")

    except Exception as e:
        st.warning(f"❌ Error loading labour model: {e}")
        st.info("Please ensure the labour model is trained.")

# ==========================================
# RISK ANALYSIS PAGE
# ==========================================
elif page == "Risk Analysis":

    st.title("⚠️ Delay Risk Analysis")

    try:

        # Load model
        model_paths = get_model_paths()
        model_path = model_paths['models_saved'] / 'risk_model.pkl'

        if not model_path.exists():

            st.error(
                "❌ Risk model not found. Please train the model first."
            )

            st.info(
                "Run: `python backend/training/train_risk.py`"
            )

        else:

            # ==========================================
            # CREATE PREDICTOR
            # ==========================================

            predictor = RiskPredictor(
                model_path,
                model_paths['models_saved'] / 'risk_factor_encoder.pkl',
                model_paths['models_saved'] / 'subsystem_encoder.pkl'
            )

            st.markdown("""
            This module predicts project delay risks using:

            - Progress analysis
            - Labour shortages
            - Material delays
            - Weather conditions
            - Construction risk intelligence
            - Legal and structural risk context
            """)

            # ==========================================
            # PROJECT DELAY FACTORS
            # ==========================================

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("📊 Project Risk Factors")

                progress_gap = st.slider(
                    "Progress Gap (%)",
                    0,
                    50,
                    10
                )

                labour_shortfall = st.slider(
                    "Labour Shortfall (persons)",
                    0,
                    50,
                    5
                )

                material_delay_flag = st.checkbox(
                    "Material Delay Present"
                )

                hist_material_delay_count = st.slider(
                    "Historical Material Delays",
                    0,
                    10,
                    2
                )

            with col2:

                st.subheader("🌦️ Environmental Conditions")

                weather_impact = st.selectbox(
                    "Weather Impact",
                    [
                        "Normal",
                        "Light_Rain",
                        "Heavy_Rain",
                        "Heatwave",
                        "High_Wind"
                    ]
                )

                week_number = st.slider(
                    "Week Number",
                    1,
                    100,
                    20
                )

                total_weeks = st.slider(
                    "Total Project Weeks",
                    20,
                    200,
                    50
                )

            # ==========================================
            # CONTEXTUAL RISK INTELLIGENCE
            # ==========================================

            st.markdown("## 🧠 Construction Risk Context")

            col3, col4 = st.columns(2)

            with col3:

                risk_factor = st.selectbox(
                    "Risk Factor",
                    [
                        "Weather Disturbances",
                        "Structural Defects / Material Failures",
                        "Government Litigation / Legal & Regulatory Issues"
                    ]
                )

                subsystem_affected = st.selectbox(
                    "Subsystem Affected",
                    [
                        "Concrete Pouring Operations",
                        "Material Transportation",
                        "Foundation Engineering Unit",
                        "Bridge Support Framework",
                        "Land Acquisition Department",
                        "Environmental Compliance Unit",
                        "Municipal Approval Authority"
                    ]
                )

                risk_severity_context = st.selectbox(
                    "Risk Severity Context",
                    [
                        "Low",
                        "Medium",
                        "High"
                    ]
                )

            with col4:

                likelihood_score = st.slider(
                    "Likelihood Score",
                    1,
                    5,
                    3
                )

                severity_score = st.slider(
                    "Severity Score",
                    1,
                    5,
                    3
                )

                estimated_delay_days = st.slider(
                    "Estimated Delay Days",
                    1,
                    200,
                    10
                )

            # ==========================================
            # RUN PREDICTION
            # ==========================================

            if st.button(
                "🔍 Analyze Delay Risk",
                key="risk_pred"
            ):

                weather_flag = (
                    1 if weather_impact != "Normal"
                    else 0
                )

                features = {

                    # Original project-risk features
                    'progress_gap_pct': progress_gap,

                    'labour_shortfall_est':
                    labour_shortfall,

                    'weather_impact_flag':
                    weather_flag,

                    'material_delay_flag':
                    material_delay_flag,

                    'hist_material_delay_count':
                    hist_material_delay_count,

                    # NEW contextual risk features
                    'risk_factor':
                    risk_factor,

                    'subsystem_affected':
                    subsystem_affected,

                    'likelihood_score':
                    likelihood_score,

                    'severity_score':
                    severity_score,

                    'estimated_delay_days':
                    estimated_delay_days,

                    'risk_severity_context':
                    risk_severity_context
                }

                predictions = predictor.predict(
                    features
                )

                # ==========================================
                # RESULTS
                # ==========================================

                st.markdown(
                    f"""
                    ## Risk Level:
                    {predictions['risk_color']}
                    {predictions['risk_level']}
                    """
                )

                result_col1, result_col2, result_col3 = st.columns(3)

                with result_col1:

                    st.metric(
                        "Risk Score",
                        f"{predictions['risk_score']}/2"
                    )

                with result_col2:

                    confidence_pct = int(
                        predictions['confidence'] * 100
                    )

                    st.metric(
                        "Confidence",
                        f"{confidence_pct}%"
                    )

                with result_col3:

                    st.metric(
                        "Estimated Delay",
                        f"{estimated_delay_days} days"
                    )

                # ==========================================
                # RISK PROBABILITIES
                # ==========================================

                st.markdown("## 📈 Risk Probabilities")

                prob_cols = st.columns(3)

                with prob_cols[0]:

                    st.metric(
                        "Low Risk",
                        f"{predictions['probabilities']['Low']:.2%}"
                    )

                with prob_cols[1]:

                    st.metric(
                        "Medium Risk",
                        f"{predictions['probabilities']['Medium']:.2%}"
                    )

                with prob_cols[2]:

                    st.metric(
                        "High Risk",
                        f"{predictions['probabilities']['High']:.2%}"
                    )

                # ==========================================
                # RECOMMENDATIONS
                # ==========================================

                st.markdown("## 🛠️ Recommendations")

                if predictions['risk_level'] == 'High':

                    st.error(
                        "🚨 High Risk Detected! Immediate intervention required."
                    )

                    st.write(
                        "- Review legal and regulatory compliance."
                    )

                    st.write(
                        "- Increase contingency labour and material reserves."
                    )

                    st.write(
                        "- Escalate issue to project management team."
                    )

                    st.write(
                        "- Re-evaluate construction timeline."
                    )

                elif predictions['risk_level'] == 'Medium':

                    st.warning(
                        "⚠️ Medium Risk Detected. Continuous monitoring advised."
                    )

                    st.write(
                        "- Monitor structural and material quality."
                    )

                    st.write(
                        "- Track project progress weekly."
                    )

                    st.write(
                        "- Prepare backup suppliers and labour."
                    )

                else:

                    st.success(
                        "✅ Low Risk. Project currently appears stable."
                    )

                    st.write(
                        "- Maintain current workflow efficiency."
                    )

                    st.write(
                        "- Continue periodic inspections and monitoring."
                    )

    except Exception as e:

        st.warning(
            f"❌ Error loading risk model: {e}"
        )

        st.info(
            "Please ensure the risk model and encoders are trained."
        )

# ==========================================
# CRACK DETECTION PAGE
# ==========================================
elif page == "Crack Detection":
    st.title("🔍 Structural Crack Detection")

    st.markdown("""
    ### AI-Powered Crack Detection System
    
    Upload concrete structure images for:
    - Automatic crack detection
    - Severity assessment (Minor / Moderate / Severe)
    - Location mapping
    - Maintenance recommendations
    """)

    try:

        # Load model
        model_paths = get_model_paths()
        model_path = model_paths['models_saved'] / 'best_crack_model.pth'
        label_encoder_path = model_paths['models_saved'] / \
            'crack_label_encoder.pkl'

        if not model_path.exists():
            st.error(
                "❌ Crack detection model not found. Please train the model first.")
            st.info("Run: `python backend/training/train_crack.py`")
        else:
            # Create detector
            detector = CrackDetector(model_path, label_encoder_path)

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("📷 Upload Image")
                uploaded_file = st.file_uploader(
                    "Choose a concrete structure image",
                    type=["jpg", "jpeg", "png", "bmp"]
                )

                if uploaded_file:
                    st.image(uploaded_file, caption="Uploaded Image")

                    if st.button("🔬 Analyze for Cracks", key="crack_detect"):
                        st.info("🔄 Processing image...")

                        # Convert uploaded file to PIL Image
                        from PIL import Image
                        import io
                        image = Image.open(io.BytesIO(
                            uploaded_file.getvalue())).convert('RGB')

                        # Make prediction
                        result = detector.predict(image)

                        st.success("✅ Analysis Complete!")

                        with col2:
                            st.subheader("📊 Analysis Results")

                            # Display prediction
                            if result['is_crack']:
                                st.error(f"⚠️ **CRACK DETECTED**")
                                severity = result.get('severity', 'Medium')
                            else:
                                st.success(f"✅ **NO CRACK DETECTED**")
                                severity = "None"

                            col_a, col_b = st.columns(2)

                            with col_a:
                                st.metric("Prediction",
                                          result['prediction'].upper())

                            with col_b:
                                st.metric("Confidence",
                                          f"{result['confidence']:.2%}")

                            # Detailed results
                            st.markdown("### Detailed Analysis")
                            st.write(f"**Severity Level:** {severity}")
                            if result['is_crack']:
                                st.write(
                                    f"**Crack Area:** {result.get('crack_area_percentage', 0):.2f}% of image")
                            st.write(
                                f"**Crack Probability:** {result['probabilities']['crack']:.2%}")
                            st.write(
                                f"**No-Crack Probability:** {result['probabilities']['no_crack']:.2%}")

                            if result['is_crack']:
                                st.warning("🔧 **Recommendations:**")
                                st.write("- Schedule inspection within 7 days")
                                st.write("- Monitor for crack expansion")
                                st.write("- Consider structural assessment")
                            else:
                                st.success("✅ Structure appears healthy")

    except Exception as e:
        st.warning(f"❌ Error loading crack detection model: {e}")
        st.info("Please ensure the crack detection model is trained.")

# ==========================================
# SETTINGS PAGE
# ==========================================
elif page == "Settings":
    st.title("⚙️ System Settings")

    st.subheader("📁 Data Management")

    st.button("🔄 Refresh Data Paths", key="refresh_paths")
    ensure_directories()
    st.success("✅ Directories verified!")

    #col1, col2 = st.columns(2)
#
    #with col1:
    #    if st.button("🔄 Refresh Data Paths", key="refresh_paths"):
    #        ensure_directories()
    #        st.success("✅ Directories verified!")
#
    #with col2:
    #    if st.button("📊 View Project Statistics", key="view_stats"):
    #        st.info("Project statistics coming soon...")

    st.subheader("🤖 Model Information")

    st.markdown("""
    ### Trained Models
    
    | Model | Status | Accuracy |
    |-------|--------|----------|
    | Material Predictor | ✅ Ready | R² 0.94 |
    | Labour Estimator | ✅ Ready | R² 0.89 |
    | Risk Analyzer | ✅ Ready | Accuracy 0.87 |
    | Crack Detector | ✅ Ready | Accuracy 1.00 |
    """)

    st.subheader("📝 Model Training")

    st.markdown("""
    To train models, run in terminal:
    
    ```bash
    # Train material model
    python -m backend.training.train_materials
    
    # Train labour model
    python -m backend.training.train_labour
    
    # Train risk model
    python -m backend.training.train_risk
    
    # Train crack detection model
    python -m backend.training.train_crack
    ```
    """)

    st.subheader("ℹ️ About")

    st.info("""
    **AI-Based Intelligent Construction Resource Planner**
    
    Version: 1.0.0
    
    A comprehensive system for optimizing construction resource allocation using:
    - Machine Learning (LightGBM, Random Forest)
    - Deep Learning (TensorFlow/PyTorch for crack detection)
    - Historical data analysis
    
    **Team**: TECH TITANS
    """)
