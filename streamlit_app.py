# -*- coding: utf-8 -*-
"""
streamlit_app.py

This script deploys the trained diabetes progression prediction model
as an interactive web application using Streamlit.
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.datasets import load_diabetes

# --- Configuration ---
MODEL_FILE = 'final_model.pkl'
FEATURE_INFO_FILE = 'feature_info.pkl'

# --- Custom Functions ---
@st.cache_resource
def load_assets():
    """Loads the model and feature information."""
    if not os.path.exists(MODEL_FILE):
        st.error(f"Model file '{MODEL_FILE}' not found. Please run 'python model_trainer.py' first.")
        st.stop()
    
    if not os.path.exists(FEATURE_INFO_FILE):
        st.error(f"Feature info file '{FEATURE_INFO_FILE}' not found. Please run 'python model_trainer.py' first.")
        st.stop()
        
    try:
        with open(MODEL_FILE, 'rb') as f:
            model = pickle.load(f)
        
        with open(FEATURE_INFO_FILE, 'rb') as f:
            feature_info = pickle.load(f)
            
        return model, feature_info['feature_names']
    
    except Exception as e:
        st.error(f"An error occurred while loading model assets: {e}")
        st.stop()

def get_feature_bounds():
    """
    Retrieves the min/max values for input features from the original dataset 
    to guide the Streamlit sliders, as the features are normalized.
    """
    try:
        data = load_diabetes(as_frame=True).frame
        # Exclude the target variable
        bounds = data.drop(columns=['target']).agg(['min', 'max']).to_dict()
        return bounds
    except Exception as e:
        st.warning(f"Could not load dataset for bounds: {e}. Using default range [-0.1, 0.2].")
        # Fallback bounds based on common normalized ranges
        return {name: {'min': -0.1, 'max': 0.2} for name in feature_names}


# --- Main Application ---
st.set_page_config(
    page_title="Diabetes Progression Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load model and feature names
model, feature_names = load_assets()
feature_bounds = get_feature_bounds()


st.markdown("""
<style>
.main-header {
    font-size: 2.5em;
    font-weight: 700;
    color: #4CAF50;
    text-align: center;
    padding-bottom: 20px;
}
.sidebar .stSlider label {
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">🩺 Diabetes Progression Prediction</p>', unsafe_allow_html=True)
st.markdown("Use the controls on the left to input patient features (normalized) and predict the disease progression score one year after baseline.")

# --- Sidebar for User Input ---
st.sidebar.header("Patient Input Features")
st.sidebar.markdown("*(Note: Features are normalized and mean-centered)*")

# Dictionary to store user inputs
input_data = {}

# Helper function to create sliders
def create_slider(feature_name, label):
    min_val = float(feature_bounds[feature_name]['min'])
    max_val = float(feature_bounds[feature_name]['max'])
    # Use the mean as a sensible default starting point
    default_val = (min_val + max_val) / 2
    
    # Determine the step size based on the range magnitude
    step = 0.01 if (max_val - min_val) < 0.5 else 0.001
    
    input_data[feature_name] = st.sidebar.slider(
        label,
        min_value=min_val,
        max_value=max_val,
        value=default_val,
        step=step,
        format='%.4f'
    )

# Map human-readable labels to feature names
feature_labels = {
    'age': 'Age (in years)',
    'sex': 'Sex (Binary)',
    'bmi': 'Body Mass Index (BMI)',
    'bp': 'Average Blood Pressure (BP)',
    's1': 'S1 (Total Serum Cholesterol)',
    's2': 'S2 (Low-Density Lipoproteins)',
    's3': 'S3 (High-Density Lipoproteins)',
    's4': 'S4 (Total Cholesterol / HDL)',
    's5': 'S5 (Log of Serum Triglycerides)',
    's6': 'S6 (Blood Sugar Level)'
}

# Create a slider for each feature
for feature in feature_names:
    create_slider(feature, feature_labels.get(feature, feature.capitalize()))

# --- Prediction Logic ---
if st.sidebar.button("Predict Progression Score", type="primary"):
    
    # 1. Prepare data for model
    # Convert input_data dictionary to a DataFrame in the correct order
    input_df = pd.DataFrame([input_data], columns=feature_names)
    
    # 2. Make Prediction
    try:
        prediction = model.predict(input_df)[0]
        
        # Clamp prediction to the known target range for realism (25 to 346)
        clamped_prediction = np.clip(prediction, 25, 346)
        
        # 3. Display Results
        st.subheader("Prediction Result")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                label="Predicted Disease Progression Score (1 Year)", 
                value=f"{clamped_prediction:.2f}",
                delta=f"(Raw: {prediction:.2f})" if (prediction < 25 or prediction > 346) else None
            )
            st.markdown("""
            <div style="font-size: 0.9em; color: #888;">
            *Target range for the dataset is 25 to 346.*
            </div>
            """, unsafe_allow_html=True)
            
        with col2:
            st.info(f"Using a **{model.__class__.__name__}** model with `R2 = {r2_score(load_diabetes().target, model.predict(load_diabetes().data)):.2f}` on the full dataset.")
            st.success("Prediction complete!")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

# --- Footer/Model Info ---
st.markdown("---")
st.caption(f"Model: {model.__class__.__name__} | Best Parameters: {model.get_params()}")
st.caption("Disclaimer: This application is for educational and demonstrative purposes only and should not be used for medical decisions.")
