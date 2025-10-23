import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import joblib
import shap
import io
import os
import sys
from pathlib import Path
from streamlit_option_menu import option_menu

# Import data processing functions
sys.path.append(str(Path(__file__).parent))
try:
    from utils.data_processing import preprocess_data, prepare_features, split_data
except ImportError:
    # If running from the app directory
    from .utils.data_processing import preprocess_data, prepare_features, split_data

# Add utils to path
sys.path.append(str(Path(__file__).parent))

# Import custom modules
from utils.data_processing import preprocess_data, prepare_features, split_data
from utils.model_training import ModelTrainer
from utils.visualization import DataVisualizer

# Set page configuration
st.set_page_config(
    page_title="Customer Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with dark theme and background image
st.markdown(
    """
    <style>
    /* Main layout with split background */
    .stApp {
        display: flex;
        min-height: 100vh;
        margin: 0;
        padding: 0;
    }
    
    /* Left sidebar with gradient */
    section[data-testid="stSidebar"] {
        background: #1a365d !important;
        color: #ffffff !important;
        min-width: 250px !important;
        max-width: 300px !important;
    }
    
    /* Sidebar text */
    section[data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    
    /* Sidebar links and buttons */
    section[data-testid="stSidebar"] .stButton>button,
    section[data-testid="stSidebar"] .stDownloadButton>button {
        background-color: #2c5282 !important;
        color: white !important;
        border: 1px solid #2c5282 !important;
        font-weight: 500 !important;
    }
    
    section[data-testid="stSidebar"] .stButton>button:hover,
    section[data-testid="stSidebar"] .stDownloadButton>button:hover {
        background-color: #2b6cb0 !important;
        border-color: #2b6cb0 !important;
    }
    
    /* Main content area with light background */
    .main .block-container,
    .stApp > div:first-child > div:first-child > div {
        background-color: #f8f9fa !important;
        padding: 2rem 3rem !important;
        margin: 0 !important;
        width: 100%;
        max-width: 100% !important;
        box-shadow: none;
        color: #1a1a1a !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        line-height: 1.6;
    }
    
    /* Remove any background from the main app */
    .stApp > div:first-child {
        background: none !important;
    }
    
    /* Text colors for light theme - Enhanced Contrast */
    .main .block-container, 
    .main .block-container p, 
    .main .block-container li,
    .main .block-container div,
    .main .block-container span {
        color: #1a1a1a !important;
        font-size: 1.05rem !important;
        line-height: 1.6 !important;
    }
    
    /* Headings with better contrast */
    .main .block-container h1,
    .main .block-container h2,
    .main .block-container h3,
    .main .block-container h4,
    .main .block-container h5,
    .main .block-container h6 {
        color: #1a1a1a !important;
        font-weight: 600 !important;
        margin: 1.5em 0 0.8em 0 !important;
    }
    
    /* Headers in main content */
    .main h1, .main h2, .main h3, .main h4, .main h5, .main h6 {
        color: #2c3e50 !important;
        border-bottom: 1px solid #eaeaea;
        padding-bottom: 10px;
        margin-top: 1.5em;
    }
    
    /* Text colors for light theme */
    .main .block-container h1, 
    .main .block-container h2, 
    .main .block-container h3, 
    .main .block-container h4, 
    .main .block-container h5, 
    .main .block-container h6 {
        color: #2c3e50 !important;
        text-shadow: none !important;
        border-bottom: 1px solid #eaeaea;
        padding-bottom: 10px;
        margin-top: 1.5em;
    }
    
    /* Main text styles */
    body, .stText, .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown strong, .stMarkdown em {
        color: #2c3e50 !important;
        text-shadow: none !important;
    }
    
    /* Make headings more prominent */
    h1, h2, h3, h4, h5, h6 {
        color: #2c3e50 !important;
        text-shadow: none !important;
    }
    
    /* Progress bars */
    .main .block-container .stProgress {
        margin: 1.5rem 0 !important;
    }
    
    .main .block-container .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #2563eb, #3b82f6) !important;
        border-radius: 4px !important;
        height: 8px !important;
    }
    
    .main .block-container .stProgress > div > div > div:first-child {
        background-color: #e2e8f0 !important;
        border-radius: 4px !important;
        height: 8px !important;
    }
    
    /* Progress bar */
    .stProgress > div > div > div > div {
        background-color: #4fc3f7 !important;
    }
    
    /* Tabs - Enhanced styling */
    .stTabs [role="tab"],
    .main .block-container .stTabs [role="tab"] {
        color: #4a5568 !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        padding: 0.75rem 1.5rem !important;
        margin: 0 0.25rem !important;
        background-color: #f8fafc !important;
        border: 1px solid #e2e8f0 !important;
        border-bottom: none !important;
        border-radius: 8px 8px 0 0 !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 -2px 4px rgba(0,0,0,0.05) !important;
    }
    
    .main .block-container .stTabs [aria-selected="true"] {
        background-color: #ffffff !important;
        color: #2563eb !important;
        border-bottom: 3px solid #2563eb !important;
        font-weight: 700 !important;
        transform: translateY(1px);
    }
    
    .main .block-container .stTabs [role="tabpanel"] {
        border-top-left-radius: 0 !important;
        border-top-right-radius: 0 !important;
        border-top: none !important;
        padding: 1.5rem !important;
    }
    
    /* Active tab */
    .stTabs [aria-selected="true"],
    .main .block-container .stTabs [aria-selected="true"] {
        background-color: #ffffff !important;
        color: #1a56db !important;
        border-bottom: 3px solid #1a56db !important;
        box-shadow: 0 -2px 8px rgba(0,0,0,0.05) !important;
        transform: translateY(-1px);
    }
    
    /* Buttons - Enhanced styling */
    .stButton>button,
    .main .block-container .stButton>button {
        background: linear-gradient(45deg, #4a90e2, #357abd) !important;
        color: white !important;
        border: none !important;
        padding: 14px 28px !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 16px !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1) !important;
    }
    
    .stButton>button:hover,
    .main .block-container .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15) !important;
    }
    
    .stButton>button:active,
    .main .block-container .stButton>button:active {
        transform: translateY(0);
        box-shadow: 0 2px 4px rgba(0,0,0,0.1) !important;
    }
    
    /* Input fields - Enhanced visibility */
    .stTextInput input, 
    .stNumberInput input, 
    .stTextArea textarea, 
    .stSelectbox select,
    .main .block-container .stTextInput input, 
    .main .block-container .stNumberInput input, 
    .main .block-container .stTextArea textarea, 
    .main .block-container .stSelectbox select {
        color: #000000 !important;
        background-color: #ffffff !important;
        border: 2px solid #4a90e2 !important;
        border-radius: 8px !important;
        padding: 12px 16px !important;
        font-size: 16px !important;
        font-weight: 500 !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1) !important;
        transition: all 0.2s ease !important;
    }
    
    /* Input field hover state */
    .main .block-container .stTextInput input:hover, 
    .main .block-container .stNumberInput input:hover, 
    .main .block-container .stTextArea textarea:hover, 
    .main .block-container .stSelectbox select:hover {
        border-color: #b3b3b3 !important;
    }
    
    /* Focus states */
    .main .block-container .stTextInput input:focus, 
    .main .block-container .stNumberInput input:focus, 
    .main .block-container .stTextArea textarea:focus, 
    .main .block-container .stSelectbox select:focus {
        border-color: #4a90e2 !important;
        box-shadow: 0 0 0 3px rgba(74, 144, 226, 0.25) !important;
        outline: none !important;
        background-color: #ffffff !important;
        color: #000000 !important;
    }
    
    /* Cards and containers - light theme */
    .main .block-container .stAlert, 
    .main .block-container .stDataFrame, 
    .main .block-container .stSelectbox, 
    .main .block-container .stTextInput, 
    .main .block-container .stNumberInput, 
    .main .block-container .stTextArea, 
    .main .block-container .stSelectbox > div, 
    .main .block-container .stTextInput > div, 
    .main .block-container .stNumberInput > div,
    .main .block-container .stDataFrame,
    .main .block-container .stTable,
    .main .block-container .element-container,
    .main .block-container .stDataFrame,
    .main .block-container .stDataFrame > div,
    .main .block-container .stAlert,
    .main .block-container .stMarkdown,
    .main .block-container .stExpander,
    .main .block-container .stTabs > div > div,
    .main .block-container .stTabs [role="tabpanel"] {
        background-color: #ffffff !important;
        border: 1px solid #d1d5db !important;
        border-radius: 12px !important;
        padding: 1.5rem !important;
        margin-bottom: 1.5rem !important;
        box-shadow: 0 2px 15px rgba(0, 0, 0, 0.05) !important;
        color: #1a1a1a !important;
        transition: all 0.3s ease !important;
    }
    
    /* Hover effect for containers */
    .main .block-container .element-container:hover,
    .main .block-container .stDataFrame:hover,
    .main .block-container .stAlert:hover {
        box-shadow: 0 5px 20px rgba(0, 0, 0, 0.1) !important;
        transform: translateY(-2px);
    }
    
    .main .block-container .stTextArea textarea:focus, 
    .main .block-container .stSelectbox select:focus {
        border-color: #4a90e2 !important;
        box-shadow: 0 0 0 3px rgba(74, 144, 226, 0.25) !important;
        outline: none !important;
        background-color: #ffffff !important;
        color: #000000 !important;
    }
    
        border-bottom: 3px solid #4a90e2 !important;
    }
    
    .main .block-container .stTabs [data-baseweb="tab"]:hover {
        color: #4a90e2 !important;
        background-color: rgba(74, 144, 226, 0.05) !important;
    }
    
    /* Tables - Enhanced Styling */
    .main .block-container table.dataframe {
        background-color: #ffffff !important;
        color: #2c3e50 !important;
        border-collapse: separate;
        border-spacing: 0;
        border-radius: 8px;
        overflow: hidden;
        width: 100%;
        margin: 1rem 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    
    .main .block-container table.dataframe th {
        background-color: #4a90e2 !important;
        color: white !important;
        font-weight: 600;
        padding: 12px 15px;
        text-align: left;
    }
    
    .main .block-container table.dataframe td {
        padding: 10px 15px;
        border-bottom: 1px solid #f0f0f0;
        vertical-align: middle;
    }
    
    .main .block-container table.dataframe tr:nth-child(even) {
        background-color: #f9f9f9 !important;
    }
    
    .main .block-container table.dataframe tr:hover {
        background-color: #f0f7ff !important;
    }
    
    /* Plotly chart styling - better contrast */
    .js-plotly-plot .plotly, .js-plotly-plot .plotly div {
        color: #f0f0f0 !important;
    }
    
    /* Make sure plotly tooltips are visible */
    .svg-container {
        background-color: transparent !important;
    }
    
    .plotly .main-svg {
        background-color: transparent !important;
    }
    
    .plotly .legendtext {
        fill: #f0f0f0 !important;
    }
    
    /* Fix for plotly modebar */
    .modebar {
        background-color: rgba(40, 45, 60, 0.9) !important;
        border: 1px solid rgba(100, 110, 140, 0.3) !important;
        border-radius: 4px !important;
    }
    
    /* Custom scrollbar - more visible */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(30, 35, 45, 0.8);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: #4a90e2;
        border-radius: 4px;
        border: 2px solid rgba(30, 35, 45, 0.8);
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: #1a73e8;
    }
    
    /* Fix for Streamlit's main content area */
    .main .block-container {
        padding: 2rem 2.5rem;
    }
    
    /* Fix for Streamlit's sidebar */
    .css-1d391kg {
        padding: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'features' not in st.session_state:
    st.session_state.features = []
if 'preprocessed' not in st.session_state:
    st.session_state.preprocessed = False
if 'X' not in st.session_state:
    st.session_state.X = None
if 'y' not in st.session_state:
    st.session_state.y = None
if 'X_train' not in st.session_state:
    st.session_state.X_train, st.session_state.X_test = None, None
    st.session_state.y_train, st.session_state.y_test = None, None
if 'model_results' not in st.session_state:
    st.session_state.model_results = None
if 'best_model' not in st.session_state:
    st.session_state.best_model = None
if 'visualizer' not in st.session_state:
    st.session_state.visualizer = DataVisualizer()
if 'target_column' not in st.session_state:
    st.session_state.target_column = 'churn'  # Default target column

# Sidebar navigation
with st.sidebar:
    st.markdown("""
        <div style='text-align: center; margin-bottom: 30px;'>
            <h1 style='color: #4fc3f7; margin-bottom: 10px;'>🔮 Churn Predictor</h1>
            <div style='height: 2px; background: linear-gradient(90deg, #4fc3f7, transparent); margin: 10px 0 20px 0;'></div>
        </div>
    """, unsafe_allow_html=True)
    
    selected = option_menu(
        menu_title=None,
        options=["Home", "Data Upload", "EDA", "Model Training", "Predictions", "Explainability"],
        icons=["house", "cloud-upload", "bar-chart", "gear", "graph-up", "lightbulb"],
        default_index=0,
        styles={
            "container": {
                "padding": "10px 5px",
                "background-color": "rgba(30, 30, 30, 0.8)",
                "border-radius": "10px"
            },
            "nav-link": {
                "font-size": "16px",
                "text-align": "left",
                "margin": "5px 0",
                "color": "#e0e0e0",
                "border-radius": "5px",
                "padding": "8px 15px"
            },
            "nav-link:hover": {
                "background-color": "rgba(79, 195, 247, 0.1)",
                "color": "#4fc3f7"
            },
            "nav-link-selected": {
                "background-color": "#1976d2",
                "color": "white",
                "font-weight": "500"
            },
            "icon": {
                "margin-right": "10px"
            }
        }
    )
    
    st.markdown("""
        <div style='margin-top: 30px; padding: 15px; background: rgba(30, 30, 30, 0.8); border-radius: 10px;'>
            <h4 style='color: #4fc3f7; margin-bottom: 10px;'>💡 Quick Tips</h4>
            <ul style='padding-left: 20px; margin: 0; color: #e0e0e0;'>
                <li>Upload your dataset to get started</li>
                <li>Explore data in the EDA section</li>
                <li>Train multiple models</li>
                <li>Get predictions and insights</li>
            </ul>
        </div>
    """, unsafe_allow_html=True)

# Home Page
if selected == "Home":
    # Main container
    st.markdown("""
    <div style='background: rgba(30, 30, 30, 0.8); padding: 30px; border-radius: 15px; box-shadow: 0 4px 20px rgba(0,0,0,0.2);'>
        <h1 style='color: #4fc3f7; text-align: center; margin-bottom: 20px;'>🚀 Customer Churn Prediction Dashboard</h1>
        <div style='height: 2px; background: linear-gradient(90deg, #4fc3f7, transparent); margin: 0 auto 30px; width: 50%;'></div>
    """, unsafe_allow_html=True)
    
    # About This Dashboard
    st.markdown("""
    <div style='background: rgba(25, 118, 210, 0.2); padding: 20px; border-radius: 10px; margin-bottom: 30px; border-left: 4px solid #4fc3f7;'>
        <h3 style='color: #4fc3f7; margin-top: 0;'>📊 About This Dashboard</h3>
        <p style='color: #e0e0e0;'>Leverage the power of machine learning to predict customer churn and take proactive measures to retain your valuable customers.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Features Row
    st.markdown("""
        <style>
            .feature-card {
                background: #ffffff;
                padding: 20px;
                border-radius: 10px;
                border-top: 3px solid #1976d2;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                height: 100%;
                display: flex;
                flex-direction: column;
                transition: transform 0.3s ease, box-shadow 0.3s ease;
            }
            .feature-card:hover {
                transform: translateY(-5px);
                box-shadow: 0 6px 12px rgba(0,0,0,0.15);
            }
            .feature-card h4 {
                color: #1976d2;
                margin: 0 0 12px 0;
                font-size: 18px;
                font-weight: 600;
            }
            .feature-card p {
                color: #424242;
                font-size: 14px;
                line-height: 1.5;
                margin: 0;
                flex-grow: 1;
            }
        </style>
    """, unsafe_allow_html=True)

    # Create columns with medium gap and adjust spacing with CSS
    col1, col2, col3 = st.columns(3, gap="medium")
    
    # Add custom CSS for consistent card spacing
    st.markdown("""
        <style>
            .st-emotion-cache-1q1f0x5 {
                gap: 20px !important;
            }
        </style>
    """, unsafe_allow_html=True)
    
    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <h4>🔍 Data Exploration</h4>
                <p>Explore your customer data with interactive visualizations and statistical insights to uncover valuable patterns and trends.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <h4>🤖 ML Models</h4>
                <p>Train and compare multiple machine learning models with just a few clicks to find the best performing one for your data.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    with col3:
        st.markdown(
            """
            <div class="feature-card">
                <h4>📈 Predictions</h4>
                <p>Get accurate churn predictions for your customer base and take proactive measures to improve retention.</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    # How to Use Section
    st.markdown(
        """
        <h3 style='color: #1976d2; margin: 30px 0 15px 0; padding-bottom: 10px; border-bottom: 2px solid #e0e0e0;'>🛠️ How to Use</h3>
        """,
        unsafe_allow_html=True
    )
    
    # Steps
    steps = [
        {"title": "Upload Your Data", "description": "Go to the 'Data Upload' page and upload your customer data in CSV format."},
        {"title": "Explore & Preprocess", "description": "Use the EDA section to understand your data and preprocess it for modeling."},
        {"title": "Train Models", "description": "Train and compare different machine learning models to find the best performer."},
        {"title": "Make Predictions", "description": "Use the trained model to predict churn for new or existing customers."}
    ]
    
    for i, step in enumerate(steps, 1):
        st.markdown(
            f"""
            <div style='display: flex; align-items: flex-start; gap: 15px; background: #ffffff; padding: 18px; border-radius: 8px; margin-bottom: 12px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); border-left: 4px solid #1976d2;'>
                <div style='background: #1976d2; color: white; width: 28px; height: 28px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex-shrink: 0; font-size: 14px; font-weight: bold;'>{i}</div>
                <div>
                    <h4 style='margin: 0 0 6px 0; color: #212121; font-size: 16px;'>{step['title']}</h4>
                    <p style='margin: 0; color: #424242; font-size: 14px; line-height: 1.5;'>{step['description']}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    # CTA Button
    st.markdown(
        """
        <div style='text-align: center; margin: 40px 0;'>
            <a href='#data-upload' style='background: linear-gradient(45deg, #1565c0, #00838f); color: white; padding: 14px 36px; border-radius: 30px; text-decoration: none; font-weight: 600; display: inline-block; transition: all 0.3s ease; box-shadow: 0 4px 15px rgba(21, 101, 192, 0.4); font-size: 16px;'>
                Get Started Now →
            </a>
            <p style='color: #616161; margin-top: 15px; font-size: 15px; letter-spacing: 0.3px;'>No credit card required. Start predicting churn in minutes.</p>
        </div>
        
        <!-- Close main container -->
        </div>
        """,
        unsafe_allow_html=True
    )
    

# Data Upload Page
elif selected == "Data Upload":
    st.title("📤 Data Upload & Preprocessing")
    st.markdown("---")
    
    # File upload
    uploaded_file = st.file_uploader("Upload your dataset (CSV)", type=["csv"])
    
    if uploaded_file is not None:
        try:
            # Load data
            df = pd.read_csv(uploaded_file)
            
            # Basic data validation
            if len(df) < 10:  # Arbitrary minimum rows
                st.warning("Dataset has very few rows. Results may not be reliable.")
            
            # Check for empty columns
            empty_cols = df.columns[df.isnull().all()].tolist()
            if empty_cols:
                st.warning(f"The following columns are completely empty and will be removed: {', '.join(empty_cols)}")
                df = df.drop(columns=empty_cols)
            
            st.session_state.df = df
            
            # Display basic info
            st.subheader("Dataset Overview")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Number of Rows", df.shape[0])
                st.metric("Number of Columns", df.shape[1])
            with col2:
                st.metric("Missing Values", df.isnull().sum().sum())
                st.metric("Duplicate Rows", df.duplicated().sum())
            
            # Let user select target column with smart default
            default_col = None
            possible_targets = ['churn', 'target', 'class', 'label', 'outcome']
            for col in possible_targets:
                if col in df.columns:
                    default_col = col
                    break
            
            if default_col is None and len(df.columns) > 0:
                default_col = df.columns[-1]  # Default to last column if no common target found
            
            target_col = st.selectbox(
                "Select target column (the variable you want to predict)",
                df.columns,
                index=list(df.columns).index(default_col) if default_col in df.columns else 0
            )
            
            # Show target distribution
            st.subheader("Target Distribution")
            if target_col in df.columns:
                target_counts = df[target_col].value_counts()
                if len(target_counts) < 10:  # Only show if not too many unique values
                    st.bar_chart(target_counts)
                    st.write(f"Class distribution: {dict(target_counts)}")
                else:
                    st.warning(f"Target column '{target_col}' has {len(target_counts)} unique values. "
                             "This might be a regression problem or the wrong column was selected as target.")
            
            st.session_state.target_column = target_col
            
            # Preprocess data
            if st.button("🔧 Preprocess Data"):
                with st.spinner("Preprocessing data. This may take a moment..."):
                    try:
                        # Make a copy of the dataframe to avoid modifying the original
                        df_working = df.copy()
                        
                        # Check if target column has enough samples
                        min_samples = 2  # Minimum samples per class
                        class_counts = df_working[target_col].value_counts()
                        
                        if len(class_counts) < 2:
                            st.error(f"Error: The target column '{target_col}' has only {len(class_counts)} unique value(s). "
                                    "At least 2 different values are needed for classification.")
                        else:
                            # Try with automatic handling of small classes
                            df_processed, label_encoders = preprocess_data(
                                df_working, 
                                target_column=target_col,
                                min_samples_per_class=1  # Allow small classes initially
                            )
                            
                            # Check if we still have at least 2 classes after preprocessing
                            if target_col in df_processed.columns and df_processed[target_col].nunique() < 2:
                                st.error("Not enough samples for classification after preprocessing. "
                                        "Please check your data and target column selection.")
                            else:
                                # Store the processed data and metadata in session state
                                st.session_state.df = df_processed
                                st.session_state.label_encoders = label_encoders
                                st.session_state.preprocessed = True
                                st.session_state.target_column = target_col
                                
                                # Prepare features and split data
                                try:
                                    X, y, scaler = prepare_features(df_processed, target_col)
                                    X_train, X_test, y_train, y_test = split_data(X, y)
                                    
                                    # Store all necessary variables in session state
                                    st.session_state.X_train = X_train
                                    st.session_state.X_test = X_test
                                    st.session_state.y_train = y_train
                                    st.session_state.y_test = y_test
                                    st.session_state.scaler = scaler
                                    st.session_state.X = X
                                    st.session_state.y = y
                                    
                                    # Show success message
                                    st.success("✅ Data preprocessing completed successfully!")
                                    
                                    # Show preprocessing summary
                                    st.subheader("Preprocessing Summary")
                                    
                                    col1, col2 = st.columns(2)
                                    with col1:
                                        st.metric("Original Rows", df.shape[0])
                                        st.metric("Original Columns", df.shape[1])
                                    with col2:
                                        st.metric("Processed Rows", df_processed.shape[0])
                                        st.metric("Processed Columns", df_processed.shape[1])
                                    
                                    st.subheader("Processed Data Preview")
                                    st.dataframe(df_processed.head())
                                    
                                    # Show class distribution after preprocessing
                                    st.subheader("Class Distribution After Preprocessing")
                                    processed_counts = df_processed[target_col].value_counts()
                                    fig = px.bar(
                                        x=processed_counts.index.astype(str),
                                        y=processed_counts.values,
                                        labels={'x': 'Class', 'y': 'Count'},
                                        title='Class Distribution After Preprocessing',
                                        color=processed_counts.values,
                                        color_continuous_scale='Viridis'
                                    )
                                    st.plotly_chart(fig, use_container_width=True)
                                    st.write(f"Class distribution: {dict(processed_counts)}")
                                    
                                except Exception as e:
                                    st.error(f"❌ Error during feature preparation: {str(e)}")
                                    st.session_state.preprocessed = False
                                    
                    except Exception as e:
                        st.error(f"❌ Error during preprocessing: {str(e)}")
                        st.session_state.preprocessed = False
                        
                        # Show debug info
                        with st.expander("Debug Information"):
                            st.write("### Data Types")
                            st.write(df.dtypes)
                            st.write("### Target Column Info")
                            if target_col in df.columns:
                                st.write(f"Unique values: {df[target_col].nunique()}")
                                st.write(f"Value counts: {dict(df[target_col].value_counts().head(10))}")
                            else:
                                st.error(f"Target column '{target_col}' not found in the dataset")
                        
                        st.success("✅ Data preprocessed successfully!")
                    except Exception as e:
                        st.error(f"Error during preprocessing: {str(e)}")
                
        except Exception as e:
            st.error(f"Error loading file: {str(e)}")

# EDA Page
elif selected == "EDA":
    st.title("📊 Exploratory Data Analysis")
    st.markdown("---")
    
    if 'df' not in st.session_state or st.session_state.df is None:
        st.warning("Please upload and preprocess your data first on the Data Upload page.")
    elif not st.session_state.preprocessed:
        st.warning("Please preprocess your data first on the Data Upload page.")
    else:
        try:
            # Check if we have the target variable
            if 'y' not in st.session_state or st.session_state.y is None:
                st.error("Target variable not found. Please preprocess your data again.")
            else:
                # Check if we have target data
                if 'y' not in st.session_state or st.session_state.y is None:
                    st.error("Target variable not found. Please preprocess your data first.")
                else:
                    # Churn Distribution
                    st.subheader("Churn Distribution")
                    try:
                        fig = st.session_state.visualizer.plot_churn_distribution(
                            st.session_state.y,
                            title='Churn vs Non-Churn Customers'
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.error(f"Error generating churn distribution: {str(e)}")
                        st.info("This might be because the target column doesn't contain valid classification data.")
                        
                        # Show debug info
                        with st.expander("Debug Information"):
                            st.write("### Target Variable Info")
                            if 'y' in st.session_state and st.session_state.y is not None:
                                st.write(f"Type: {type(st.session_state.y)}")
                                st.write(f"Shape: {st.session_state.y.shape if hasattr(st.session_state.y, 'shape') else 'N/A'}")
                                st.write(f"Sample values: {st.session_state.y[:5] if hasattr(st.session_state.y, '__getitem__') else 'N/A'}")
                            else:
                                st.write("Target variable 'y' is not available in session state")
                                
                            st.write("\n### Available Session State Keys:")
                            st.write(list(st.session_state.keys()))
                    with st.expander("Debug Information"):
                        st.write("### Target Variable Info")
                        if 'y' in st.session_state and st.session_state.y is not None:
                            st.write(f"Type: {type(st.session_state.y)}")
                            st.write(f"Shape: {st.session_state.y.shape if hasattr(st.session_state.y, 'shape') else 'N/A'}")
                            st.write(f"Sample values: {st.session_state.y[:5] if hasattr(st.session_state.y, '__getitem__') else 'N/A'}")
                        else:
                            st.write("Target variable 'y' is not available in session state")
                            
                        st.write("\n### Available Session State Keys:")
                        st.write(list(st.session_state.keys()))
        except Exception as e:
            st.error(f"An error occurred during EDA: {str(e)}")
        
        # Correlation heatmap
        st.subheader("Feature Correlation")
        corr_fig = st.session_state.visualizer.plot_correlation_heatmap(
            st.session_state.df.select_dtypes(include=[np.number]),
            title='Feature Correlation Heatmap'
        )
        st.plotly_chart(corr_fig, use_container_width=True)
        
        # Numeric features distribution
        st.subheader("Numeric Features Distribution")
        numeric_cols = st.session_state.df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target column if it exists and is numeric
        if hasattr(st.session_state, 'target_column') and st.session_state.target_column in numeric_cols:
            numeric_cols.remove(st.session_state.target_column)
        
        if len(numeric_cols) > 0:
            selected_num_col = st.selectbox("Select a numeric column", numeric_cols)
            
            # Check if we should color by target
            color_by = None
            if hasattr(st.session_state, 'target_column') and st.session_state.target_column in st.session_state.df.columns:
                color_by = st.session_state.target_column
                
            fig = px.histogram(
                st.session_state.df, 
                x=selected_num_col, 
                color=color_by,
                title=f"Distribution of {selected_num_col}",
                marginal="box",
                color_discrete_sequence=px.colors.qualitative.Plotly
            )
            fig.update_layout(
                plot_bgcolor='white',
                paper_bgcolor='white',
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='lightgray')
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Categorical features
        st.subheader("Categorical Features")
        cat_cols = st.session_state.df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        if len(cat_cols) > 0:
            selected_cat_col = st.selectbox("Select a categorical column", cat_cols)
            
            # Get value counts and limit to top 20 categories if too many
            value_counts = st.session_state.df[selected_cat_col].value_counts()
            if len(value_counts) > 20:
                st.warning(f"Showing top 20 categories out of {len(value_counts)}. Consider grouping some categories.")
                value_counts = value_counts.nlargest(20)
            
            fig = px.bar(
                x=value_counts.index,
                y=value_counts.values,
                title=f"Distribution of {selected_cat_col}",
                labels={'x': selected_cat_col, 'y': 'Count'},
                color=value_counts.values,
                color_continuous_scale=px.colors.sequential.Viridis
            )
            
            # Improve layout
            fig.update_layout(
                plot_bgcolor='white',
                paper_bgcolor='white',
                xaxis=dict(showgrid=False, tickangle=45),
                yaxis=dict(showgrid=True, gridcolor='lightgray'),
                coloraxis_showscale=False
            )
            
            st.plotly_chart(fig, use_container_width=True)

# Model Training Page
elif selected == "Model Training" and st.session_state.preprocessed:
    st.title("🤖 Model Training")
    st.markdown("---")
    
    if not st.session_state.preprocessed:
        st.warning("Please preprocess your data first in the 'Data Upload' section.")
    else:
        st.subheader("Train Machine Learning Models")
        
        # Model selection
        model_options = {
            'Logistic Regression': True,
            'Random Forest': True,
            'XGBoost': True,
            'LightGBM': True,
            'CatBoost': True
        }
        
        selected_models = [model for model, selected in model_options.items() if selected]
        
        if st.button("Train Selected Models"):
            with st.spinner('Training models... This may take a few minutes...'):
                try:
                    # Initialize model trainer
                    trainer = ModelTrainer()
                    
                    # Train models
                    results = trainer.train_models(
                        st.session_state.X_train,
                        st.session_state.y_train,
                        st.session_state.X_test,
                        st.session_state.y_test
                    )
                    
                    # Store results and best model
                    st.session_state.model_results = results
                    st.session_state.best_model = trainer.best_model
                    st.session_state.model_trainer = trainer
                    
                    st.success("✅ Models trained successfully!")
                    
                    # Display results
                    st.subheader("Model Performance Comparison")
                    st.dataframe(results.style.highlight_max(axis=0))
                    
                    # Plot model comparison
                    fig = px.bar(
                        results.melt(id_vars='Model', var_name='Metric', value_name='Score'),
                        x='Model',
                        y='Score',
                        color='Metric',
                        barmode='group',
                        title='Model Performance Comparison'
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error during model training: {str(e)}")
        
        # Show feature importance if model is trained
        if st.session_state.best_model is not None:
            st.subheader("Feature Importance")
            
            # Get feature importance
            importance_df = st.session_state.model_trainer.get_feature_importance(
                st.session_state.best_model,
                st.session_state.X_train.columns
            )
            
            if importance_df is not None:
                # Plot feature importance
                fig = st.session_state.visualizer.plot_feature_importance(
                    importance_df,
                    title=f"Top 15 Most Important Features ({st.session_state.model_trainer.best_model_name})"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Show confusion matrix
                st.subheader("Confusion Matrix")
                y_pred = st.session_state.best_model.predict(st.session_state.X_test)
                cm_fig = st.session_state.visualizer.plot_confusion_matrix(
                    st.session_state.y_test,
                    y_pred,
                    title=f"Confusion Matrix - {st.session_state.model_trainer.best_model_name}"
                )
                st.plotly_chart(cm_fig, use_container_width=True)
                
                # Show ROC curve
                st.subheader("ROC Curve")
                y_score = st.session_state.best_model.predict_proba(st.session_state.X_test)[:, 1]
                roc_fig = st.session_state.visualizer.plot_roc_curve(
                    st.session_state.y_test,
                    y_score,
                    st.session_state.model_trainer.best_model_name
                )
                st.plotly_chart(roc_fig, use_container_width=True)

# Predictions Page
elif selected == "Predictions" and st.session_state.preprocessed:
    st.title("🔮 Make Predictions")
    st.markdown("---")
    
    if st.session_state.best_model is None:
        st.warning("Please train a model first in the 'Model Training' section.")
    else:
        st.subheader("Batch Prediction")
        
        # File upload for batch prediction
        pred_file = st.file_uploader("Upload data for prediction (CSV)", type=["csv"])
        
        if pred_file is not None:
            try:
                # Load and preprocess prediction data
                pred_df = pd.read_csv(pred_file)
                
                # Identify ID columns (non-numeric or datetime columns that likely contain IDs)
                id_cols = [col for col in pred_df.columns 
                          if pred_df[col].dtype in ['object', 'datetime64[ns]'] 
                          and pred_df[col].nunique() == len(pred_df)]
                
                # Store ID columns for later
                id_data = pred_df[id_cols].copy() if id_cols else None
                
                # Get the features used for training (excluding any ID columns)
                feature_cols = [col for col in st.session_state.X_train.columns 
                              if col not in id_cols and 
                              col in pred_df.columns]
                
                # Check for missing columns that are required
                required_cols = [col for col in st.session_state.X_train.columns 
                               if col not in id_cols]
                missing_cols = [col for col in required_cols if col not in pred_df.columns]
                
                if missing_cols:
                    st.error(f"Error: The following required columns are missing: {', '.join(missing_cols)}")
                else:
                    try:
                        # Ensure we have the feature columns from training
                        if not hasattr(st.session_state, 'feature_columns'):
                            st.session_state.feature_columns = st.session_state.X_train.columns.tolist()
                        
                        # Create a DataFrame with the same structure as the training data
                        X_pred = pd.DataFrame(columns=st.session_state.feature_columns)
                        
                        # Fill in the available features
                        for col in st.session_state.feature_columns:
                            if col in pred_df.columns:
                                X_pred[col] = pred_df[col].copy()
                            else:
                                # Fill missing columns with appropriate default values
                                if col in st.session_state.X_train.select_dtypes(include=['number']).columns:
                                    # Use mean for numeric columns
                                    if col in st.session_state.X_train.columns:
                                        X_pred[col] = st.session_state.X_train[col].mean()
                                    else:
                                        X_pred[col] = 0
                                else:
                                    # Use mode for categorical columns
                                    if col in st.session_state.X_train.columns:
                                        X_pred[col] = st.session_state.X_train[col].mode()[0] if not st.session_state.X_train[col].empty else "Unknown"
                                    else:
                                        X_pred[col] = "Unknown"
                        
                        # Get the label encoders from training
                        if 'label_encoders' not in st.session_state:
                            st.error("Error: Label encoders not found. Please preprocess your data first.")
                            st.stop()
                            
                        # Apply the same label encoding as in training
                        for col in X_pred.select_dtypes(include=['object']).columns:
                            if col in st.session_state.label_encoders:
                                le = st.session_state.label_encoders[col]
                                # Get known classes
                                known_categories = set(le.classes_)
                                # Find new categories
                                unique_values = set(X_pred[col].dropna().unique())
                                new_categories = unique_values - known_categories
                                
                                if new_categories:
                                    st.warning(f"Warning: Found new categories in column '{col}' that weren't in the training data. These will be encoded as -1: {new_categories}")
                                    # Replace new categories with a placeholder that will be encoded as -1
                                    X_pred[col] = X_pred[col].apply(lambda x: x if x in known_categories else None)
                                
                                # Transform the column
                                X_pred[col] = le.transform(X_pred[col].fillna('Missing'))
                            else:
                                # If no encoder found, try to convert to numeric
                                try:
                                    X_pred[col] = pd.to_numeric(X_pred[col], errors='raise')
                                except ValueError:
                                    st.error(f"Error: Column '{col}' contains non-numeric values and no label encoder was found for it.")
                                    st.stop()
                        
                        # Get the scaler from the training data
                        scaler = st.session_state.scaler
                        
                        # Scale the numerical features
                        # Ensure we only use columns that were present during fitting and in the correct order
                        num_cols = [col for col in scaler.feature_names_in_ 
                                  if col in X_pred.select_dtypes(include=['int64', 'float64']).columns]
                        
                        if len(num_cols) > 0:  # Only scale if there are numerical columns
                            try:
                                # Ensure the columns are in the exact same order as during fitting
                                X_pred_scaled = X_pred[num_cols].copy()
                                
                                # Apply scaling
                                scaled_values = scaler.transform(X_pred_scaled)
                                
                                # Update the original dataframe with scaled values
                                for i, col in enumerate(num_cols):
                                    X_pred[col] = scaled_values[:, i]
                            except Exception as e:
                                st.error(f"Error during feature scaling: {str(e)}")
                                st.error(f"Available features: {X_pred.columns.tolist()}")
                                st.error(f"Expected features: {scaler.feature_names_in_.tolist()}")
                                st.stop()
                        
                        # Make predictions
                        predictions = st.session_state.best_model.predict(X_pred)
                        
                        # Make predictions
                        try:
                            # Ensure we're using the same features as during training
                            if not hasattr(st.session_state, 'feature_columns'):
                                st.session_state.feature_columns = st.session_state.X_train.columns.tolist()
                            
                            # Make sure all required columns are present
                            missing_cols = [col for col in st.session_state.feature_columns if col not in X_pred.columns]
                            if missing_cols:
                                st.error(f"Missing required columns: {', '.join(missing_cols)}")
                                st.error(f"Available columns: {', '.join(X_pred.columns)}")
                                st.stop()
                            
                            X_pred_final = X_pred[st.session_state.feature_columns].copy()
                            
                            # Make predictions
                            predictions = st.session_state.best_model.predict(X_pred_final)
                            
                            # Create results dataframe with original data and predictions
                            results_df = pred_df.copy()
                            
                            # Add predictions and probabilities if available
                            results_df['Predicted_Churn'] = ['Yes' if p == 1 else 'No' for p in predictions]
                            
                            # Try to get probabilities if the model supports it
                            try:
                                if hasattr(st.session_state.best_model, 'predict_proba'):
                                    proba = st.session_state.best_model.predict_proba(X_pred_final)[:, 1]
                                    results_df['Churn_Probability'] = proba
                                elif hasattr(st.session_state.best_model, 'decision_function'):
                                    # For models with decision_function instead of predict_proba
                                    scores = st.session_state.best_model.decision_function(X_pred_final)
                                    # Convert to probability-like scores between 0 and 1
                                    results_df['Churn_Score'] = 1 / (1 + np.exp(-scores))
                            except Exception as e:
                                st.warning(f"Could not calculate probability scores: {str(e)}")
                                
                        except Exception as e:
                            st.error(f"Error making predictions: {str(e)}")
                            st.error(f"Available features: {X_pred.columns.tolist()}")
                            st.error(f"Expected features: {st.session_state.feature_columns}")
                            st.stop()
                        
                        # Display results
                        st.subheader("Prediction Results")
                        st.dataframe(results_df)
                        
                        # Download results with improved button styling
                        csv = results_df.to_csv(index=False)
                        st.markdown("""
                            <style>
                                .stDownloadButton > button {
                                    background: linear-gradient(45deg, #4CAF50, #45a049) !important;
                                    color: white !important;
                                    font-weight: bold !important;
                                    border: none !important;
                                    padding: 10px 24px !important;
                                    border-radius: 4px !important;
                                    box-shadow: 0 2px 4px rgba(0,0,0,0.2) !important;
                                }
                                .stDownloadButton > button:hover {
                                    background: linear-gradient(45deg, #45a049, #4CAF50) !important;
                                    transform: translateY(-1px) !important;
                                }
                            </style>
                        """, unsafe_allow_html=True)
                        
                        st.download_button(
                            label="📥 Download Predictions",
                            data=csv,
                            file_name="churn_predictions.csv",
                            mime="text/csv",
                            key="download_predictions"
                        )
                        
                    except Exception as e:
                        st.error(f"Error during prediction: {str(e)}")
                        st.exception(e)  # Show full traceback for debugging
                        
            except Exception as e:
                st.error(f"Error processing prediction file: {str(e)}")
                st.exception(e)  # Show full traceback for debugging
        
        # Single prediction form
        st.subheader("Single Prediction")
        st.markdown("Enter customer details to predict churn probability:")
        
        # Create input form based on feature columns
        input_data = {}
        col1, col2 = st.columns(2)
        
        # Get feature means and dtypes from training data
        feature_means = {}
        feature_dtypes = {}
        for col in st.session_state.X_train.columns:
            if pd.api.types.is_numeric_dtype(st.session_state.X_train[col]):
                feature_means[col] = st.session_state.X_train[col].mean()
                feature_dtypes[col] = 'numeric'
            else:
                feature_means[col] = st.session_state.X_train[col].mode()[0] if len(st.session_state.X_train[col].mode()) > 0 else ''
                feature_dtypes[col] = 'category'
        
        # Show input fields for each feature
        for i, col in enumerate(st.session_state.X_train.columns):
            if feature_dtypes[col] == 'numeric':
                if i % 2 == 0:
                    with col1:
                        input_data[col] = st.number_input(
                            f"{col}:",
                            value=float(feature_means[col]) if pd.notna(feature_means[col]) else 0.0,
                            step=0.01,
                            format="%.2f"
                        )
                else:
                    with col2:
                        input_data[col] = st.number_input(
                            f"{col}:",
                            value=float(feature_means[col]) if pd.notna(feature_means[col]) else 0.0,
                            step=0.01,
                            format="%.2f"
                        )
            else:
                # Handle categorical features if any
                unique_vals = st.session_state.X_train[col].unique()
                if i % 2 == 0:
                    with col1:
                        input_data[col] = st.selectbox(
                            f"{col}:",
                            options=unique_vals,
                            index=0 if len(unique_vals) > 0 else None
                        )
                else:
                    with col2:
                        input_data[col] = st.selectbox(
                            f"{col}:",
                            options=unique_vals,
                            index=0 if len(unique_vals) > 0 else None
                        )
        
        if st.button("Predict"):
            try:
                # Prepare input data
                input_df = pd.DataFrame([input_data])
                
                # Make prediction
                proba = st.session_state.best_model.predict_proba(input_df)[0][1]
                prediction = st.session_state.best_model.predict(input_df)[0]
                
                # Display result
                st.subheader("Prediction Result")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Churn Probability", f"{proba:.2%}")
                with col2:
                    st.metric("Predicted Churn", "Yes" if prediction == 1 else "No")
                
                # Show probability gauge
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = proba * 100,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Churn Probability"},
                    gauge = {
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "#1f77b4"},
                        'steps': [
                            {'range': [0, 30], 'color': "#55a868"},
                            {'range': [30, 70], 'color': "#ffd700"},
                            {'range': [70, 100], 'color': "#d62728"}
                        ],
                        'threshold': {
                            'line': {'color': "black", 'width': 4},
                            'thickness': 0.75,
                            'value': proba * 100
                        }
                    }
                ))
                
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error during prediction: {str(e)}")

# Explainability Page
elif selected == "Explainability" and st.session_state.best_model is not None:
    st.title("🔍 Model Explainability")
    st.markdown("---")
    
    # Check if model and data are available
    if 'best_model' not in st.session_state or st.session_state.best_model is None:
        st.warning("Please train a model first in the 'Model Training' section.")
        st.stop()
        
    if 'X_test' not in st.session_state or st.session_state.X_test is None:
        st.warning("Test data not found. Please preprocess your data first.")
        st.stop()
    
    st.subheader("SHAP Analysis")
    st.markdown("""
    SHAP (SHapley Additive exPlanations) values help explain the output of any machine learning model.
    They show how much each feature contributes to the prediction for each instance.
    """)
    
    # Add controls for SHAP visualization
    with st.expander("⚙️ SHAP Visualization Settings", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            sample_size = st.slider(
                "Number of samples for SHAP calculation", 
                min_value=10, 
                max_value=min(200, len(st.session_state.X_test)), 
                value=min(100, len(st.session_state.X_test)),
                help="More samples = more accurate but slower computation"
            )
        with col2:
            plot_type = st.selectbox(
                "SHAP plot type",
                ["dot", "bar", "violin"],
                index=0,
                help="Choose how to visualize the SHAP values"
            )
    
    # Add a note about SHAP computation time
    st.info("""
    ⏳ **Note:** SHAP calculations can take time for large datasets. 
    The progress bar below will show the calculation status.
    """)
    
    # Calculate SHAP values with progress feedback
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Use the specified sample size
        status_text.text("🔍 Preparing data...")
        progress_bar.progress(10)
        
        # Get a representative sample
        X_sample = st.session_state.X_test.sample(sample_size, random_state=42)
        
        # Initialize SHAP explainer
        status_text.text("🧠 Initializing SHAP explainer...")
        progress_bar.progress(20)
        
        # Suppress SHAP warnings
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            # Select appropriate explainer based on model type
            model = st.session_state.best_model
            if hasattr(model, 'tree_') or hasattr(model, 'estimators_'):
                explainer = shap.TreeExplainer(model)
            else:
                # For non-tree models, use KernelExplainer with a sample of the training data
                background = shap.sample(st.session_state.X_train, 50)  # Use 50 samples as background
                explainer = shap.KernelExplainer(model.predict_proba, background)
            
            # Calculate SHAP values
            status_text.text("📊 Calculating SHAP values (this may take a few minutes)...")
            progress_bar.progress(40)
            
            # Handle different model types
            if hasattr(model, 'predict_proba'):
                shap_values = explainer.shap_values(X_sample)
            else:
                # For models without predict_proba, use decision function
                shap_values = explainer.shap_values(X_sample, model.predict)
            
            progress_bar.progress(80)
            
            # 1. SHAP Summary Plot with simplified approach
            status_text.text("🖼️ Generating summary plot...")
            st.subheader("1. Feature Importance (SHAP Values)")
            
            try:
                # Create a larger figure for better visibility
                plt.figure(figsize=(14, 8))
                
                # For binary classification, use the positive class SHAP values
                if isinstance(shap_values, list) and len(shap_values) == 2:
                    shap_values_to_plot = shap_values[1]  # Positive class
                elif isinstance(shap_values, list) and len(shap_values) > 2:
                    # For multi-class, use the first class (can be changed by user)
                    class_to_show = st.selectbox(
                        "Select class to show:",
                        options=range(len(shap_values)),
                        format_func=lambda x: f"Class {x}"
                    )
                    shap_values_to_plot = shap_values[class_to_show]
                else:
                    # For regression or single output
                    shap_values_to_plot = shap_values
                
                # Ensure we have a 2D array
                if len(shap_values_to_plot.shape) == 1:
                    shap_values_to_plot = shap_values_to_plot.reshape(-1, 1)
                
                # Get feature names, ensuring we match the number of features in SHAP values
                num_features = shap_values_to_plot.shape[1]
                if hasattr(st.session_state, 'X_train') and len(st.session_state.X_train.columns) == num_features:
                    feature_names = st.session_state.X_train.columns.tolist()
                else:
                    feature_names = [f"Feature {i}" for i in range(num_features)]
                
                # Create the summary plot
                shap.summary_plot(
                    shap_values_to_plot,
                    X_sample.values if hasattr(X_sample, 'values') else X_sample,
                    feature_names=feature_names,
                    max_display=min(20, num_features),
                    plot_type=plot_type,
                    show=False
                )
                
                plt.title(f"SHAP Summary Plot ({plot_type} plot)", fontsize=14, pad=20)
                plt.tight_layout()
                st.pyplot(plt.gcf(), bbox_inches='tight', dpi=100, pad_inches=0.5)
                plt.close()
                
            except Exception as e:
                st.error(f"Error generating SHAP summary plot: {str(e)}")
                st.warning("Trying alternative visualization...")
                
                # Fallback: Show feature importances if available
                try:
                    if hasattr(st.session_state.best_model, 'feature_importances_'):
                        importances = st.session_state.best_model.feature_importances_
                        indices = np.argsort(importances)[-15:]  # Top 15 features
                        
                        plt.figure(figsize=(10, 6))
                        plt.title("Feature Importances (Fallback)")
                        plt.barh(range(len(indices)), importances[indices], color='#4a90e2', align='center')
                        plt.yticks(range(len(indices)), [st.session_state.X_train.columns[i] for i in indices])
                        plt.tight_layout()
                        st.pyplot(plt.gcf())
                        plt.close()
                except Exception as fallback_error:
                    st.error(f"Could not generate fallback visualization: {str(fallback_error)}")
            
            # 2. Individual Feature Dependence Plots
            status_text.text("📈 Generating feature dependence plots...")
            st.subheader("2. Feature Dependence Analysis")
            
            # Let user select which feature to analyze
            selected_feature = st.selectbox(
                "Select a feature to analyze in detail",
                st.session_state.X_train.columns,
                index=0
            )
            
            # Create a tabbed interface for different visualizations
            tab1, tab2 = st.tabs(["Dependence Plot", "Force Plot"])
            
            with tab1:
                st.subheader("Feature Dependence Plot")
                
                # Let user select a feature for dependence plot
                feature_to_plot = st.selectbox(
                    "Select a feature to analyze:",
                    options=st.session_state.X_train.columns.tolist(),
                    index=0
                )
                
                try:
                    # Create a simple scatter plot as fallback
                    plt.figure(figsize=(12, 6))
                    
                    try:
                        # Get the feature index
                        feature_idx = st.session_state.X_train.columns.get_loc(feature_to_plot)
                        
                        # Get feature values (x)
                        if hasattr(X_sample, 'iloc'):
                            x = X_sample.iloc[:, feature_idx].values
                        elif hasattr(X_sample, 'values'):
                            x = X_sample[:, feature_idx]
                        else:
                            x = X_sample
                        
                        # Ensure x is 1D numpy array
                        x = np.asarray(x).flatten()
                        
                        # Get SHAP values (y)
                        if isinstance(shap_values, list):
                            # For binary classification, use the positive class
                            if len(shap_values) == 2:
                                y_values = shap_values[1]
                            else:
                                # For multi-class, let user select which class to show
                                class_idx = st.selectbox(
                                    "Select class to show:",
                                    options=range(len(shap_values)),
                                    format_func=lambda x: f"Class {x}",
                                    key="class_select_dependence"
                                )
                                y_values = shap_values[class_idx]
                        else:
                            # For regression or single output
                            y_values = shap_values
                        
                        # Ensure y_values is numpy array
                        if hasattr(y_values, 'values'):
                            y_values = y_values.values
                        
                        # Handle different SHAP value formats
                        if len(y_values.shape) == 1:
                            # If 1D, reshape to (n_samples, 1)
                            y_values = y_values.reshape(-1, 1)
                        
                        # Get the SHAP values for this feature
                        if y_values.shape[1] > feature_idx:
                            y = y_values[:, feature_idx]
                        else:
                            # If feature index is out of bounds, use the first column
                            y = y_values[:, 0] if y_values.shape[1] > 0 else np.zeros(len(x))
                        
                        # Convert y to 1D numpy array
                        y = np.asarray(y).flatten()
                        
                        # Ensure x and y have the same length
                        min_length = min(len(x), len(y))
                        x = x[:min_length]
                        y = y[:min_length]
                        
                        if len(x) == 0 or len(y) == 0:
                            raise ValueError("Empty data arrays after alignment")
                        
                        # Create scatter plot with error handling
                        plt.scatter(x, y, alpha=0.5, color='#4a90e2')
                        
                        # Add a lowess line to show the trend
                        try:
                            import statsmodels.api as sm
                            lowess = sm.nonparametric.lowess(y, x, frac=0.3, it=3)
                            plt.plot(lowess[:, 0], lowess[:, 1], color='red', linewidth=2)
                        except Exception as lowess_error:
                            # If lowess fails, just plot the scatter points
                            pass
                        
                    except Exception as dim_error:
                        st.warning(f"Could not create scatter plot: {str(dim_error)}")
                        
                        # Fallback: Show feature distribution
                        try:
                            plt.figure(figsize=(10, 4))
                            plt.hist(x if 'x' in locals() else X_sample.flatten(), 
                                   bins=30, color='#4a90e2', alpha=0.7)
                            plt.title(f"Distribution of {feature_to_plot}")
                            plt.xlabel(feature_to_plot)
                            plt.ylabel("Frequency")
                        except Exception as fallback_error:
                            st.error(f"Could not generate visualization: {str(fallback_error)}")
                            st.stop()  # Stop execution if we can't generate any visualization
                    
                    # Add a lowess line to show the trend
                    try:
                        import statsmodels.api as sm
                        lowess = sm.nonparametric.lowess(y, x, frac=0.3)
                        plt.plot(lowess[:, 0], lowess[:, 1], color='red', linewidth=2)
                    except:
                        # If lowess fails, just plot the scatter points
                        pass
                    
                    plt.xlabel(feature_to_plot)
                    plt.ylabel("SHAP Value")
                    plt.title(f"Dependence Plot for {feature_to_plot}")
                    plt.grid(True, alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(plt.gcf())
                    
                except Exception as e:
                    st.error(f"Error generating dependence plot: {str(e)}")
                    st.warning("Could not generate the dependence plot. This might be due to data format issues.")
                finally:
                    plt.close('all')
            
            with tab2:
                # Force plot for a single prediction
                st.markdown("""
                The force plot shows how each feature contributes to pushing the model output 
                from the base value (average model output) to the predicted value.
                """)
                
                # Let user select which instance to explain
                instance_idx = st.slider(
                    "Select instance to explain",
                    0, 
                    min(20, len(X_sample)-1), 
                    value=0,
                    help="Select which row from the dataset to explain"
                )
                
                try:
                    # Prepare data for force plot
                    if isinstance(shap_values, list):
                        if len(shap_values) == 2:  # Binary
                            base_value = explainer.expected_value[1] if hasattr(explainer, 'expected_value') else 0
                            shap_values_plot = shap_values[1][instance_idx]
                        else:  # Multi-class
                            class_idx = 0
                            base_value = explainer.expected_value[class_idx] if hasattr(explainer, 'expected_value') else 0
                            shap_values_plot = shap_values[class_idx][instance_idx]
                    else:
                        # For regression or single output
                        base_value = explainer.expected_value if hasattr(explainer, 'expected_value') else 0
                        shap_values_plot = shap_values[instance_idx]
                    
                    # Convert to numpy array if it's not already
                    if hasattr(shap_values_plot, 'values'):
                        shap_values_plot = shap_values_plot.values
                    
                    # Ensure base_value is a scalar
                    if hasattr(base_value, '__len__') and len(base_value) > 0:
                        base_value = base_value[0] if len(base_value) > 0 else 0
                    
                    # Get feature values for the instance
                    if hasattr(X_sample, 'iloc'):
                        instance_features = X_sample.iloc[instance_idx, :]
                    else:
                        instance_features = X_sample[instance_idx]
                    
                    # Create the force plot
                    plt.figure(figsize=(12, 4))
                    shap.force_plot(
                        base_value=base_value,
                        shap_values=shap_values_plot,
                        features=instance_features,
                        feature_names=st.session_state.X_train.columns.tolist(),
                        matplotlib=True,
                        show=False
                    )
                    plt.tight_layout()
                    st.pyplot(plt.gcf(), bbox_inches='tight')
                    plt.close()
                    
                except Exception as e:
                    st.error(f"Could not generate force plot: {str(e)}")
                    st.warning("Showing feature importance instead.")
                    # Fallback to feature importance
                    try:
                        if hasattr(st.session_state.best_model, 'feature_importances_'):
                            importances = st.session_state.best_model.feature_importances_
                            indices = np.argsort(importances)[-15:]
                            plt.figure(figsize=(10, 6))
                            plt.title("Feature Importances (Fallback)")
                            plt.barh(range(len(indices)), importances[indices], color='#4a90e2', align='center')
                            plt.yticks(range(len(indices)), [st.session_state.X_train.columns[i] for i in indices])
                            plt.tight_layout()
                            st.pyplot(plt.gcf())
                            plt.close()
                    except Exception as fallback_error:
                        st.error(f"Could not generate fallback visualization: {str(fallback_error)}")
                        
                status_text.text("📉 Generating decision plot...")
            st.subheader("3. Decision Plot")
            
            # Limit the number of instances to a reasonable number
            max_instances = min(10, len(X_sample))
            if max_instances == 0:
                st.warning("No instances available for decision plot.")
                st.stop()  # Stop execution if no instances are available
                
            # Let user select which instances to show (up to 10)
            num_instances = st.slider(
                "Number of instances to show",
                1, 
                max_instances, 
                value=min(3, max_instances),  # Default to smaller number
                help=f"Showing up to {max_instances} instances"
            )
            
            try:
                # Prepare data for decision plot
                if isinstance(shap_values, list):
                    if len(shap_values) == 2:  # Binary
                        # For binary classification, use the positive class
                        expected_value = explainer.expected_value[1] if hasattr(explainer, 'expected_value') else 0
                        shap_values_plot = shap_values[1]
                    else:  # Multi-class
                        # For multi-class, let user select which class to show
                        class_idx = st.selectbox(
                            "Select class for decision plot:",
                            options=range(len(shap_values)),
                            format_func=lambda x: f"Class {x}",
                            key="class_select_decision"
                        )
                        expected_value = explainer.expected_value[class_idx] if hasattr(explainer, 'expected_value') else 0
                        shap_values_plot = shap_values[class_idx]
                else:
                    # For regression or single output
                    expected_value = explainer.expected_value if hasattr(explainer, 'expected_value') else 0
                    shap_values_plot = shap_values
                
                # Ensure we have valid data
                if len(shap_values_plot) == 0 or len(X_sample) == 0:
                    raise ValueError("No valid data available for decision plot")
                
                # Limit the number of instances to plot
                num_instances = min(num_instances, len(shap_values_plot), len(X_sample))
                if num_instances <= 0:
                    raise ValueError("No instances to plot")
                
                # Get the data for the selected instances
                if hasattr(X_sample, 'iloc'):
                    features = X_sample.iloc[:num_instances, :]
                else:
                    features = X_sample[:num_instances]
                
                # Ensure features is 2D
                if len(features.shape) == 1:
                    features = features.reshape(1, -1)
                
                # Get the SHAP values for the selected instances
                if len(shap_values_plot.shape) == 3:  # For multi-output models
                    shap_values_plot = shap_values_plot[:, :, 0]  # Take first output
                
                shap_values_plot = shap_values_plot[:num_instances]
                
                # Create the decision plot
                plt.figure(figsize=(12, 4 + num_instances * 0.5))
                
                # Use waterfall plot as an alternative to decision plot
                if hasattr(shap, 'plotters'):
                    # For newer versions of SHAP
                    shap.plots.waterfall(
                        shap.Explanation(
                            values=shap_values_plot[0],
                            base_values=expected_value,
                            data=features.iloc[0] if hasattr(features, 'iloc') else features[0],
                            feature_names=st.session_state.X_train.columns.tolist()
                        ),
                        max_display=min(10, features.shape[1])
                    )
                else:
                    # Fallback to bar plot of SHAP values
                    if len(shap_values_plot.shape) > 1:
                        # Take mean absolute SHAP values across instances
                        mean_abs_shap = np.mean(np.abs(shap_values_plot), axis=0)
                    else:
                        mean_abs_shap = np.abs(shap_values_plot)
                    
                    # Get feature names
                    feature_names = st.session_state.X_train.columns.tolist()
                    if len(mean_abs_shap) > len(feature_names):
                        feature_names = [f"Feature {i}" for i in range(len(mean_abs_shap))]
                    
                    # Sort features by importance
                    idx = np.argsort(mean_abs_shap)[-10:]  # Top 10 features
                    
                    # Create bar plot
                    plt.barh(range(len(idx)), mean_abs_shap[idx], color='#4a90e2')
                    plt.yticks(range(len(idx)), [feature_names[i] for i in idx])
                    plt.title("Mean Absolute SHAP Values")
                    plt.xlabel("Mean Absolute SHAP Value")
                    plt.tight_layout()
                
                st.pyplot(plt.gcf())
                
            except Exception as e:
                st.error(f"Error generating decision plot: {str(e)}")
                st.warning("Could not generate decision plot. Showing feature importances instead.")
                
                # Fallback to feature importances if available
                try:
                    if hasattr(st.session_state.best_model, 'feature_importances_'):
                        importances = st.session_state.best_model.feature_importances_
                        indices = np.argsort(importances)[-10:]  # Top 10 features
                        
                        plt.figure(figsize=(10, 6))
                        plt.title("Feature Importances (Fallback)")
                        plt.barh(range(len(indices)), importances[indices], color='#4a90e2', align='center')
                        plt.yticks(range(len(indices)), [st.session_state.X_train.columns[i] for i in indices])
                        plt.tight_layout()
                        st.pyplot(plt.gcf())
                except Exception as fallback_error:
                    st.error(f"Could not generate fallback visualization: {str(fallback_error)}")
                
                # Don't stop the app, just skip this visualization
                pass
                # For regression
                shap.decision_plot(
                    explainer.expected_value,
                    shap_values[:num_instances, :],
                    features=X_sample.iloc[:num_instances, :],
                    feature_names=st.session_state.X_train.columns.tolist(),
                    show=False
                )
            
            plt.title("SHAP Decision Plot", fontsize=14, pad=15)
            plt.tight_layout()
            st.pyplot(plt.gcf(), bbox_inches='tight', dpi=100, pad_inches=0.5)
            plt.close()
            
            # Completion message
            progress_bar.progress(100)
            status_text.success("✅ SHAP analysis completed successfully!")
    
    except Exception as e:
        progress_bar.empty()
        status_text.error("❌ An error occurred during SHAP analysis")
        
        # Show the error details in an expander for debugging
        with st.expander("Error Details"):
            st.error(f"Error type: {type(e).__name__}")
            st.error(f"Error message: {str(e)}")
            st.text("""
            Common issues:
            1. Out of memory: Try reducing the sample size
            2. Unsupported model type: Some models may not be fully compatible with SHAP
            3. Missing data: Ensure all features are properly preprocessed
            """)

        # Create a new figure for feature importances (outside the expander)
        try:
            if hasattr(st.session_state.best_model, 'feature_importances_'):
                st.subheader("Feature Importances")
                st.markdown("The relative importance of each feature in the model's predictions:")
                
                importances = st.session_state.best_model.feature_importances_
                indices = np.argsort(importances)[::-1]
                
                fig, ax = plt.subplots(figsize=(12, 8))
                ax.set_title("Feature Importances")
                ax.bar(range(len(importances)), importances[indices],
                     color="#4a90e2", align="center")
                ax.set_xticks(range(len(importances)))
                ax.set_xticklabels(
                    [st.session_state.X_train.columns[i] for i in indices],
                    rotation=90
                )
                plt.tight_layout()
                st.pyplot(fig, bbox_inches='tight')
                plt.close(fig)
        except Exception as inner_e:
            st.warning("Could not generate feature importance visualization.")
            st.error(f"Error details: {str(inner_e)}")

# Show message if data is not loaded
elif selected != "Home" and st.session_state.df is None:
    st.warning("Please upload your data first in the 'Data Upload' section.")

# Run the app
if __name__ == "__main__":
    st.write("")
    
    # Add footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray; font-size: 14px;'>
        <p>Built with ❤️ using Streamlit | Customer Churn Prediction Dashboard</p>
    </div>
    """, unsafe_allow_html=True)
