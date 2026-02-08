import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# Set page config
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for premium look
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #ff3333;
        color: white;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# Load the model
@st.cache_resource
def load_model():
    if not os.path.exists('model.pkl'):
        # Fallback to training if pickle doesn't exist
        from model import train_model
        model, _ = train_model()
    else:
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
    return model

model = load_model()

# Header
st.title("❤️ Heart Disease Risk Prediction")
st.markdown("""
    This application predicts the risk of developing **Coronary Heart Disease (CHD)** over the next 10 years based on clinical and behavioral factors.
    Based on the Framingham Heart Study dataset.
""")

st.divider()

# Input layout
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Personal Info")
    male = st.selectbox("Gender", ["Female", "Male"])
    age = st.slider("Age", 32, 70, 48)
    currentSmoker = st.selectbox("Current Smoker", ["No", "Yes"])
    cigsPerDay = st.number_input("Cigarettes Per Day", min_value=0, max_value=70, value=0 if currentSmoker == "No" else 20)

with col2:
    st.subheader("Medical History")
    BPMeds = st.selectbox("On Blood Pressure Medication", ["No", "Yes"])
    prevalentStroke = st.selectbox("Prevalent Stroke", ["No", "Yes"])
    prevalentHyp = st.selectbox("Prevalent Hypertension", ["No", "Yes"])
    diabetes = st.selectbox("Diabetes", ["No", "Yes"])

with col3:
    st.subheader("Current Measurements")
    totChol = st.number_input("Total Cholesterol (mg/dL)", 100, 700, 233)
    sysBP = st.number_input("Systolic Blood Pressure", 80, 300, 132)
    diaBP = st.number_input("Diastolic Blood Pressure", 40, 150, 82)
    BMI = st.number_input("Body Mass Index (BMI)", 15.0, 60.0, 25.8)
    heartRate = st.number_input("Heart Rate (bpm)", 40, 150, 75)
    glucose = st.number_input("Glucose Level (mg/dL)", 40, 400, 81)

# Mapping inputs to model format
input_data = {
    'male': 1 if male == "Male" else 0,
    'age': age,
    'currentSmoker': 1 if currentSmoker == "Yes" else 0,
    'cigsPerDay': cigsPerDay,
    'BPMeds': 1.0 if BPMeds == "Yes" else 0.0,
    'prevalentStroke': 1 if prevalentStroke == "Yes" else 0,
    'prevalentHyp': 1 if prevalentHyp == "Yes" else 0,
    'diabetes': 1 if diabetes == "Yes" else 0,
    'totChol': float(totChol),
    'sysBP': float(sysBP),
    'diaBP': float(diaBP),
    'BMI': float(BMI),
    'heartRate': float(heartRate),
    'glucose': float(glucose)
}

# Ensure feature order matches training
features = ['male', 'age', 'currentSmoker', 'cigsPerDay', 'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes', 'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose']
input_df = pd.DataFrame([input_data])[features]

st.divider()

# Prediction
if st.button("Predict Risk"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.error("### HIGH RISK")
        st.write(f"The model indicates a high risk of Coronary Heart Disease in the next 10 years.")
        st.write(f"Estimated Probability: **{probability*100:.2f}%**")
    else:
        st.success("### LOW RISK")
        st.write(f"The model indicates a low risk of Coronary Heart Disease in the next 10 years.")
        st.write(f"Estimated Probability: **{probability*100:.2f}%**")
    
    st.info("💡 **Disclaimer:** This is a demonstration based on a machine learning model. Please consult a medical professional for actual health advice.")

# Sidebar info
st.sidebar.title("About")
st.sidebar.info("This model uses Logistic Regression to predict heart disease risk. The data processed involves 14 features after cleaning.")
st.sidebar.write("### Dataset Info")
st.sidebar.write("- Model: Logistic Regression")
st.sidebar.write("- Variables: 14")
st.sidebar.write("- Dataset: Framingham Heart Disease")
