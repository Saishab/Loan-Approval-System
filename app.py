# app.py
import streamlit as st
from model import train_models, predict, load_data
from database import init_db, log_prediction, get_all_logs
import pandas as pd

# Initialize DB
init_db()

st.set_page_config(page_title="Loan Approval Prediction")
st.title("Loan Approval Prediction System")

menu = st.sidebar.selectbox("Menu", ["Home", "Train Model", "Predict", "Admin"])

if menu == "Home":
    st.subheader("Dataset Preview")
    df = load_data()
    st.dataframe(df.head())

elif menu == "Train Model":
    st.subheader("Train Models (Random Forest & SVM)")
    with st.spinner("Training..."):
        train_models()
    st.success("Model trained and saved as models.pkl.")

elif menu == "Predict":
    st.subheader("Loan Application Form")

    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])
    applicant_income = st.number_input("Applicant Income", min_value=0)
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0)
    loan_amount = st.number_input("Loan Amount", min_value=1)
    loan_amount_term = st.selectbox("Loan Term", [360, 120, 180, 240, 300, 60, 84])
    credit_history = st.selectbox("Credit History", [1.0, 0.0])
    property_area = st.selectbox("Property Area", ["Urban", "Rural", "Semiurban"])
    model_choice = st.radio("Select Model", ["Random Forest", "SVM"])

    if st.button("Predict"):
        input_data = {
            "Gender": gender,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_amount_term,
            "Credit_History": credit_history,
            "Property_Area": property_area
        }

        prediction, prob = predict(model_choice, input_data)
        result = "Approved" if prediction == 1 else "Rejected"
        st.success(f"Loan Status: **{result}**")
        st.info(f"Confidence: {max(prob)*100:.2f}%")

        # Log to database
        log_prediction(input_data, model_choice, result, max(prob)*100)

elif menu == "Admin":
    st.subheader("Admin Dashboard")
    logs = get_all_logs()

    st.metric("Total Predictions", len(logs))
    st.metric("Approved", len(logs[logs["prediction"] == "Approved"]))
    st.metric("Rejected", len(logs[logs["prediction"] == "Rejected"]))

    with st.expander("Show All Logs"):
        st.dataframe(logs)
