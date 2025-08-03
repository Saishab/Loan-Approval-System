# model.py
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import os

def load_data():
    return pd.read_csv("train_u6lujuX_CVtuZ9i.csv")

def preprocess_data(df):
    df = df.drop(columns=["Loan_ID"])
    for col in df.columns:
        if df[col].dtype == "object":
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

    label_encoders = {}
    for col in df.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    return df, label_encoders

def train_models():
    df = load_data()
    df, label_encoders = preprocess_data(df)

    X = df.drop("Loan_Status", axis=1)
    y = df["Loan_Status"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    rf_model = RandomForestClassifier(random_state=42)
    rf_model.fit(X_train, y_train)

    svm_model = SVC(probability=True)
    svm_model.fit(X_train, y_train)

    pickle.dump((rf_model, svm_model, scaler, label_encoders), open("models.pkl", "wb"))

def predict(model_name, input_data):
    if not os.path.exists("models.pkl"):
        raise FileNotFoundError("Model file not found. Please train the models first.")

    rf_model, svm_model, scaler, label_encoders = pickle.load(open("models.pkl", "rb"))
    model = rf_model if model_name == "Random Forest" else svm_model

    input_df = pd.DataFrame([input_data])
    for col, le in label_encoders.items():
        if col in input_df.columns:
            input_df[col] = le.transform([input_df[col][0]])

    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]
    prob = model.predict_proba(scaled_input)[0]

    return prediction, prob

# Optional: Run this file independently for testing
if __name__ == "__main__":
    print("Training models...")
    train_models()
    print("Training complete. Model saved to models.pkl.")

    # Test prediction
    sample_input = {
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": "1",
        "Education": "Graduate",
        "Self_Employed": "No",
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 2000,
        "LoanAmount": 150,
        "Loan_Amount_Term": 360,
        "Credit_History": 1.0,
        "Property_Area": "Urban"
    }

    prediction, prob = predict("Random Forest", sample_input)
    result = "Approved" if prediction == 1 else "Rejected"
    print(f"Prediction Result: Loan is likely to be {result}")
    print(f"Confidence: {max(prob)*100:.2f}%")
