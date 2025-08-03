# database.py
import sqlite3
import pandas as pd
from datetime import datetime

def init_db():
    conn = sqlite3.connect('loan_data.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    gender TEXT,
                    married TEXT,
                    dependents TEXT,
                    education TEXT,
                    self_employed TEXT,
                    applicant_income REAL,
                    coapplicant_income REAL,
                    loan_amount REAL,
                    loan_amount_term REAL,
                    credit_history REAL,
                    property_area TEXT,
                    model_used TEXT,
                    prediction TEXT,
                    confidence REAL,
                    timestamp TEXT
                )''')
    conn.commit()
    conn.close()

def log_prediction(input_data, model_used, prediction, confidence):
    conn = sqlite3.connect('loan_data.db')
    c = conn.cursor()
    c.execute('''INSERT INTO predictions (
                    gender, married, dependents, education, self_employed,
                    applicant_income, coapplicant_income, loan_amount,
                    loan_amount_term, credit_history, property_area,
                    model_used, prediction, confidence, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
              (
                  input_data["Gender"], input_data["Married"], input_data["Dependents"],
                  input_data["Education"], input_data["Self_Employed"],
                  input_data["ApplicantIncome"], input_data["CoapplicantIncome"],
                  input_data["LoanAmount"], input_data["Loan_Amount_Term"],
                  input_data["Credit_History"], input_data["Property_Area"],
                  model_used, prediction, confidence,
                  datetime.now().strftime("%Y-%m-%d %H:%M:%S")
              ))
    conn.commit()
    conn.close()

def get_all_logs():
    conn = sqlite3.connect('loan_data.db')
    df = pd.read_sql_query("SELECT * FROM predictions", conn)
    conn.close()
    return df
