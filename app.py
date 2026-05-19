import streamlit as st
import joblib
import pandas as pd

# Load model and features
model = joblib.load("models/best_model.pkl")
features = joblib.load("models/features.pkl")

st.title("🏦 Loan Default Prediction App")

st.write("Enter customer details:")

# Input fields
Age = st.number_input("Age", 18, 100, 30)
Income = st.number_input("Income", 0, 1000000, 50000)
LoanAmount = st.number_input("Loan Amount", 0, 500000, 100000)
CreditScore = st.number_input("Credit Score", 300, 900, 650)
MonthsEmployed = st.number_input("Months Employed", 0, 500, 12)
NumCreditLines = st.number_input("Number of Credit Lines", 0, 20, 5)
InterestRate = st.number_input("Interest Rate", 0.0, 30.0, 10.0)
LoanTerm = st.number_input("Loan Term (months)", 1, 360, 60)
DTIRatio = st.number_input("DTI Ratio", 0.0, 1.0, 0.3)

Education = st.selectbox("Education", ["High School", "Bachelor", "Master", "PhD"])
EmploymentType = st.selectbox("Employment Type", ["Salaried", "Self-Employed", "Unemployed"])
MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
HasMortgage = st.selectbox("Has Mortgage", ["Yes", "No"])
HasDependents = st.selectbox("Has Dependents", ["Yes", "No"])
LoanPurpose = st.selectbox("Loan Purpose", ["Home", "Car", "Education", "Business"])
HasCoSigner = st.selectbox("Has Co-Signer", ["Yes", "No"])

# Convert to dataframe
input_data = pd.DataFrame([{
    'Age': Age,
    'Income': Income,
    'LoanAmount': LoanAmount,
    'CreditScore': CreditScore,
    'MonthsEmployed': MonthsEmployed,
    'NumCreditLines': NumCreditLines,
    'InterestRate': InterestRate,
    'LoanTerm': LoanTerm,
    'DTIRatio': DTIRatio,
    'Education': Education,
    'EmploymentType': EmploymentType,
    'MaritalStatus': MaritalStatus,
    'HasMortgage': HasMortgage,
    'HasDependents': HasDependents,
    'LoanPurpose': LoanPurpose,
    'HasCoSigner': HasCoSigner
}])

# Prediction
if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"⚠️ High Risk of Default (Probability: {probability:.2f})")
    else:
        st.success(f"✅ Low Risk (Probability: {probability:.2f})")