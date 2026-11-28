
import streamlit as st
import pandas as pd
import joblib

# Load saved files
model = joblib.load("Models/churn_model.pkl")
scaler = joblib.load("Models/scaler.pkl")
feature_columns = joblib.load("Models/feature_columns.pkl")

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("Customer Churn Prediction System")
st.write("Predict whether a customer is likely to leave the service.")

st.divider()

# Customer Details
st.subheader("Enter Customer Details")

gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])

tenure = st.number_input("Tenure (Months)", 0, 100, 12)

phone = st.selectbox("Phone Service", ["Yes", "No"])
multiple = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

internet = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

security = st.selectbox(
    "Online Security", ["Yes", "No", "No internet service"]
)

backup = st.selectbox(
    "Online Backup", ["Yes", "No", "No internet service"]
)

protection = st.selectbox(
    "Device Protection", ["Yes", "No", "No internet service"]
)

support = st.selectbox(
    "Tech Support", ["Yes", "No", "No internet service"]
)

tv = st.selectbox(
    "Streaming TV", ["Yes", "No", "No internet service"]
)

movies = st.selectbox(
    "Streaming Movies", ["Yes", "No", "No internet service"]
)

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

payment = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

monthly = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
total = st.number_input("Total Charges", min_value=0.0, value=840.0)

# Prediction
if st.button("Predict Churn"):

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    # Encode customer details
    customer = pd.get_dummies(customer, drop_first=True)

    # Match training columns
    customer = customer.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Scale input
    customer_scaled = scaler.transform(customer)

    # Predict
    prediction = model.predict(customer_scaled)

    st.divider()

    if prediction[0] == 1:
        st.error("⚠️ Customer is likely to Churn!")
    else:
        st.success("✅ Customer is likely to Stay!")
    