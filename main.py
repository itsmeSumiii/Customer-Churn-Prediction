
# Customer Churn Prediction System

# Import required libraries
import pandas as pd
import numpy as np

# Load the customer churn dataset
df = pd.read_csv("Data/Customer_Churn.csv")

# Display basic dataset information
print("\nCUSTOMER CHURN DATASET")
print("----------------------------")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nChurn Distribution:")
print(df["Churn"].value_counts())
print("\nBlank values in TotalCharges:")
print(df["TotalCharges"].astype(str).str.strip().eq("").sum())
# Data Cleaning

print("\nBefore Cleaning:")
print(df.isnull().sum())

# Convert blank spaces into missing values
df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)

# Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("\nAfter Converting Blank Values:")
print(df.isnull().sum())
print("\nCustomers with Missing TotalCharges:")
print(df[df["TotalCharges"].isnull()][["tenure", "MonthlyCharges", "TotalCharges"]])
# Handle missing values
df["TotalCharges"] = df["TotalCharges"].fillna(0)

print("\nMissing Values After Treatment:")
print(df.isnull().sum())

print("\nUpdated TotalCharges:")
print(df["TotalCharges"].head())
# Check Duplicate Records

print("\nDuplicate Records:")
print(df.duplicated().sum())

# Check Data Types

print("\nData Types After Cleaning:")
print(df.dtypes)

print("\nFinal Dataset Information:")
print(df.info())
print("\nFinal Dataset Shape:")
print(df.shape)

# EXPLORATORY DATA ANALYSIS (EDA)

import matplotlib.pyplot as plt
import seaborn as sns

# 1. Customer Churn Distribution

plt.figure(figsize=(6, 4))

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn Status")
plt.ylabel("Number of Customers")

plt.show()
# 2. Contract-wise Customer Churn

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Contract", hue="Churn")

plt.title("Contract-wise Customer Churn")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.legend(title="Churn")

plt.show()

# 3. Gender-wise Customer Churn

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="gender", hue="Churn")

plt.title("Gender-wise Customer Churn")
plt.xlabel("Gender")
plt.ylabel("Number of Customers")

plt.legend(title="Churn")

plt.tight_layout()
plt.savefig("Outputs/gender_wise_churn.png")

plt.show()
# 4. Tenure vs Customer Churn

plt.figure(figsize=(8, 5))

sns.histplot(data=df, x="tenure", hue="Churn",
             bins=30, multiple="stack")

plt.title("Tenure vs Customer Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("Outputs/tenure_vs_churn.png")

plt.show()

# 5. Monthly Charges vs Customer Churn

plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="Churn", y="MonthlyCharges")

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn Status")
plt.ylabel("Monthly Charges")

plt.tight_layout()
plt.savefig("Outputs/monthly_charges_vs_churn.png")

plt.show()
# 7. Correlation Heatmap

plt.figure(figsize=(10, 6))

numeric_df = df.select_dtypes(include=["number"])

sns.heatmap(numeric_df.corr(),
            annot=True,
            cmap="coolwarm",
            fmt=".2f")

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("Outputs/correlation_heatmap.png")

plt.show()


# MACHINE LEARNING

# 1. Data Preparation

# Remove Customer ID
df = df.drop("customerID", axis=1)

# Convert Churn into numerical values
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

print("\nDataset After Preparation:")
print(df.head())

print("\nChurn Values:")
print(df["Churn"].value_counts())


# 2. Separate Features and Target

X = df.drop("Churn", axis=1)
y = df["Churn"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)


# 3. Encode Categorical Variables

X = pd.get_dummies(X, drop_first=True)

print("\nFeatures Shape After Encoding:", X.shape)


# 4. Train-Test Split

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# 5. Feature Scaling

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 6. Model Training

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(X_train_scaled, y_train)

print("\nModel Training Completed!")


# 7. Model Prediction

y_pred = model.predict(X_test_scaled)

print("\nPredicted Churn Values:")
print(y_pred[:10])

print("\nActual Churn Values:")
print(y_test[:10].values)

# 8. Model Evaluation

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# 9. Save Model and Scaler

import joblib
import os

os.makedirs("Models", exist_ok=True)

joblib.dump(model, "Models/churn_model.pkl")
joblib.dump(scaler, "Models/scaler.pkl")
joblib.dump(X.columns.tolist(), "Models/feature_columns.pkl")

print("\nModel and Scaler Saved Successfully!")

