# """
# data_cleaning.py

# This script handles:
# - Data loading
# - Missing value management
# - Type correction
# - Categorical encoding
# - Output: cleaned DataFrame
# """

# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import LabelEncoder

# def load_and_clean_data(filepath: str) -> pd.DataFrame:
#     """Load and clean the Telco Customer Churn dataset."""

#     try:
#         df = pd.read_csv(filepath)
#         print(f"✅ Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
#     except FileNotFoundError:
#         raise FileNotFoundError(f"❌ File not found at path: {filepath}")

#     # Drop customerID (irrelevant for modeling)
#     if 'customerID' in df.columns:
#         df.drop(['customerID'], axis=1, inplace=True)

#     # Convert TotalCharges to numeric
#     df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

#     # Handle missing values
#     missing_before = df.isnull().sum().sum()
#     df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
#     print(f"💧 Missing values handled: {missing_before} → {df.isnull().sum().sum()}")

#     # Encode categorical features
#     cat_cols = df.select_dtypes(include=['object']).columns.tolist()
#     cat_cols = [c for c in cat_cols if c != 'Churn']

#     df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

#     # Encode target variable
#     df_encoded['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

#     print(f"📊 Final dataset shape: {df_encoded.shape}")
#     return df_encoded


# if __name__ == "__main__":
#     path = "data/Telco-Customer-Churn.csv"
#     cleaned_df = load_and_clean_data(path)
#     cleaned_df.to_csv("outputs/cleaned_telco.csv", index=False)
#     print("✅ Cleaned data saved to outputs/cleaned_telco.csv")


"""
data_cleaning.py

This script handles:
- Data loading
- Missing value management
- Type correction
- Categorical encoding
- Output: cleaned DataFrame
"""

import pandas as pd
import numpy as np


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """Load and clean the Telco Customer Churn dataset."""

    try:
        df = pd.read_csv(filepath)
        print(f"✅ Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
    except FileNotFoundError:
        raise FileNotFoundError(f"❌ File not found at path: {filepath}")

    # 1. Drop customerID (not useful for modeling)
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    # 2. Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # 3. Handle missing values in TotalCharges
    missing_before = df.isnull().sum().sum()

    # Better for this dataset: drop rows with missing TotalCharges
    df = df.dropna(subset=["TotalCharges"])

    # 4. Encode target variable first
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # 5. Encode categorical features
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

    # Remove target if still detected
    if "Churn" in cat_cols:
        cat_cols.remove("Churn")

    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # 6. Final safety check → remove any remaining NaN
    df = df.dropna()

    missing_after = df.isnull().sum().sum()

    print(f"💧 Missing values handled: {missing_before} → {missing_after}")
    print(f"📊 Final dataset shape: {df.shape}")

    return df


if __name__ == "__main__":
    path = "data/Telco-Customer-Churn.csv"

    cleaned_df = load_and_clean_data(path)

    # Save cleaned dataset
    cleaned_df.to_csv("outputs/cleaned_telco.csv", index=False)

    print("✅ Cleaned data saved to outputs/cleaned_telco.csv")