# 📊 Customer Churn Prediction

## 📌 Project Overview

Customer churn is one of the biggest challenges for subscription-based businesses. Losing existing customers directly impacts revenue and growth.

This project uses Machine Learning to predict whether a customer is likely to churn, helping companies identify at-risk customers and take proactive retention actions.

---

## 🎯 Objectives

* Predict customer churn using historical customer data
* Identify the main factors influencing churn
* Provide actionable business insights
* Support decision-making with data visualization

---

## 📂 Dataset

The dataset includes customer information such as:

* Demographics (gender, senior citizen, dependents)
* Subscription details (contract type, tenure)
* Services used (internet, phone, streaming services)
* Billing data (monthly charges, total charges)

**Target Variable:** `Churn`

* `1` = Customer left
* `0` = Customer stayed

---

## ⚙️ Project Workflow

### 1️⃣ Data Cleaning

* Removed unnecessary columns (`customerID`)
* Converted `TotalCharges` to numeric format
* Handled missing values
* Encoded categorical variables using One-Hot Encoding

### 2️⃣ Exploratory Data Analysis (EDA)

* Analyzed churn distribution
* Explored relationships between churn and customer features
* Visualized churn patterns using charts

### 3️⃣ Feature Engineering

* Prepared features for model training
* Scaled numerical variables (`tenure`, `MonthlyCharges`, `TotalCharges`)

### 4️⃣ Model Training

A **Random Forest Classifier** was trained with class balancing to improve churn detection.

### 5️⃣ Model Evaluation

The model was evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

---

## 📊 Model Performance

* **Accuracy:** 70%
* **Precision:** 46%
* **Recall:** 83%
* **F1-Score:** 60%

The model prioritizes **Recall**, meaning it successfully identifies most customers who are likely to churn.

---

## 🔍 Key Insights

* Customers with **short tenure** are more likely to churn
* **Month-to-month contracts** have the highest churn risk
* Higher **monthly charges** increase churn probability
* Customers without **Tech Support** or **Online Security** are more likely to leave

---

## 📈 Dashboard

A Power BI dashboard was created to visualize:

* Churn trends
* Customer behavior
* High-risk customers
* Key business KPIs

---

## 🚀 Business Value

This project helps businesses:

* Detect customers at risk of leaving
* Improve retention campaigns
* Reduce revenue loss
* Increase customer lifetime value

---

## 🛠️ Tools & Technologies

* Python
* Pandas
* Scikit-learn
* Matplotlib / Seaborn
* Power BI
* Jupyter Notebook

---

## 🔮 Future Improvements

* Hyperparameter tuning (GridSearchCV)
* Test advanced models (XGBoost, LightGBM)
* Deploy model with Streamlit or Flask
* Real-time churn monitoring dashboard

---

## 📁 Project Structure

```bash
customer-churn-project/
│── data/
│── notebooks/
│── src/
│   ├── data_cleaning.py
│   └── model.py
│── dashboard/
│── README.md
│── requirements.txt
```

---

## 👩‍💻 Author

Hafsa