# Customer Churn Prediction & Retention Analytics

## Live Demo

[Click here to explore the Customer Churn Analytics Dashboard](https://customer-churn-analytics-6sndkusivuweuthbhe3ihn.streamlit.app/)

## Project Overview
This project focuses on predicting customer churn using machine learning and presenting customer retention insights through an interactive Streamlit dashboard.

The goal is to help businesses identify customers who are likely to leave and develop targeted retention strategies.

## Business Problem
Customer churn directly affects business revenue and growth. Businesses need to identify customers at risk of leaving so they can take proactive retention measures.

This project uses historical customer data to predict churn probability and segment customers according to their risk levels.

## Dataset
- Dataset: Telco Customer Churn
- Original records: 7,043
- Records after cleaning: 7,032
- Target variable: Churn

## Tools & Technologies
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Plotly
- Streamlit
- Jupyter Notebook

## Project Workflow
1. Data loading and exploration
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature engineering and encoding
5. Model training and evaluation
6. Hyperparameter tuning
7. Customer churn probability prediction
8. Customer risk segmentation
9. Interactive dashboard development

## Machine Learning Models

Three machine learning algorithms were selected and evaluated:

1. **Logistic Regression** – Used as a baseline classification model.
2. **Decision Tree** – Used to understand customer churn patterns through interpretable decision rules.
3. **Random Forest** – Used as the final predictive model after hyperparameter tuning.

The tuned Random Forest model was integrated into the Streamlit application for customer churn probability prediction.

## Customer Risk Segmentation
Customers are categorized based on predicted churn probability:

| Risk Category | Churn Probability |
|---|---|
| Low Risk | Below 30% |
| Medium Risk | 30% to below 60% |
| High Risk | 60% and above |

## Streamlit Dashboard Features
- Customer overview and KPI metrics
- Interactive customer filters
- Churn analysis
- Risk analysis
- High-risk customer identification
- Individual customer churn prediction
- Retention strategy recommendations

## Project Structure

```text
Customer_Churn_Analytics/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── app.py
├── best_rf_model.pkl
└── README.md
```

## How to Run the Project

### 1. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost streamlit plotly joblib
```

### 2. Run the Streamlit application

```bash
python -m streamlit run app.py
```

### 3. Open the dashboard

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## Dashboard Screenshots

### 1. Dashboard Overview
![Dashboard Overview](screenshots/dashboard_overview.png)

### 2. Risk Analysis
![Risk Analysis](screenshots/risk_analysis.png)

### 3. High-Risk Customers
![High-Risk Customers](screenshots/high_risk_customers.png)


## Business Value
This project demonstrates how machine learning can support customer retention by identifying high-risk customers, understanding churn patterns, and helping businesses prioritize retention efforts.

## Author
Customer Churn Prediction & Retention Analytics — Machine Learning Portfolio Project