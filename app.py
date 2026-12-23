
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)
st.markdown("""
    <style>
    .main-header {
        font-size: 36px;
        font-weight: 700;
        color: #1F4E79;
        text-align: center;
        padding: 10px;
    }
    .sub-header {
        font-size: 16px;
        color: #666666;
        text-align: center;
        margin-bottom: 25px;
    }
    </style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------
# 2. LOAD DATA AND MODEL
# --------------------------------------------------

data_path = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "powerbi_customer_churn_dashboard.csv"
)

model_path = os.path.join(BASE_DIR, "best_rf_model.pkl")

df = pd.read_csv(data_path)

# Calculate dashboard KPIs
total_customers = len(df)

churned_customers = (
    df["Actual_Churn"].sum()
)

churn_rate = (
    churned_customers / total_customers * 100
    if total_customers > 0 else 0
)

high_risk_customers = (
    df["Risk_Category"] == "High Risk"
).sum()

# --------------------------------------------------
# 3. SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("📊 Churn Analytics")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Churn Analysis",
        "Risk Analysis",
        "High-Risk Customers",
        "Churn Prediction",
        "Retention Strategies"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Customer Churn Prediction & Retention Analytics Project"
)

st.markdown('<div class="main-header">Customer Churn Prediction & Retention Analytics</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Understand customer behavior • Identify churn risks • Improve retention</div>', unsafe_allow_html=True)
st.caption("Machine Learning Powered Customer Retention Dashboard")

# --------------------------------------------------
# 4. DASHBOARD OVERVIEW
# --------------------------------------------------

if page == "Dashboard Overview":

    st.header("Dashboard Overview")
    st.subheader("Filter Customer Data")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        contract_filter = st.multiselect(
            "Select Contract",
            options=sorted(df["Contract"].dropna().unique()),
            default=sorted(df["Contract"].dropna().unique())
        )
    
    with col2:
        internet_filter = st.multiselect(
            "Select Internet Service",
            options=sorted(df["InternetService"].dropna().unique()),
            default=sorted(df["InternetService"].dropna().unique())
        )
    
    with col3:
        churn_filter = st.multiselect(
            "Select Churn Status",
            options=sorted(df["Actual_Churn_Label"].dropna().unique()),
            default=sorted(df["Actual_Churn_Label"].dropna().unique())
        )
    
    filtered_df = df[
        (df["Contract"].isin(contract_filter)) &
        (df["InternetService"].isin(internet_filter)) &
        (df["Actual_Churn_Label"].isin(churn_filter))
    ]
    
    # KPI Cards
    total_customers = len(filtered_df)
    
    churned_customers = len(
        filtered_df[filtered_df["Actual_Churn_Label"] == "Yes"]
    )
    
    retained_customers = total_customers - churned_customers
    
    churn_rate = (
        churned_customers / total_customers * 100
        if total_customers > 0 else 0
    )
    
    high_risk_customers = len(
        filtered_df[filtered_df["Risk_Category"] == "High"]
    )
    
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned_customers:,}")
    col3.metric("Churn Rate", f"{churn_rate:.1f}%")
    col4.metric("High Risk Customers", f"{high_risk_customers:,}")
    
    st.divider()
    # Churn Distribution
    st.subheader("Customer Churn Distribution")

    churn_chart = px.pie(
        filtered_df,
        names="Actual_Churn_Label",
        title="Churned vs Retained Customers",
        hole=0.4
    )

    st.plotly_chart(
        churn_chart,
        use_container_width=True
    )

    # Additional Overview Charts
    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Churn by Contract")

        overview_contract = px.histogram(
            filtered_df,
            x="Contract",
            color="Actual_Churn_Label",
            barmode="group",
            title="Customer Churn by Contract"
        )

        st.plotly_chart(
            overview_contract,
            use_container_width=True
        )

    with col2:

        st.subheader("Churn by Payment Method")

        overview_payment = px.histogram(
            filtered_df,
            x="PaymentMethod",
            color="Actual_Churn_Label",
            barmode="group",
            title="Customer Churn by Payment Method"
        )

        st.plotly_chart(
            overview_payment,
            use_container_width=True
        )

    st.success("Dashboard Overview Loaded Successfully!")

# --------------------------------------------------
# 5. CHURN ANALYSIS
# --------------------------------------------------

elif page == "Churn Analysis":

    st.header("📈 Customer Churn Analysis")

    st.write(
        "Explore customer churn across different service categories."
    )

    col1, col2 = st.columns(2)

    # Churn by Contract
    with col1:

        st.subheader("Churn by Contract Type")

        contract_chart = px.histogram(
            df,
            x="Contract",
            color="Actual_Churn_Label",
            barmode="group",
            title="Customer Churn by Contract",
            labels={
                "Contract": "Contract Type",
                "count": "Number of Customers",
                "Actual_Churn_Label": "Churn Status"
            }
        )

        st.plotly_chart(
            contract_chart,
            use_container_width=True
        )

    # Churn by Payment Method
    with col2:

        st.subheader("Churn by Payment Method")

        payment_chart = px.histogram(
            df,
            x="PaymentMethod",
            color="Actual_Churn_Label",
            barmode="group",
            title="Customer Churn by Payment Method",
            labels={
                "PaymentMethod": "Payment Method",
                "count": "Number of Customers",
                "Actual_Churn_Label": "Churn Status"
            }
        )

        st.plotly_chart(
            payment_chart,
            use_container_width=True
        )

    # Churn by Internet Service
    st.subheader("Churn by Internet Service")

    internet_chart = px.histogram(
        df,
        x="InternetService",
        color="Actual_Churn_Label",
        barmode="group",
        title="Customer Churn by Internet Service"
    )

    st.plotly_chart(
        internet_chart,
        use_container_width=True
    )

# --------------------------------------------------
# 6. RISK ANALYSIS
# --------------------------------------------------

elif page == "Risk Analysis":

    st.header("⚠️ Customer Risk Analysis")

    st.write(
        "Understand the distribution of customers based on their predicted churn risk."
    )

    risk_summary = (
        df["Risk_Category"]
        .value_counts()
        .reindex(
            ["Low Risk", "Medium Risk", "High Risk"],
            fill_value=0
        )
        .reset_index()
    )

    
    risk_summary.columns = [
        "Risk Category",
        "Number of Customers"
    ]

    col1, col2 = st.columns(2)

    # Risk Bar Chart
    with col1:

        st.subheader("Customer Risk Distribution")
        risk_summary = df["Risk_Category"].value_counts().reset_index()
        risk_summary.columns = ["Risk Category", "Number of Customers"]
        
        risk_chart = px.bar(
            risk_summary,
            x="Risk Category",
            y="Number of Customers",
            color="Risk Category",
            title="Customers by Risk Category",
            text="Number of Customers"
        )

        st.plotly_chart(
            risk_chart,
            use_container_width=True
        )

    # Risk Pie Chart
    with col2:

        st.subheader("Risk Category Percentage")

        risk_pie = px.pie(
            risk_summary,
            names="Risk Category",
            values="Number of Customers",
            hole=0.45,
            title="Customer Risk Segmentation"
        )

        st.plotly_chart(
            risk_pie,
            use_container_width=True
        )

    st.subheader("Risk Summary Table")

    st.dataframe(
        risk_summary,
        use_container_width=True,
        hide_index=True
    )

# --------------------------------------------------
# 7. HIGH-RISK CUSTOMERS
# --------------------------------------------------

elif page == "High-Risk Customers":

    st.header("🚨 High-Risk Customer Details")

    st.write(
        "Customers with a predicted churn probability of 60% or higher."
    )

    high_risk_df = df[
        df["Risk_Category"] == "High Risk"
    ].copy()

    display_columns = [
        "Customer_ID",
        "Churn_Probability_Percent",
        "Actual_Churn_Label",
        "Contract",
        "MonthlyCharges",
        "tenure",
        "Retention_Strategy"
    ]

    st.dataframe(
        high_risk_df[display_columns].sort_values(
            by="Churn_Probability_Percent",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="📥 Download High-Risk Customer Report",
        data=high_risk_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="high_risk_customers.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# 8. INDIVIDUAL CUSTOMER CHURN PREDICTION
# --------------------------------------------------

elif page == "Churn Prediction":

    st.header("🔮 Individual Customer Churn Prediction")

    st.write(
        "Enter customer details to estimate their probability of leaving."
    )

    model = joblib.load(model_path)

    with st.form("customer_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1]
            )

            partner = st.selectbox(
                "Partner",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Dependents",
                ["Yes", "No"]
            )

            tenure = st.slider(
                "Tenure (Months)",
                0, 72, 12
            )

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

        with col2:

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=200.0,
                value=70.0
            )

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0
            )

        predict_button = st.form_submit_button(
            "Predict Churn Risk"
        )

        if predict_button:

            customer_data = pd.DataFrame([{
                "gender": gender,
                "SeniorCitizen": senior_citizen,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges
            }])

            churn_probability = model.predict_proba(
                customer_data
            )[0][1]

            st.subheader("Prediction Result")

            st.metric(
                "Churn Probability",
                f"{churn_probability * 100:.2f}%"
            )

            if churn_probability >= 0.60:

                st.error(
                    "High Churn Risk — Immediate Retention Action Recommended"
                )

            elif churn_probability >= 0.30:

                st.warning(
                    "Medium Churn Risk — Monitor This Customer"
                )

            else:

                st.success(
                    "Low Churn Risk — Customer Likely to Stay"
                )

# --------------------------------------------------
# 9. RETENTION STRATEGIES
# --------------------------------------------------

elif page == "Retention Strategies":

    st.header("💡 Retention Strategy Recommendations")

    st.write(
        "Recommended business actions based on customer churn risk."
    )

    retention_data = pd.DataFrame({
        "Risk Category": [
            "High Risk",
            "Medium Risk",
            "Low Risk"
        ],
        "Recommended Action": [
            "Priority personal retention call and customized offers.",
            "Provide loyalty benefits and conduct service check-ins.",
            "Maintain regular engagement and monitor satisfaction."
        ],
        "Business Priority": [
            "Immediate",
            "Moderate",
            "Regular"
        ]
    })

    st.dataframe(
        retention_data,
        use_container_width=True,
        hide_index=True
    )

    risk_summary = (
        df["Risk_Category"]
        .value_counts()
        .reindex(
            ["Low Risk", "Medium Risk", "High Risk"],
            fill_value=0
        )
        .reset_index()
    )

    risk_summary.columns = [
        "Risk Category",
        "Number of Customers"
    ]

    st.subheader("Retention Campaign Priorities")

    for _, row in risk_summary.iterrows():

        risk = row["Risk Category"]
        count = row["Number of Customers"]

        if risk == "High Risk":

            st.error(
                f"🔴 {risk}: {count} customers — Immediate action"
            )

        elif risk == "Medium Risk":

            st.warning(
                f"🟡 {risk}: {count} customers — Monitor and engage"
            )

        else:

            st.success(
                f"🟢 {risk}: {count} customers — Regular engagement"
            )

st.sidebar.caption("Powered by Machine Learning")

