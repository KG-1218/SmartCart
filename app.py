
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="SmartCart - Customer Segmentation",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 SmartCart")
st.subheader("AI-Powered Customer Segmentation")
st.write("Understand customer behaviour and predict customer segments.")

# Load trained model
@st.cache_resource
def load_model():
    saved = joblib.load("models/clustering_pipeline.pkl")
    return saved

saved = load_model()
model = saved["model"]
features = saved["features"]
reference_date = pd.to_datetime(saved["reference_date"])

st.success("Customer segmentation model loaded successfully!")

st.header("Predict Customer Segment")

with st.form("customer_form"):
    col1, col2 = st.columns(2)

    with col1:
        education = st.selectbox(
            "Education",
            ["Undergraduate", "Graduate", "Postgraduate"]
        )
        living_with = st.selectbox(
            "Living With",
            ["Alone", "Partner"]
        )
        income = st.number_input("Annual Income", min_value=0, value=50000)
        age = st.number_input("Age", min_value=18, max_value=89, value=30)
        recency = st.number_input("Days Since Last Purchase", min_value=0, value=30)

    with col2:
        total_spending = st.number_input("Total Spending", min_value=0, value=1000)
        children = st.number_input("Number of Children", min_value=0, value=0)
        deals = st.number_input("Deal Purchases", min_value=0, value=2)
        web = st.number_input("Web Purchases", min_value=0, value=4)
        catalog = st.number_input("Catalog Purchases", min_value=0, value=2)
        store = st.number_input("Store Purchases", min_value=0, value=5)
        visits = st.number_input("Website Visits per Month", min_value=0, value=5)

    tenure = st.number_input(
        "Customer Tenure (days)",
        min_value=0,
        value=365
    )
    complain = st.selectbox("Has Customer Complained?", [0, 1])
    response = st.selectbox("Responded to Previous Campaign?", [0, 1])

    submitted = st.form_submit_button("Predict Customer Segment")

if submitted:
    customer = pd.DataFrame([{
        "Education": education,
        "Living_With": living_with,
        "Income": income,
        "Recency": recency,
        "NumDealsPurchases": deals,
        "NumWebPurchases": web,
        "NumCatalogPurchases": catalog,
        "NumStorePurchases": store,
        "NumWebVisitsMonth": visits,
        "Complain": complain,
        "Response": response,
        "Age": age,
        "Customer_Tenure_Days": tenure,
        "Total_Spending": total_spending,
        "Total_Children": children
    }], columns=features)

    prediction = model.predict(customer)[0]

    st.success(f"Predicted Customer Segment: {prediction}")
    st.info(
        "This prediction groups the customer with similar "
        "behaviour patterns identified during model training."
    )
