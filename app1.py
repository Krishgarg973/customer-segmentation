from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="Customer Segmentation App",
    page_icon="👥",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp {
        background: #000000;
        color: #f5f5f7;
    }
    .block-container {
        max-width: 1000px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }
    h1 {
        font-size: 2.6rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.035em;
    }
    div[data-testid="stNumberInput"] input {
        background-color: #10111b;
        color: #f5f5f7;
        border-radius: 10px;
    }
    div[data-testid="stNumberInput"] button {
        background-color: #10111b;
        color: #f5f5f7;
    }
    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background: #08090d;
        color: #f5f5f7;
        border: 1px solid #343744;
        border-radius: 10px;
        padding: 0.55rem 1rem;
    }
    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        border-color: #a7b2ff;
        color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Customer Segmentation App")
st.write("Enter customer details to predict the segment.")

FEATURES = [
    "Age",
    "Income",
    "Total_Spending",
    "NumWebPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "Recency",
]
SPEND_COLUMNS = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
]
REQUIRED_COLUMNS = [
    "Year_Birth",
    "Income",
    "NumWebPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "Recency",
    *SPEND_COLUMNS,
]


@st.cache_resource
def train_model(dataset_path: str) -> tuple[StandardScaler, KMeans, int]:
    try:
        customers = pd.read_csv(dataset_path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        raise ValueError(f"Could not read the training CSV: {error}") from error

    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in customers.columns
    ]
    if missing_columns:
        raise ValueError(
            "The training CSV is missing required columns: "
            + ", ".join(missing_columns)
        )

    numeric_columns = [
        column for column in REQUIRED_COLUMNS if column != "Year_Birth"
    ] + ["Year_Birth"]
    for column in numeric_columns:
        customers[column] = pd.to_numeric(customers[column], errors="coerce")

    customers["Age"] = pd.Timestamp.today().year - customers["Year_Birth"]
    customers["Total_Spending"] = customers[SPEND_COLUMNS].sum(
        axis=1, min_count=len(SPEND_COLUMNS)
    )
    training = (
        customers[FEATURES]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    if len(training) < 5:
        raise ValueError(
            "The training CSV must contain at least five complete customer rows."
        )

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(training[FEATURES])
    model = KMeans(n_clusters=5, random_state=42, n_init=10)
    model.fit(scaled_features)
    return scaler, model, len(training)


dataset_path = Path(__file__).with_name("customer_segmentation.csv")
try:
    scaler, model, training_rows = train_model(str(dataset_path))
except ValueError as error:
    st.error(str(error))
    st.stop()

with st.form("customer_details"):
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    income = st.number_input(
        "Income", min_value=0, value=50000, step=1000
    )
    spending = st.number_input(
        "Total Spending (sum of purchases)",
        min_value=0,
        value=1000,
        step=50,
    )
    web_purchases = st.number_input(
        "Number of Web Purchases", min_value=0, value=10, step=1
    )
    store_purchases = st.number_input(
        "Number of Store Purchases", min_value=0, value=10, step=1
    )
    web_visits = st.number_input(
        "Number of Web Visits per Month", min_value=0, value=3, step=1
    )
    recency = st.number_input(
        "Recency (days since last purchase)", min_value=0, value=30, step=1
    )
    submitted = st.form_submit_button("Predict Segment")

if submitted:
    customer = pd.DataFrame(
        [
            {
                "Age": age,
                "Income": income,
                "Total_Spending": spending,
                "NumWebPurchases": web_purchases,
                "NumStorePurchases": store_purchases,
                "NumWebVisitsMonth": web_visits,
                "Recency": recency,
            }
        ],
        columns=FEATURES,
    )
    predicted_cluster = int(model.predict(scaler.transform(customer))[0])
    st.success(f"Predicted customer segment: Cluster {predicted_cluster}")
    st.caption(
        f"Prediction based on {training_rows:,} complete customers in the local dataset."
    )