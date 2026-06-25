import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

st.title("💳 Credit Card Customer Segmentation")

uploaded_file = st.file_uploader(
    "Upload Customer Data CSV",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Dataset Shape")
    st.write(df.shape)

    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    # Fill missing values
    df.fillna(df.median(numeric_only=True), inplace=True)

    # Remove ID column
    if "CUST_ID" in df.columns:
        df.drop("CUST_ID", axis=1, inplace=True)

    # Scaling
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df)

    # Number of clusters
    k = st.slider(
        "Select Number of Clusters",
        min_value=2,
        max_value=10,
        value=3
    )

    # KMeans
    model = KMeans(
        n_clusters=k,
        random_state=42
    )

    clusters = model.fit_predict(scaled_data)

    df["Cluster"] = clusters

    # Silhouette Score
    score = silhouette_score(
        scaled_data,
        clusters
    )

    st.subheader("Silhouette Score")
    st.write(round(score,3))

    # Cluster Distribution
    st.subheader("Cluster Distribution")
    st.bar_chart(df["Cluster"].value_counts())

    # Scatter Plot
    st.subheader("Customer Segments")

    fig, ax = plt.subplots()

    ax.scatter(
        df["PURCHASES"],
        df["CREDIT_LIMIT"],
        c=df["Cluster"]
    )

    ax.set_xlabel("Purchases")
    ax.set_ylabel("Credit Limit")

    st.pyplot(fig)

    st.subheader("Clustered Data")
    st.dataframe(df.head())
