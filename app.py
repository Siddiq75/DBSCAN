import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

st.set_page_config(
    page_title="DBSCAN Clustering",
    layout="wide"
)

st.title("DBSCAN Clustering")

# ==========================
# Dataset
# ==========================

uploaded_file = st.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success("Dataset uploaded successfully.")
    else:
        wine = load_wine(as_frame=True)
        df = wine.frame
        st.info("Using built-in Wine dataset.")

except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

# ==========================
# Preview
# ==========================

st.subheader("Dataset Preview")
st.dataframe(df.head())

st.write("Dataset Shape:", df.shape)

# ==========================
# Feature Selection
# ==========================

numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()

selected_features = st.multiselect(
    "Select Features",
    numeric_columns,
    default=numeric_columns
)

if len(selected_features) < 2:
    st.warning("Please select at least two features.")
    st.stop()

X = df[selected_features].copy()

# ==========================
# Missing Values
# ==========================

X = X.fillna(X.mean())

# ==========================
# Scaling
# ==========================

scaler = StandardScaler()

try:
    X_scaled = scaler.fit_transform(X)
except Exception as e:
    st.error(f"Scaling failed: {e}")
    st.stop()

# ==========================
# Parameters
# ==========================

eps = st.slider(
    "Epsilon (eps)",
    min_value=0.1,
    max_value=5.0,
    value=0.5,
    step=0.1
)

min_samples = st.slider(
    "Minimum Samples",
    min_value=2,
    max_value=20,
    value=5
)

# ==========================
# DBSCAN
# ==========================

model = DBSCAN(
    eps=eps,
    min_samples=min_samples
)

try:
    labels = model.fit_predict(X_scaled)
except Exception as e:
    st.error(f"Clustering failed: {e}")
    st.stop()

# ==========================
# Results
# ==========================

result_df = df.copy()
result_df["Cluster"] = labels

# ==========================
# Visualization
# ==========================

st.subheader("Cluster Visualization")

try:
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots()

    scatter = ax.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=labels
    )

    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title("DBSCAN Clustering")

    plt.colorbar(scatter)

    st.pyplot(fig)

except Exception as e:
    st.error(f"Visualization failed: {e}")

# ==========================
# Noise Analysis
# ==========================

st.subheader("Noise Analysis")

noise_points = (labels == -1).sum()

st.write(f"Noise Points Detected: {noise_points}")

# ==========================
# Cluster Distribution
# ==========================

st.subheader("Cluster Distribution")

cluster_counts = (
    result_df["Cluster"]
    .value_counts()
    .reset_index()
)

cluster_counts.columns = ["Cluster", "Count"]

st.dataframe(cluster_counts)

# ==========================
# Clustered Dataset
# ==========================

st.subheader("Clustered Dataset")

st.dataframe(result_df.head())

# ==========================
# Download Results
# ==========================

csv = result_df.to_csv(index=False)

st.download_button(
    label="Download Results",
    data=csv,
    file_name="dbscan_results.csv",
    mime="text/csv"
)