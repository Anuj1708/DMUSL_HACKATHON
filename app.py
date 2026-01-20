import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

st.set_page_config(layout="wide")
st.title("K-Means Clustering Interactive Dashboard")

# Sidebar - Upload
st.sidebar.header("Upload Preprocessed Dataset")
file = st.sidebar.file_uploader("Upload CSV or Excel File", type=["csv", "xlsx"])

if file is not None:
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)

    st.subheader("Dataset Preview")
    st.dataframe(df)

    # Select only numeric columns (NO preprocessing, just selection)
    numeric_df = df.select_dtypes(include=['number'])

    # ---------------- EDA SECTION ----------------
    st.sidebar.header("EDA")

    if st.sidebar.checkbox("Show Data Summary"):
        st.subheader("Statistical Summary (Numeric Columns Only)")
        st.write(numeric_df.describe())

    if st.sidebar.checkbox("Show Correlation Heatmap"):
        st.subheader("Correlation Heatmap")
        fig, ax = plt.subplots()
        cax = ax.matshow(numeric_df.corr())
        fig.colorbar(cax)
        st.pyplot(fig)

    if st.sidebar.checkbox("Show Column Distribution"):
        col = st.sidebar.selectbox("Select Column for Histogram", numeric_df.columns)
        fig, ax = plt.subplots()
        ax.hist(numeric_df[col], bins=30)
        ax.set_title(f"Distribution of {col}")
        st.pyplot(fig)

    # ---------------- K-MEANS SECTION ----------------
    st.sidebar.header("K-Means Clustering")
    k = st.sidebar.slider("Select Number of Clusters (K)", 2, 10, 3)

    if st.sidebar.button("Run K-Means"):
        kmeans = KMeans(n_clusters=k, random_state=42)
        clusters = kmeans.fit_predict(numeric_df)
        df["Cluster"] = clusters

        st.subheader("Clustered Dataset")
        st.dataframe(df)

        # PCA for 2D visualization
        pca = PCA(n_components=2)
        pca_data = pca.fit_transform(numeric_df)
        df["PCA1"] = pca_data[:, 0]
        df["PCA2"] = pca_data[:, 1]

        st.subheader("Cluster Visualization (2D PCA)")
        fig, ax = plt.subplots()
        scatter = ax.scatter(df["PCA1"], df["PCA2"], c=df["Cluster"])
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")
        st.pyplot(fig)

        st.subheader("Cluster Size")
        st.bar_chart(df["Cluster"].value_counts())

else:
    st.info("Upload your preprocessed dataset from the sidebar to start.")
