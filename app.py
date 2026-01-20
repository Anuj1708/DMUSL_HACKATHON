import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

st.set_page_config(layout="wide")
st.title("K-Means Clustering Dashboard")

st.sidebar.header("Upload Dataset")
file = st.sidebar.file_uploader("Upload Preprocessed CSV File", type=["csv", "xlsx"])

if file is not None:
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)

    st.subheader("Dataset Preview")
    st.dataframe(df)

    # -------- EDA SECTION --------
    st.sidebar.header("EDA Options")
    if st.sidebar.checkbox("Show Data Summary"):
        st.subheader("Data Summary")
        st.write(df.describe())

    if st.sidebar.checkbox("Show Correlation Heatmap"):
        st.subheader("Correlation Heatmap")
        fig, ax = plt.subplots()
        cax = ax.matshow(df.corr())
        fig.colorbar(cax)
        st.pyplot(fig)

    if st.sidebar.checkbox("Show Column Distributions"):
        column = st.sidebar.selectbox("Select Column", df.columns)
        fig, ax = plt.subplots()
        ax.hist(df[column], bins=30)
        ax.set_title(f"Distribution of {column}")
        st.pyplot(fig)

    # -------- KMEANS SECTION --------
    st.sidebar.header("K-Means Clustering")
    k = st.sidebar.slider("Select Number of Clusters (K)", 2, 10, 3)

    if st.sidebar.button("Run K-Means"):
        kmeans = KMeans(n_clusters=k, random_state=42)
        clusters = kmeans.fit_predict(df)
        df["Cluster"] = clusters

        st.subheader("Clustered Data")
        st.dataframe(df)

        # PCA for 2D Visualization
        pca = PCA(n_components=2)
        pca_data = pca.fit_transform(df.drop("Cluster", axis=1))
        df["PCA1"] = pca_data[:, 0]
        df["PCA2"] = pca_data[:, 1]

        st.subheader("Cluster Visualization (2D PCA)")
        fig, ax = plt.subplots()
        scatter = ax.scatter(df["PCA1"], df["PCA2"], c=df["Cluster"])
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")
        st.pyplot(fig)

        st.subheader("Cluster Sizes")
        st.bar_chart(df["Cluster"].value_counts())

else:
    st.info("Please upload your preprocessed dataset from the sidebar.")
