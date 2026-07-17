"""
train_model.py
----------------
Trains a K-Means clustering model to segment Pakistani telecom subscribers
(Jazz, Zong, Telenor, Ufone) based on usage behavior.

Author: Nadeem Gohar

Pipeline:
    1. Load subscriber data
    2. Feature scaling (StandardScaler)
    3. Determine optimal number of clusters (Elbow method + Silhouette score)
    4. Fit final K-Means model
    5. Save model, scaler, and cluster-labeled dataset for the Streamlit app
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from utils import FEATURES, name_segment

DATA_PATH = "data/telecom_customers.csv"
MODEL_DIR = "models"
ASSETS_DIR = "assets"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from {path}")
    return df


def find_optimal_k(X_scaled, k_range=range(2, 11)):
    """Elbow method (inertia) + silhouette score to help pick k."""
    inertias = []
    silhouettes = []

    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(list(k_range), inertias, marker="o", color="#7c3aed")
    axes[0].set_title("Elbow Method")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia (WCSS)")

    axes[1].plot(list(k_range), silhouettes, marker="o", color="#0ea5e9")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Score")

    plt.tight_layout()
    os.makedirs(ASSETS_DIR, exist_ok=True)
    plt.savefig(f"{ASSETS_DIR}/elbow_silhouette.png", dpi=150)
    plt.close()

    best_k = list(k_range)[int(np.argmax(silhouettes))]
    print(f"Silhouette-recommended k: {best_k}")
    return best_k, inertias, silhouettes


def main():
    df = load_data(DATA_PATH)
    X = df[FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    find_optimal_k(X_scaled)

    # Data was generated with 5 underlying behavioral groups
    final_k = 5

    kmeans = KMeans(n_clusters=final_k, init="k-means++", n_init=10, random_state=42)
    df["Cluster"] = kmeans.fit_predict(X_scaled)

    score = silhouette_score(X_scaled, df["Cluster"])
    print(f"Final model: k={final_k}, silhouette score={score:.3f}")

    profile = df.groupby("Cluster")[FEATURES].mean().round(1)
    print("\nCluster profiles:\n", profile)

    print("\nSegment names:")
    for cluster_id, row in profile.iterrows():
        seg = name_segment(row)
        print(f"  Cluster {cluster_id}: {seg['emoji']} {seg['name']} - {seg['description']}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(kmeans, f"{MODEL_DIR}/kmeans_model.pkl")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
    joblib.dump(FEATURES, f"{MODEL_DIR}/features.pkl")
    profile.to_csv(f"{MODEL_DIR}/cluster_profiles.csv")
    df.to_csv(DATA_PATH.replace(".csv", "_clustered.csv"), index=False)

    print("\nSaved: models/kmeans_model.pkl, models/scaler.pkl, "
          "models/features.pkl, models/cluster_profiles.csv, "
          "data/telecom_customers_clustered.csv")


if __name__ == "__main__":
    main()
