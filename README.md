# 📡 Telecom Customer Segmentation (Pakistan) — K-Means Clustering

A machine learning project that segments **Pakistani telecom subscribers**
(Jazz, Zong, Telenor, Ufone) into behavioral groups using **K-Means
clustering**, wrapped in a premium interactive **Streamlit** app.

**Created by:** Nadeem Gohar

---

## 🔍 Overview

Telecom operators serve millions of subscribers with wildly different usage
habits — from high-spending loyal customers to at-risk subscribers about to
churn to a competitor. This project groups subscribers into meaningful
segments based on their recharge amount, call/SMS/data usage, tenure, and
complaint history, so retention, upsell, and pricing strategies can be
targeted per segment instead of applied blindly to everyone.

The model finds **5 subscriber segments**:

| Segment | Description |
|---|---|
| 💎 High-Value Loyal Subscribers | High recharge, long tenure, very few complaints — the most valuable base |
| 📶 Data-Heavy Users | Consume large amounts of mobile data with solid recharge — upsell targets for 4G/5G bundles |
| ⚠️ At-Risk / Churn-Prone | Low recharge, frequent complaints — strong churn risk, needs retention offers |
| 🌱 Budget / Low-Usage Subscribers | Minimal recharge and usage — price-sensitive, best reached with low-cost bundles |
| 🚀 New / Growing Subscribers | Short tenure, moderate/rising usage — good onboarding-offer targets |

---

## 🖥️ App Features

- **Single Subscriber** — enter a subscriber's usage profile via sliders (recharge, minutes, SMS, data, tenure, complaints) and instantly see their segment, with a radar chart comparing them to their segment's average.
- **Bulk Segmentation** — upload a CSV of your subscriber base and get every subscriber labeled with a segment, downloadable as CSV, plus distribution charts and a segment-mix-by-network-provider breakdown.
- **Segment Explorer** — browse detailed profiles and stats for each of the 5 segments, and see subscriber distribution across Jazz, Zong, Telenor, and Ufone.
- Premium dark-themed, glassmorphism UI built with custom CSS and Plotly charts.

---

## 🧠 How It Works

1. **Data**: `data/generate_data.py` generates a realistic synthetic dataset of 1,100 Pakistani telecom subscribers with six usage-behavior features plus provider, city, and plan type (easy to swap for real operator data with the same columns).
2. **Preprocessing**: Features are standardized with `StandardScaler`.
3. **Model selection**: `train_model.py` runs the **Elbow Method** and **Silhouette Score** across k=2 to 10 to validate cluster count.
4. **Clustering**: A final `KMeans` model (k=5) is fit and saved with `joblib`.
5. **Segment naming**: Each cluster's centroid is mapped to a human-readable, explainable segment name via rule-based logic in `utils.py`.
6. **App**: `app.py` loads the saved model/scaler and serves predictions and visualizations through Streamlit.

---

## 📁 Project Structure

```
telecom-segmentation/
├── app.py                                # Streamlit app
├── train_model.py                        # Training pipeline (elbow method, silhouette, K-Means)
├── utils.py                              # Shared constants + segment naming logic
├── requirements.txt
├── .gitignore
├── README.md
├── data/
│   ├── generate_data.py                  # Synthetic dataset generator
│   ├── telecom_customers.csv             # Raw generated dataset
│   └── telecom_customers_clustered.csv   # Dataset with cluster labels (used by app)
├── models/
│   ├── kmeans_model.pkl                  # Trained K-Means model
│   ├── scaler.pkl                        # Fitted StandardScaler
│   ├── features.pkl                      # Feature list used at train time
│   └── cluster_profiles.csv              # Mean feature values per cluster
└── assets/
    └── elbow_silhouette.png              # Elbow + silhouette diagnostic plot
```

---

## 🚀 Running Locally

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/telecom-segmentation.git
cd telecom-segmentation

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Regenerate data and retrain the model
python data/generate_data.py
python train_model.py

# 4. Launch the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## ☁️ Deploying to Streamlit Community Cloud

1. Push this repo to GitHub (see below).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in.
3. Click **New app**, select this repository, branch `main`, and set the main file path to `app.py`.
4. Deploy — Streamlit Cloud installs `requirements.txt` automatically.

> **Note:** The `models/` and `data/` folders (including the `.pkl` and `.csv` files) must be committed to the repo — the app loads them directly at runtime, there's no separate training step in the cloud.

---

## 📤 Pushing to GitHub

```bash
git init
git add .
git commit -m "Initial commit: Telecom Customer Segmentation app"
git branch -M main
git remote add origin https://github.com/<your-username>/telecom-segmentation.git
git push -u origin main
```

---

## 🛠️ Tech Stack

- **Python 3**
- **Scikit-learn** — K-Means, StandardScaler, silhouette scoring
- **Pandas / NumPy** — data handling
- **Plotly** — interactive charts
- **Streamlit** — web app framework

---

## 📌 Retraining with Real Data

To use real operator data instead of the synthetic dataset, provide a CSV
with these columns and re-run `train_model.py`:

```
Monthly_Recharge_PKR, Call_Minutes, SMS_Count, Data_Usage_GB, Tenure_Months, Complaint_Count
```

The segment-naming logic in `utils.py` is rule-based (not hardcoded to
cluster index), so it will adapt automatically to new centroid values.

> Note: `Network_Provider` (Jazz/Zong/Telenor/Ufone), `City`, and `Plan_Type`
> are reference/demographic fields used for breakdown charts — they are not
> used as clustering inputs, since segmentation is based purely on usage
> behavior.

---

## 👤 Author

**Nadeem Gohar**
