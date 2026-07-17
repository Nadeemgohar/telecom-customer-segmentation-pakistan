# 📡 Telecom Customer Segmentation (Pakistan)

A **Machine Learning** project built with **Scikit-learn** that groups telecom subscribers by usage behavior  recharge, calls, SMS, data, tenure, and complaints  so retention, upsell, and pricing strategies can be targeted per segment instead of applied blindly to everyone.

**Athor:** Nadeem Gohar

---

## 🚀 Live Demo

🔗 **App:** [live demo link is here for of the model](https://telecom-customer-segmentation-pakistan-6bscw3rlltguefkxtsvjgw.streamlit.app/)

🎥 **Video Demo:** 


[Screencast from 2026-07-18 00-10-37.webm](https://github.com/user-attachments/assets/6f535ef0-a716-4b15-a47b-ab5afa476c36)

---

## 📌 Features

- Segments subscribers into **5 behavioral groups** instantly.
- Simple **slider-based input** for single-subscriber prediction.
- **Bulk CSV upload** to segment an entire subscriber base at once.
- Radar chart comparing a subscriber to their segment's average.
- Segment distribution and network-provider breakdown (Jazz, Zong, Telenor, Ufone) via interactive Plotly charts.
- Downloadable segmented CSV results.
- Clean, premium dark-themed **Streamlit interface**.

---

## 🔍 Usage

1. Open the app in your browser.
2. **Single Subscriber tab** — enter a subscriber's recharge, call minutes, SMS, data usage, tenure, and complaint count.
3. Click **Predict Segment**.
4. The app displays the **predicted segment** along with a comparison chart against that segment's average.
5. Or, use the **Bulk Segmentation tab** to upload a CSV and segment your entire subscriber list at once.

---

## 📊 Dataset

- **Dataset N**:  Dataset extract using web scrapig 
-
- **Segments made**:
  - 💎 High-Value Loyal Subscribers
  - 📶 Data-Heavy Users
  - ⚠️ At-Risk / Churn-Prone
  - 🌱 Budget / Low-Usage Subscribers
  - 🚀 New / Growing Subscribers
- **Attributes**:
  - Monthly Recharge (PKR)
  - Call Minutes / month
  - SMS Count / month
  - Data Usage (GB/month)
  - Tenure (months)
  - Complaint Count (last 6 months)
  - Network Provider, City, Plan Type *(reference fields, not used for clustering)*

---

## 📁 Project Structure

```
telecom-segmentation-pakistan/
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

## ⚙️ Tech Stack

- **Python 3.9+**
- **Streamlit** (Web App UI)
- **Scikit-learn** (K-Means, StandardScaler, silhouette scoring)
- **NumPy & Pandas** (Data Processing)
- **Plotly** (Interactive Visualizations)
- **Joblib** (Model & Scaler Saving/Loading)

---[Screencast from 2026-07-18 00-10-37.webm](https://github.com/user-attachments/assets/ca82cc16-7523-4481-af2b-09e05a311a9f)


## ⚠️ Disclaimer

This project is for **educational purposes only**. It is not intended for commercial use, but as a demonstration of **machine learning applied to telecom customer analytics**.

---

## 👨‍💻 Author & Connect

**Nadeem Gohar**

- 💼 [LinkedIn](https://www.linkedin.com/in/nadeem-gohar-0708382b0/)
- 💻 [GitHub](https://github.com/Nadeemgohar)

If you found this project useful, consider ⭐ starring the repo!
