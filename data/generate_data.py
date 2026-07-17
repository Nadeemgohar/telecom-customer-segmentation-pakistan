"""
generate_data.py
-----------------
Generates a synthetic dataset of telecom subscribers in Pakistan for the
Telecom Customer Segmentation project.

Author: Nadeem Gohar

Network providers modeled: Jazz, Zong, Telenor, Ufone — Pakistan's four
major mobile network operators. Provider is a demographic/reference field;
clustering itself is based on usage behavior (recharge, calls, SMS, data,
tenure, complaints), so any operator's subscriber base can be segmented
the same way.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

PROVIDERS = ["Jazz", "Zong", "Telenor", "Ufone"]
CITIES = ["Karachi", "Lahore", "Islamabad", "Faisalabad", "Rawalpindi",
          "Multan", "Peshawar", "Quetta", "Sialkot", "Chichawatni"]


def generate_segment(n, recharge_range, minutes_range, sms_range,
                      data_range, tenure_range, complaint_range):
    return pd.DataFrame({
        "Monthly_Recharge_PKR": np.round(np.random.uniform(*recharge_range, n), 0),
        "Call_Minutes": np.random.randint(*minutes_range, n),
        "SMS_Count": np.random.randint(*sms_range, n),
        "Data_Usage_GB": np.round(np.random.uniform(*data_range, n), 1),
        "Tenure_Months": np.random.randint(*tenure_range, n),
        "Complaint_Count": np.random.randint(*complaint_range, n),
    })


# Five underlying behavioral groups so K-Means has real structure to find.
segments = [
    # High-value loyal subscribers: high recharge, long tenure, low complaints
    generate_segment(220, (2000, 5000), (400, 1200), (20, 100),
                      (15, 40), (36, 96), (0, 2)),
    # Data-heavy users: high data, moderate recharge, younger accounts
    generate_segment(220, (1200, 3000), (150, 500), (10, 60),
                      (25, 60), (6, 36), (0, 3)),
    # At-risk / churn-prone: low recharge, high complaints, declining usage
    generate_segment(220, (200, 800), (20, 150), (5, 40),
                      (0.5, 5), (3, 24), (4, 10)),
    # Budget / low-usage subscribers: minimal everything
    generate_segment(220, (100, 500), (10, 100), (5, 50),
                      (0.2, 3), (1, 48), (0, 3)),
    # New / growing subscribers: short tenure, moderate & rising usage
    generate_segment(220, (500, 1800), (100, 400), (10, 80),
                      (5, 20), (0, 6), (0, 2)),
]

df = pd.concat(segments, ignore_index=True)
df.insert(0, "CustomerID", [f"PK{i+1:05d}" for i in range(len(df))])
df.insert(1, "Network_Provider", np.random.choice(PROVIDERS, size=len(df)))
df.insert(2, "City", np.random.choice(CITIES, size=len(df)))
df.insert(3, "Plan_Type", np.random.choice(["Prepaid", "Postpaid"], size=len(df), p=[0.75, 0.25]))

# Shuffle so segments aren't in contiguous blocks
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

output_path = "data/telecom_customers.csv"
df.to_csv(output_path, index=False)
print(f"Generated {len(df)} telecom subscriber records -> {output_path}")
print(df.head())
