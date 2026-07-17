"""
utils.py
---------
Shared constants and helper functions used by both train_model.py and app.py.

Author: Nadeem Gohar
"""

FEATURES = [
    "Monthly_Recharge_PKR",
    "Call_Minutes",
    "SMS_Count",
    "Data_Usage_GB",
    "Tenure_Months",
    "Complaint_Count",
]

FEATURE_LABELS = {
    "Monthly_Recharge_PKR": "Monthly Recharge (PKR)",
    "Call_Minutes": "Call Minutes / month",
    "SMS_Count": "SMS Count / month",
    "Data_Usage_GB": "Data Usage (GB/month)",
    "Tenure_Months": "Tenure (months)",
    "Complaint_Count": "Complaints (last 6 months)",
}


def name_segment(profile_row) -> dict:
    """
    Turns a cluster's mean feature values into a human-readable segment
    name, emoji, and short description using simple, explainable rules,
    tuned for a Pakistani telecom subscriber base (Jazz, Zong, Telenor,
    Ufone).

    profile_row: a pandas Series with the FEATURES as its index
                 (i.e. one row from the cluster profile table).
    """
    recharge = profile_row["Monthly_Recharge_PKR"]
    minutes = profile_row["Call_Minutes"]
    data = profile_row["Data_Usage_GB"]
    tenure = profile_row["Tenure_Months"]
    complaints = profile_row["Complaint_Count"]

    if recharge > 1800 and tenure > 30 and complaints < 3:
        return {
            "name": "High-Value Loyal Subscribers",
            "emoji": "💎",
            "color": "#a78bfa",
            "description": "High recharge, long tenure, very few complaints. "
                            "Your most valuable and stable subscriber base — "
                            "protect this segment with loyalty perks."
        }
    if data > 20 and recharge > 1000:
        return {
            "name": "Data-Heavy Users",
            "emoji": "📶",
            "color": "#22d3ee",
            "description": "Consume large amounts of mobile data with solid "
                            "recharge value. Prime candidates for data bundle "
                            "upsells and 4G/5G plan upgrades."
        }
    if complaints > 3 and recharge < 900:
        return {
            "name": "At-Risk / Churn-Prone",
            "emoji": "⚠️",
            "color": "#f472b6",
            "description": "Low recharge, frequent complaints — strong churn "
                            "risk. Needs proactive retention offers or "
                            "service-quality follow-up before they switch networks."
        }
    if recharge < 600 and minutes < 150 and data < 5:
        return {
            "name": "Budget / Low-Usage Subscribers",
            "emoji": "🌱",
            "color": "#94a3b8",
            "description": "Minimal recharge and usage across the board. "
                            "Price-sensitive customers best reached with "
                            "low-cost bundles rather than premium plans."
        }
    return {
        "name": "New / Growing Subscribers",
        "emoji": "🚀",
        "color": "#fbbf24",
        "description": "Shorter tenure with moderate, often-rising usage. "
                        "Good targets for onboarding offers to build loyalty "
                        "early in the relationship."
    }
