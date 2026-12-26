import os
import random
import numpy as np
import pandas as pd

# 1. Setup & Reproducibility
np.random.seed(42)
random.seed(42)
os.makedirs("data", exist_ok=True)

n_rows = 15000

# 2. Generate Realistic Base Subscriber Data
customer_ids = [f"OTT-{100000 + i}" for i in range(n_rows)]
ages = np.random.randint(18, 68, size=n_rows)
genders = np.random.choice(["Male", "Female", "Other"], size=n_rows, p=[0.48, 0.49, 0.03])
regions = np.random.choice(["North", "South", "West", "East", "Central"], size=n_rows)

plans = np.random.choice(
    ["Mobile", "Basic", "Standard", "Premium"],
    size=n_rows,
    p=[0.25, 0.30, 0.28, 0.17]
)
plan_price_map = {"Mobile": 149.0, "Basic": 199.0, "Standard": 499.0, "Premium": 649.0}
monthly_charges = np.array([plan_price_map[p] for p in plans])

tenure_months = np.random.randint(1, 61, size=n_rows)
auto_renew = np.random.choice(["Yes", "No"], size=n_rows, p=[0.68, 0.32])
payment_methods = np.random.choice(
    ["UPI", "Credit Card", "Debit Card", "NetBanking", "Wallet"],
    size=n_rows,
    p=[0.42, 0.22, 0.18, 0.10, 0.08]
)

# Behavioral metrics
weekly_watch_hours = np.round(np.random.gamma(shape=2.5, scale=4.5, size=n_rows), 1)
days_since_last_login = np.random.exponential(scale=12, size=n_rows).astype(int)
content_completion_rate = np.round(np.random.beta(a=5, b=2, size=n_rows) * 100, 1)  # Percentage 0-100
support_tickets = np.random.poisson(lam=0.8, size=n_rows)
payment_failures = np.random.choice([0, 1, 2, 3, 4], size=n_rows, p=[0.70, 0.16, 0.08, 0.04, 0.02])
devices_registered = np.random.randint(1, 6, size=n_rows)

# Signup dates across 2021-2026
base_dates = pd.to_datetime("2026-11-01") - pd.to_timedelta(tenure_months * 30, unit="D")

# 3. Calculate Realistic Churn Logic (~24% churn rate)
churn_score = (
    -2.1
    + 1.35 * (auto_renew == "No")
    + 0.65 * payment_failures
    + 0.35 * support_tickets
    + 0.04 * days_since_last_login
    - 0.06 * weekly_watch_hours
    - 0.02 * tenure_months
    + 0.45 * (plans == "Premium")
)
churn_prob = 1 / (1 + np.exp(-churn_score))
churn = np.where(np.random.rand(n_rows) < churn_prob, "Yes", "No")

df = pd.DataFrame({
    "customer_id": customer_ids,
    "signup_date": base_dates.strftime("%Y-%m-%d"),
    "age": ages,
    "gender": genders,
    "region": regions,
    "subscription_plan": plans,
    "monthly_charges": monthly_charges,
    "tenure_months": tenure_months,
    "auto_renew": auto_renew,
    "payment_method": payment_methods,
    "weekly_watch_hours": weekly_watch_hours,
    "days_since_last_login": days_since_last_login,
    "completion_rate_pct": content_completion_rate,
    "support_tickets": support_tickets,
    "payment_failures": payment_failures,
    "devices_registered": devices_registered,
    "churn": churn
})

# ==========================================
# 4. INJECT REAL-WORLD DATA CORRUPTIONS
# ==========================================

# A. Standard Missing Values (NaN) across multiple columns
for col, frac in [
    ("age", 0.04),
    ("gender", 0.03),
    ("region", 0.05),
    ("weekly_watch_hours", 0.06),
    ("completion_rate_pct", 0.05),
    ("payment_method", 0.03),
]:
    idx = df.sample(frac=frac, random_state=np.random.randint(1000)).index
    df.loc[idx, col] = np.nan

# B. Disguised Nulls ("N/A", "?", "null", "unknown", empty spaces)
disguised_tokens = ["N/A", "?", "null", "None", "   ", "unknown"]
for col in ["gender", "region", "payment_method", "auto_renew"]:
    idx = df.sample(frac=0.025, random_state=np.random.randint(1000)).index
    df.loc[idx, col] = np.random.choice(disguised_tokens, size=len(idx))

# C. Text Casing & Leading/Trailing Whitespace Chaos
def mess_up_text(val):
    if pd.isna(val):
        return val
    choice = random.choice(["lower", "upper", "space", "typo"])
    if choice == "lower":
        return str(val).lower()
    elif choice == "upper":
        return str(val).upper()
    elif choice == "space":
        return f"  {val} "
    return str(val)

for col in ["subscription_plan", "gender", "auto_renew", "churn"]:
    idx = df.sample(frac=0.18, random_state=np.random.randint(1000)).index
    df.loc[idx, col] = df.loc[idx, col].apply(mess_up_text)

# D. Currency & Unit Symbols Inside Numeric Columns (forces object dtype!)
df["monthly_charges"] = df["monthly_charges"].astype(object)
idx_curr = df.sample(frac=0.22, random_state=101).index
df.loc[idx_curr, "monthly_charges"] = df.loc[idx_curr, "monthly_charges"].apply(
    lambda x: random.choice([f"₹{x}", f"Rs. {x}", f"{x}/-"]) if pd.notna(x) else x
)

df["weekly_watch_hours"] = df["weekly_watch_hours"].astype(object)
idx_hrs = df.sample(frac=0.20, random_state=102).index
df.loc[idx_hrs, "weekly_watch_hours"] = df.loc[idx_hrs, "weekly_watch_hours"].apply(
    lambda x: random.choice([f"{x} hrs", f"{x}h"]) if pd.notna(x) else x
)

df["completion_rate_pct"] = df["completion_rate_pct"].astype(object)
idx_pct = df.sample(frac=0.25, random_state=103).index
df.loc[idx_pct, "completion_rate_pct"] = df.loc[idx_pct, "completion_rate_pct"].apply(
    lambda x: f"{x}%" if pd.notna(x) else x
)

# E. Impossible Domain Outliers & Negative Numbers
df.loc[df.sample(n=85, random_state=201).index, "age"] = np.random.choice([-5, 0, 145, 210], size=85)
df.loc[df.sample(n=95, random_state=202).index, "tenure_months"] = np.random.randint(-12, 0, size=95)
df.loc[df.sample(n=70, random_state=203).index, "days_since_last_login"] = np.random.randint(-15, 0, size=70)
df.loc[df.sample(n=60, random_state=204).index, "completion_rate_pct"] = np.random.uniform(105.0, 160.0, size=60).round(1)

# F. Mixed Date Formats in signup_date
idx_date1 = df.sample(frac=0.25, random_state=301).index
df.loc[idx_date1, "signup_date"] = pd.to_datetime(df.loc[idx_date1, "signup_date"]).dt.strftime("%d/%m/%Y")

idx_date2 = df.sample(frac=0.15, random_state=302).index
df.loc[idx_date2, "signup_date"] = pd.to_datetime(df.loc[idx_date2, "signup_date"], format="mixed").dt.strftime("%b %d, %Y")

# G. Duplicate Rows (exact duplicates + slightly modified duplicates)
exact_dups = df.sample(n=320, random_state=401)
partial_dups = df.sample(n=180, random_state=402).copy()
partial_dups["days_since_last_login"] = partial_dups["days_since_last_login"] + 2  # Updated record

df_dirty = pd.concat([df, exact_dups, partial_dups], ignore_index=True)
df_dirty = df_dirty.sample(frac=1, random_state=99).reset_index(drop=True)  # Shuffle rows

# Save Raw Messy Dataset
output_path = "data/raw_ott_churn.csv"
df_dirty.to_csv(output_path, index=False)

# ==========================================
# 5. AUTOMATED DATA AUDIT REPORT (FOR VIVA/REPORT)
# ==========================================
print("=" * 60)
print(f"RAW DATASET SAVED: {output_path}")
print(f"Total Rows: {len(df_dirty)} | Total Columns: {df_dirty.shape[1]}")
print(f"Duplicate customer_id entries: {df_dirty.duplicated(subset=['customer_id']).sum()}")
print("=" * 60)

audit_rows = []
for col in df_dirty.columns:
    null_cnt = df_dirty[col].isna().sum()
    disguised_cnt = df_dirty[col].astype(str).str.strip().isin(["N/A", "?", "null", "None", "", "unknown"]).sum()
    audit_rows.append({
        "Column": col,
        "Dtype": str(df_dirty[col].dtype),
        "True_NaNs": null_cnt,
        "Disguised_Nulls": disguised_cnt,
        "Sample_Messy_Values": list(df_dirty[col].dropna().unique()[:4])
    })

audit_df = pd.DataFrame(audit_rows)
print(audit_df.to_string(index=False))