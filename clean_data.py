"""Week 2: clean and transform city_day.csv"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

CITIES = ["Delhi", "Mumbai", "Kolkata", "Chennai", "Bengaluru", "Hyderabad"]
COLS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3"]

df = pd.read_csv("city_day.csv")

# Fix types and names, remove duplicates
df["City"] = df["City"].str.strip()
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["City", "Date"])
df = df[df["City"].isin(CITIES)].drop_duplicates(["City", "Date"])
df = df.sort_values(["City", "Date"]).reset_index(drop=True)

# Impossible values become missing
df[COLS + ["AQI"]] = df[COLS + ["AQI"]].apply(pd.to_numeric, errors="coerce")
df[COLS + ["AQI"]] = df[COLS + ["AQI"]].mask(df[COLS + ["AQI"]] < 0)
df = df.dropna(subset=["AQI", "AQI_Bucket"])

# Split by date before learning anything from the data
cut = df["Date"].quantile(0.8)
is_train = df["Date"] <= cut

# Drop columns that are more than 50% empty in training data
keep = [c for c in COLS if df.loc[is_train, c].isna().mean() <= 0.5]

# Flag outliers (kept, not deleted)
q1, q3 = df.loc[is_train, keep].quantile(0.25), df.loc[is_train, keep].quantile(0.75)
df["Outlier_Flag"] = (df[keep] > q3 + 1.5 * (q3 - q1)).any(axis=1).astype(int)

# Fill gaps: previous reading (up to 2 rows, same city), then training median
df[keep] = df.groupby("City")[keep].ffill(limit=2)
df[keep] = df[keep].fillna(df.loc[is_train, keep].median())

# New features
df["Month"] = df["Date"].dt.month
df["Season"] = df["Month"].map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Summer", 4: "Summer",
                                5: "Summer", 6: "Monsoon", 7: "Monsoon", 8: "Monsoon",
                                9: "Monsoon", 10: "Post-monsoon", 11: "Post-monsoon"})
df["Lockdown"] = (df["Date"] >= "2020-03-25").astype(int)
df.to_csv("cleaned_data.csv", index=False)

# Transform: log, then scale using training data only
model_df = df.copy()
model_df[keep] = np.log1p(model_df[keep])
scaler = StandardScaler().fit(model_df.loc[is_train, keep])
model_df[keep] = scaler.transform(model_df[keep])
model_df = pd.get_dummies(model_df, columns=["City", "Season"], dtype=int)
model_df.to_csv("model_ready_data.csv", index=False)
print("Saved", len(df), "rows. Columns kept:", keep)
