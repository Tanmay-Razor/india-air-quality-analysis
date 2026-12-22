"""Air quality analysis and AQI category model. Needs city_day.csv in the same folder."""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CITIES = ["Delhi", "Mumbai", "Kolkata", "Chennai", "Bengaluru", "Hyderabad"]
FEATURES = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3"]

# 1. Load and clean
df = pd.read_csv("city_day.csv", parse_dates=["Date"])
df = df[df["City"].isin(CITIES)].drop_duplicates(["City", "Date"])
print("Missing values (%):\n", df.isna().mean().mul(100).round(1))
df = df.dropna(subset=["AQI", "AQI_Bucket"]).sort_values("Date")
df["Month"] = df["Date"].dt.month

# 2. Charts
df.pivot_table(index="Date", columns="City", values="AQI").rolling(30, min_periods=10).mean().plot(figsize=(12, 5))
plt.title("30-day average AQI"); plt.tight_layout(); plt.savefig("aqi_trend.png"); plt.close()
df.groupby("Month")["AQI"].mean().plot(kind="bar")
plt.title("Average AQI by month"); plt.tight_layout(); plt.savefig("aqi_month.png"); plt.close()
print("\nCorrelation with AQI:\n", df[FEATURES + ["AQI"]].corr()["AQI"].sort_values(ascending=False))

# 3. Split by date: oldest 80% of dates to train, newest 20% to test
cut = df["Date"].quantile(0.8)
train, test = df[df["Date"] <= cut], df[df["Date"] > cut]
cols = FEATURES + ["Month"]

# 4. Train and compare models
models = {
    "Baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}
for name, model in models.items():
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
    pipe.fit(train[cols], train["AQI_Bucket"])
    pred = pipe.predict(test[cols])
    print(f"\n{name}: accuracy={accuracy_score(test['AQI_Bucket'], pred):.3f}, "
          f"macro F1={f1_score(test['AQI_Bucket'], pred, average='macro'):.3f}")
    print(classification_report(test["AQI_Bucket"], pred, zero_division=0))
