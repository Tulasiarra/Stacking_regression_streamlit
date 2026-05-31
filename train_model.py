import pandas as pd
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, StackingRegressor

# Load Dataset
data = fetch_california_housing()

df = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

df["Price"] = data.target

df.to_csv("california.csv", index=False)

print("Dataset Saved Successfully")

# Features & Target
X = df.drop("Price", axis=1)
y = df["Price"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Base Models
lr = LinearRegression()

dt = DecisionTreeRegressor(
    max_depth=10,
    random_state=42
)

rf = RandomForestRegressor(
    n_estimators=50,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

# Stacking Regressor
estimators = [
    ("lr", lr),
    ("dt", dt),
    ("rf", rf)
]

stack_model = StackingRegressor(
    estimators=estimators,
    final_estimator=LinearRegression(),
    n_jobs=-1
)

print("Training Model...")

stack_model.fit(X_train, y_train)

# Save Model (Compressed)
joblib.dump(
    stack_model,
    "model.pkl",
    compress=9
)

print("Model Saved Successfully")

# Check Model Size
import os

size_mb = os.path.getsize("model.pkl") / (1024 * 1024)

print(f"Model Size: {size_mb:.2f} MB")