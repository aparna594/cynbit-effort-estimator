import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load dataset
df = pd.read_csv("data/02.desharnais.csv")

# Input features
features = [
    "TeamExp",
    "ManagerExp",
    "Transactions",
    "Entities",
    "PointsAjust",
    "Language"
]

X = df[features].copy()
y = df["Effort"]

# Treat negative experience as unknown
X[["TeamExp", "ManagerExp"]] = (
    X[["TeamExp", "ManagerExp"]].replace(-1, float("nan"))
)

# Feature categories
numeric_features = [
    "TeamExp",
    "ManagerExp",
    "Transactions",
    "Entities",
    "PointsAjust"
]

categorical_features = ["Language"]

# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline,
     categorical_features)
])

# Complete ML pipeline
model = Pipeline([
    ("preprocessing", preprocessor),
    ("regression", LinearRegression())
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
print("Training model...")
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("\nModel Evaluation")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/effort_model.pkl")

print("\nModel saved successfully!")
