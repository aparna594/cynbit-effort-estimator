import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create folder for graphs
os.makedirs("reports", exist_ok=True)

# Load dataset
df = pd.read_csv("data/02.desharnais.csv")

# Dataset overview
print("\nDataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nData Types:")
print(df.dtypes)

# Data quality checks
print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

# Statistical analysis
print("\nStatistical Summary:")
print(df.describe())

# Check negative experience values
print("\nNegative Team Experience:",
      (df["TeamExp"] < 0).sum())

print("Negative Manager Experience:",
      (df["ManagerExp"] < 0).sum())

# Outlier detection using IQR
Q1 = df["Effort"].quantile(0.25)
Q3 = df["Effort"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[
    (df["Effort"] < lower) |
    (df["Effort"] > upper)
]

print("\nLower Bound:", lower)
print("Upper Bound:", upper)
print("Number of Potential Outliers:", len(outliers))

print("\nPotential Outliers:")
print(outliers)

# Correlation analysis
correlation = df.corr()

print("\nCorrelation with Effort:")
print(correlation["Effort"].sort_values(
    ascending=False
))

# Graph 1: Effort distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Effort"], kde=True)
plt.title("Effort Distribution")
plt.tight_layout()
plt.savefig("reports/effort_distribution.png")
plt.close()

# Graph 2: Outlier visualization
plt.figure(figsize=(8, 5))
sns.boxplot(x=df["Effort"])
plt.title("Effort Boxplot")
plt.tight_layout()
plt.savefig("reports/effort_boxplot.png")
plt.close()

# Graph 3: Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(correlation, annot=True, fmt=".2f",
            cmap="coolwarm")
plt.title("Feature Correlation")
plt.tight_layout()
plt.savefig("reports/correlation_heatmap.png")
plt.close()

# Graph 4: Function points vs effort
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="PointsAjust", y="Effort")
plt.title("Adjusted Function Points vs Effort")
plt.tight_layout()
plt.savefig("reports/points_vs_effort.png")
plt.close()

print("\nEDA completed successfully!")
print("Graphs saved in reports folder.")
