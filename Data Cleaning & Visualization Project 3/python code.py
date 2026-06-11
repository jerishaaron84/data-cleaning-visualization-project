import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dataset.csv/student-mat.csv", sep=';')

print(df.head())

print(df.isnull().sum())

duplicates = df.duplicated().sum()
print("Duplicates:", duplicates)

df.drop_duplicates(inplace=True)


# Select only numeric columns
numeric_df = df.select_dtypes(include=['int64', 'float64'])

Q1 = numeric_df.quantile(0.25)
Q3 = numeric_df.quantile(0.75)
IQR = Q3 - Q1

# Remove outliers
df = df[
    ~((numeric_df < (Q1 - 1.5 * IQR)) |
      (numeric_df > (Q3 + 1.5 * IQR))).any(axis=1)
]

print("New shape:", df.shape)

# Step 8: Explore the Data

# Summary statistics
print(df.describe())

# Correlation matrix
print(df.corr(numeric_only=True))

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(12,8))
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.show()

import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------
# 1. Histograms
# ---------------------------
df.hist(figsize=(12,10))
plt.suptitle("Histograms of Numerical Features")
plt.show()

# ---------------------------
# 2. Correlation Heatmap
# ---------------------------
plt.figure(figsize=(10,8))
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.show()

# ---------------------------
# 3. Bar Chart (Gender Distribution)
# ---------------------------
plt.figure(figsize=(6,4))
df["sex"].value_counts().plot(kind="bar")
plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.show()

df.to_csv("cleaned_data.csv", index=False)

print("Cleaned dataset saved successfully!")

