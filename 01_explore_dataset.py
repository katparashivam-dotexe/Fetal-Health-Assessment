import pandas as pd
from pathlib import Path
from ucimlrepo import fetch_ucirepo

# Download CTG dataset
print("Downloading dataset...")

ctg = fetch_ucirepo(id=193)

# Extract input features
X = ctg.data.features

# Extract target columns
y = ctg.data.targets

# Combine features and targets
df = pd.concat([X, y], axis=1)

# Create data folder
Path("data").mkdir(exist_ok=True)

# Save dataset
df.to_csv("data/ctg_dataset.csv", index=False)

print("Dataset downloaded successfully!")

# Display dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Display first five records
print("\nFirst five records:")
print(df.head())

# Display column names
print("\nColumns:")
print(df.columns.tolist())

# Display target distribution
print("\nTarget distribution:")
print(df["NSP"].value_counts().sort_index())