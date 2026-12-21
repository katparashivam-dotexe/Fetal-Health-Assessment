import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Load the original dataset
df = pd.read_csv("data/ctg_dataset.csv")

print("Original dataset shape:", df.shape)

# 2. Remove exact duplicate records
df = df.drop_duplicates()

print("After removing duplicates:", df.shape)
print("Duplicates remaining:", df.duplicated().sum())

# 3. Separate features and target

# Remove both target columns from the input
X = df.drop(columns=["NSP", "CLASS"])

# NSP is the target we want to predict
y = df["NSP"]

print("\nNumber of input features:", X.shape[1])
print("Target distribution:")
print(y.value_counts().sort_index())

# 4. Split into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. Display split information

print("\n--- DATA SPLIT RESULTS ---")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting target distribution:")
print(y_test.value_counts().sort_index())

# 6. Save the prepared datasets

Path("data/processed").mkdir(parents=True, exist_ok=True)

X_train.to_csv("data/processed/X_train.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)

y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

print("\nPreprocessing completed successfully!")