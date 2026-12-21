import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/ctg_dataset.csv")

# 1. Basic information
print("\n--- DATASET INFORMATION ---")
print("Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

# 2. Check missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 3. Check duplicate records
print("\n--- DUPLICATE RECORDS ---")
print("Duplicates:", df.duplicated().sum())

# 4. Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

# 5. Target distribution
print("\n--- FETAL HEALTH DISTRIBUTION ---")
print(df["NSP"].value_counts().sort_index())

# 6. Visualise target distribution
sns.countplot(data=df, x="NSP")

plt.title("Distribution of Fetal Health Classes")
plt.xlabel("Fetal Health Class")
plt.ylabel("Number of Records")

plt.xticks(
    ticks=[0, 1, 2],
    labels=["Normal", "Suspect", "Pathological"]
)

plt.tight_layout()
plt.show()