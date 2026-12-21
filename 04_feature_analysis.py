import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load original dataset
df = pd.read_csv("data/ctg_dataset.csv")

# Remove duplicates
df = df.drop_duplicates()

# Set visualisation style
sns.set_style("whitegrid")

# --------------------------------
# 1. Fetal Health Distribution
# --------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="NSP")

plt.title("Fetal Health Class Distribution")
plt.xlabel("Fetal Health")
plt.ylabel("Number of Records")

plt.xticks(
    ticks=[0, 1, 2],
    labels=["Normal", "Suspect", "Pathological"]
)

plt.tight_layout()
plt.savefig("data/class_distribution.png")
plt.show()


# --------------------------------
# 2. Baseline Heart Rate
# --------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="NSP", y="LB")

plt.title("Baseline Heart Rate Across Fetal Health Classes")
plt.xlabel("Fetal Health")
plt.ylabel("Baseline Heart Rate (bpm)")

plt.xticks(
    ticks=[0, 1, 2],
    labels=["Normal", "Suspect", "Pathological"]
)

plt.tight_layout()
plt.savefig("data/baseline_heart_rate.png")
plt.show()


# --------------------------------
# 3. Feature Comparison
# --------------------------------

features = ["LB", "AC", "FM", "UC", "ASTV", "MSTV", "ALTV", "MLTV"]

for feature in features:

    plt.figure(figsize=(7, 5))

    sns.boxplot(data=df, x="NSP", y=feature)

    plt.title(f"{feature} Across Fetal Health Classes")
    plt.xlabel("Fetal Health")
    plt.ylabel(feature)

    plt.xticks(
        ticks=[0, 1, 2],
        labels=["Normal", "Suspect", "Pathological"]
    )

    plt.tight_layout()
    plt.savefig(f"data/{feature}_comparison.png")
    plt.show()


# --------------------------------
# 4. Correlation Heatmap
# --------------------------------

plt.figure(figsize=(16, 12))

correlation = df.drop(columns=["CLASS"]).corr()

sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot=False,
    linewidths=0.3
)

plt.title("Correlation Heatmap of CTG Features and NSP")

plt.tight_layout()
plt.savefig("data/correlation_heatmap.png")
plt.show()

print("Feature analysis completed!")