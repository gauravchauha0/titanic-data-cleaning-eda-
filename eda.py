import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
df = pd.read_csv("titanic_clean.csv")

# 1. Missing values heatmap of ORIGINAL data (to show what was handled)
df_raw = pd.read_csv("titanic.csv")
plt.figure(figsize=(8, 5))
sns.heatmap(df_raw.isnull(), cbar=False, cmap="viridis", yticklabels=False)
plt.title("Missing Values in Raw Titanic Dataset")
plt.tight_layout()
plt.savefig("viz1_missing_values.png", dpi=150)
plt.close()

# 2. Age distribution by survival (histogram)
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="Age", hue="Survived", multiple="stack", bins=30, palette=["#e74c3c", "#2ecc71"])
plt.title("Age Distribution by Survival Status")
plt.xlabel("Age")
plt.ylabel("Passenger Count")
plt.legend(title="Survived", labels=["Survived", "Did not survive"])
plt.tight_layout()
plt.savefig("viz2_age_survival_hist.png", dpi=150)
plt.close()

# 3. Fare by passenger class (box plot)
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Pclass", y="Fare", palette="Set2")
plt.title("Fare Distribution by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Fare")
plt.tight_layout()
plt.savefig("viz3_fare_by_class_box.png", dpi=150)
plt.close()

# 4. Correlation heatmap (numeric features)
plt.figure(figsize=(7, 6))
numeric_df = df[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare", "HasCabin"]]
corr = numeric_df.corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix of Numeric Features")
plt.tight_layout()
plt.savefig("viz4_correlation_heatmap.png", dpi=150)
plt.close()

# Summary stats
summary = df.describe(include="all").to_string()
with open("summary_stats.txt", "w") as f:
    f.write(summary)

# Key insight numbers for the report
survival_by_sex = df.groupby("Sex")["Survived"].mean()
survival_by_class = df.groupby("Pclass")["Survived"].mean()
survival_by_cabin = df.groupby("HasCabin")["Survived"].mean()

insights = f"""
Survival rate by sex:
{survival_by_sex}

Survival rate by passenger class:
{survival_by_class}

Survival rate by cabin known/unknown:
{survival_by_cabin}

Overall survival rate: {df['Survived'].mean():.3f}
Median age: {df['Age'].median()}
Median fare: {df['Fare'].median()}
"""
with open("insights.txt", "w") as f:
    f.write(insights)

print(insights)
print("Visualizations and stats saved.")
