import pandas as pd
import numpy as np

df = pd.read_csv("titanic.csv")

log = []
log.append(f"Initial shape: {df.shape}")
log.append("\nMissing values before cleaning:\n" + str(df.isnull().sum()))

# Duplicates
dupes = df.duplicated().sum()
log.append(f"\nDuplicate rows found: {dupes}")
df = df.drop_duplicates()

# Cabin: too many missing (~77%), drop column but keep a "HasCabin" flag as useful signal
df["HasCabin"] = df["Cabin"].notnull().astype(int)
df = df.drop(columns=["Cabin"])

# Age: ~20% missing, impute with median grouped by Pclass and Sex (more accurate than a single overall median)
df["Age"] = df.groupby(["Pclass", "Sex"])["Age"].transform(lambda x: x.fillna(x.median()))

# Embarked: only 2 missing, impute with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Fare: check for missing (none expected in this file, but handle defensively)
if df["Fare"].isnull().sum() > 0:
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# Correct data types
df["Survived"] = df["Survived"].astype("category")
df["Pclass"] = df["Pclass"].astype("category")
df["Sex"] = df["Sex"].astype("category")
df["Embarked"] = df["Embarked"].astype("category")

log.append(f"\nShape after cleaning: {df.shape}")
log.append("\nMissing values after cleaning:\n" + str(df.isnull().sum()))
log.append("\nData types after cleaning:\n" + str(df.dtypes))

df.to_csv("titanic_clean.csv", index=False)

with open("cleaning_log.txt", "w") as f:
    f.write("\n".join(log))

print("\n".join(log))
