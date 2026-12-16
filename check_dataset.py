
import pandas as pd
from pathlib import Path

FILE = Path("fake_reviews.csv")

if not FILE.exists():
    raise FileNotFoundError(
        "Place fake_reviews.csv in the project folder."
    )

df = pd.read_csv(FILE)

print("\n========== DATASET INFORMATION ==========")
print("Rows and columns:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head().to_string(index=False))

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nUnique values in each column:")
for column in df.columns:
    print(f"\n{column}:")
    print(df[column].dropna().unique()[:30])

print("\n========== INSPECTION COMPLETE ==========")
