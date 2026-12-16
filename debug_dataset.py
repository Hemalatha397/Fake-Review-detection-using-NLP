import pandas as pd

df = pd.read_csv("reviews.csv", encoding="utf-8-sig")

print("Actual columns:")
for col in df.columns:
    print(repr(col))