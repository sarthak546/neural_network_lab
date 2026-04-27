# ============================================================
# EXPERIMENT 2: Pandas
# ============================================================
import pandas as pd
import numpy as np

print("=" * 55)
print("        EXPERIMENT 2: Pandas Basics")
print("=" * 55)

# Create DataFrame
data = {
    'Name':   ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
    'Age':    [23, 25, 22, 28, 24],
    'Score':  [85, 90, 78, 92, 88],
    'Grade':  ['B', 'A', 'C', 'A', 'B']
}
df = pd.DataFrame(data)

print("\n[1] DataFrame:")
print(df.to_string(index=False))

print("\n[2] Shape:", df.shape)
print("    Columns:", list(df.columns))
print("    Data Types:\n", df.dtypes)

# Descriptive statistics
print("\n[3] Descriptive Statistics:")
print(df.describe().round(2))

# Filtering
print("\n[4] Students with Score > 85:")
print(df[df['Score'] > 85].to_string(index=False))

# Adding a new column
df['Pass'] = df['Score'].apply(lambda x: 'Yes' if x >= 80 else 'No')
print("\n[5] After Adding 'Pass' Column:")
print(df.to_string(index=False))

# GroupBy
print("\n[6] Average Score by Grade:")
print(df.groupby('Grade')['Score'].mean().reset_index().to_string(index=False))

# Sorting
print("\n[7] Sorted by Score (Descending):")
print(df.sort_values('Score', ascending=False).to_string(index=False))

# Handling missing data
df_missing = df.copy()
df_missing.loc[1, 'Score'] = np.nan
df_missing.loc[3, 'Age'] = np.nan
print("\n[8] DataFrame with Missing Values:")
print(df_missing.to_string(index=False))
print("   Missing counts:\n", df_missing.isnull().sum())
df_missing['Score'].fillna(df_missing['Score'].mean(), inplace=True)
print("   After filling NaN in Score with mean:")
print(df_missing[['Name', 'Score']].to_string(index=False))

print("\n✔ Experiment 2 Complete.\n")
