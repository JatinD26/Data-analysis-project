# ============================================================
#  Crime Data Analysis - Maryland Counties (1975 to 2020)
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid", palette="muted")

# ============================================================
# STEP 1 ── LOAD DATA
# ============================================================
df = pd.read_csv("Violent_Crime___Property_Crime_by_County__1975_to_Present.csv")

# Clean column names (VERY IMPORTANT FIX)
df.columns = df.columns.str.strip()

print("=" * 60)
print("CRIME DATA ANALYSIS")
print("=" * 60)
print(f"Dataset Shape : {df.shape}")
print(f"Year Range    : {df['YEAR'].min()} – {df['YEAR'].max()}")
print(f"Counties      : {df['JURISDICTION'].nunique()}")

# ============================================================
# STEP 2 ── DATA CLEANING
# ============================================================
print("\nMissing values:")
print(df.isnull().sum())

# Fill CHANGE columns
pct_change_cols = [c for c in df.columns if 'CHANGE' in c]
df[pct_change_cols] = df[pct_change_cols].fillna(0.0)

# Strip text column
df['JURISDICTION'] = df['JURISDICTION'].astype(str).str.strip()

# Drop duplicates
df.drop_duplicates(inplace=True)

# Reset index
df.reset_index(drop=True, inplace=True)

# Fill remaining NaN safely
df.fillna(0, inplace=True)

print("\nAfter Cleaning:")
print(df.isnull().sum().sum(), "missing values left")

# ============================================================
# HELPER ── yearly aggregates
# ============================================================
yearly = (df.groupby('YEAR')[[
    'VIOLENT CRIME TOTAL',
    'PROPERTY CRIME TOTALS',
    'MURDER',
    'POPULATION'
]].sum().reset_index())

yearly['VIOLENT RATE'] = (yearly['VIOLENT CRIME TOTAL'] / yearly['POPULATION']) * 100000
yearly['PROPERTY RATE'] = (yearly['PROPERTY CRIME TOTALS'] / yearly['POPULATION']) * 100000
yearly['MURDER RATE'] = (yearly['MURDER'] / yearly['POPULATION']) * 100000

# ============================================================
# PLOT 1 ── LINE
# ============================================================
plt.plot(yearly['YEAR'], yearly['VIOLENT RATE'], label='Violent')
plt.plot(yearly['YEAR'], yearly['PROPERTY RATE'], label='Property')
plt.legend()
plt.title("Crime Trend")
plt.xlabel("Year")
plt.ylabel("Rate")
plt.tight_layout()
plt.show()

# ============================================================
# PLOT 2 ── BAR
# ============================================================
county_total = df.groupby('JURISDICTION')['VIOLENT CRIME TOTAL'].sum().sort_values(ascending=False)

county_total.plot(kind='bar')
plt.title("Violent Crime by County")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ============================================================
# PLOT 3 ── HISTOGRAM
# ============================================================
col_v = 'VIOLENT CRIME RATE PER 100,000 PEOPLE'
if col_v in df.columns:
    plt.hist(df[col_v], bins=30)
    plt.title("Distribution of Violent Crime Rate")
    plt.show()

# ============================================================
# PLOT 4 ── SCATTER
# ============================================================
plt.scatter(df['POPULATION'], df['VIOLENT CRIME TOTAL'], alpha=0.5)
plt.xlabel("Population")
plt.ylabel("Violent Crime")
plt.title("Population vs Crime")
plt.show()

# ============================================================
# PLOT 5 ── SCATTER + TREND LINE
# ============================================================
col_p = 'PROPERTY CRIME RATE PER 100,000 PEOPLE'

if col_v in df.columns and col_p in df.columns:
    x = df[col_v]
    y = df[col_p]

    plt.scatter(x, y, alpha=0.5)

    # Safe polyfit
    if len(x) > 1:
        m, b = np.polyfit(x, y, 1)
        plt.plot(x, m*x + b)

    plt.xlabel("Violent Rate")
    plt.ylabel("Property Rate")
    plt.title("Violent vs Property Crime")
    plt.show()

# ============================================================
# PLOT 6 ── HEATMAP
# ============================================================
crime_cols = [
    'MURDER', 'RAPE', 'ROBBERY',
    'AGG. ASSAULT', 'B & E',
    'LARCENY THEFT', 'M/V THEFT'
]

# Keep only existing columns
crime_cols = [c for c in crime_cols if c in df.columns]

if len(crime_cols) > 1:
    corr = df[crime_cols].corr()
    sns.heatmap(corr, annot=True)
    plt.title("Correlation")
    plt.show()

# ============================================================
# PLOT 7 ── BOXPLOT
# ============================================================
if 'MURDER' in df.columns:
    top5 = df.groupby('JURISDICTION')['MURDER'].sum().nlargest(5).index
    df_top5 = df[df['JURISDICTION'].isin(top5)]

    if 'MURDER PER 100,000 PEOPLE' in df.columns:
        sns.boxplot(data=df_top5,
                    x='JURISDICTION',
                    y='MURDER PER 100,000 PEOPLE')
        plt.xticks(rotation=30)
        plt.title("Top 5 Counties Murder Rate")
        plt.show()

# ============================================================
# PLOT 8 ── DECADE BAR
# ============================================================
df['DECADE'] = (df['YEAR'] // 10) * 10

decade = df.groupby('DECADE')[[
    'VIOLENT CRIME TOTAL',
    'PROPERTY CRIME TOTALS'
]].sum()

decade.plot(kind='bar', stacked=True)
plt.title("Crime by Decade")
plt.show()

# ============================================================
# PLOT 9 ── MURDER TREND
# ============================================================
plt.plot(yearly['YEAR'], yearly['MURDER RATE'])
plt.title("Murder Rate Trend")
plt.show()

# ============================================================
# PLOT 10 ── PAIRPLOT
# ============================================================
pair_cols = [
    'MURDER PER 100,000 PEOPLE',
    'ROBBERY PER 100,000 PEOPLE',
    'VIOLENT CRIME RATE PER 100,000 PEOPLE',
    'PROPERTY CRIME RATE PER 100,000 PEOPLE'
]

pair_cols = [c for c in pair_cols if c in df.columns]

if len(pair_cols) >= 2:
    df_pair = df[pair_cols].dropna()

    if len(df_pair) > 0:
        df_pair = df_pair.sample(min(200, len(df_pair)))
        sns.pairplot(df_pair)
        plt.show()

# ============================================================
# SUMMARY
# ============================================================
print("\nSUMMARY STATS")
for col in ['VIOLENT CRIME TOTAL', 'PROPERTY CRIME TOTALS', 'MURDER']:
    if col in df.columns:
        arr = df[col].values
        print(f"\n{col}")
        print("Mean:", np.mean(arr))
        print("Median:", np.median(arr))
        print("std:",np.std(arr))
