import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. LOAD DATASET
# Iris contains measurements of 3 species of flowers
df = sns.load_dataset('iris')
print("--- Dataset Preview ---")
print(df.head())

# 2. DATA CLEANING
print("\nChecking for Null Values:")
print(df.isnull().sum())

# 3. OUTLIER DETECTION (The IQR Method)
# We will check for outliers in 'sepal_width'
Q1 = df['sepal_width'].quantile(0.25)
Q3 = df['sepal_width'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Capping outliers to keep the data clean
df['sepal_width'] = np.where(df['sepal_width'] > upper_bound, upper_bound,
                    np.where(df['sepal_width'] < lower_bound, lower_bound, df['sepal_width']))
print(f"\nOutliers in Sepal Width handled using IQR range: [{lower_bound}, {upper_bound}]")

# 4. DATA VISUALIZATION
plt.figure(figsize=(15, 10))

# A. Univariate: Histogram with KDE
# Shows the distribution of a single variable
plt.subplot(2, 2, 1)
sns.histplot(df['petal_length'], kde=True, color='green')
plt.title("Distribution of Petal Length")

# B. Categorical: Boxplot
# Excellent for showing spread and median across categories (Species)
plt.subplot(2, 2, 2)
sns.boxplot(x='species', y='sepal_length', data=df)
plt.title("Sepal Length by Species")

# C. Bivariate: Scatter Plot
# Shows the relationship between two variables
plt.subplot(2, 2, 3)
sns.scatterplot(x='sepal_length', y='sepal_width', hue='species', data=df)
plt.title("Sepal Length vs Width")

# D. Multivariate: Heatmap
# Shows correlation between all numerical features
plt.subplot(2, 2, 4)
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Matrix")

plt.tight_layout()
plt.show()

# E. THE SHOWSTOPPER: Pairplot
# This plots every variable against every other variable in one go
print("\nGenerating Pairplot...")
sns.pairplot(df, hue='species', palette='bright')
plt.show()