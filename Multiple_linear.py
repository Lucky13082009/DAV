import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. LOAD DATA
df = sns.load_dataset('mpg')

# 2. DATA CLEANING
# The 'mpg' dataset often has nulls in 'horsepower'
print("Missing values before cleaning:\n", df.isnull().sum())
df = df.dropna() # Simplest way to handle nulls in an exam

# 3. OUTLIER TREATMENT (IQR Method)
# Cleaning 'weight' and 'horsepower'
for col in ['weight', 'horsepower']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df = df[~((df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR)))]

print(f"Cleaned dataset size: {df.shape}")

# 4. EDA VISUALIZATION (Showing feature relationships)
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='YlGnBu')
plt.title("Correlation of Car Features")
plt.show()

# 5. PREPARING MULTIPLE FEATURES
# We select features with high correlation to 'mpg'
X = df[['horsepower', 'weight', 'acceleration']] 
y = df['mpg']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. MODELING
model = LinearRegression()
model.fit(X_train, y_train)

# 7. PREDICTION & EVALUATION
y_pred = model.predict(X_test)

print("\n--- Multiple Regression Results ---")
print(f"R-Squared Score: {r2_score(y_test, y_pred):.4f}")
print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred):.4f}")

# 8. SHOWING COEFFICIENTS (Teachers love this part)
coeff_df = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print("\nFeature Impact:")
print(coeff_df)
# Intercept
print(f"\nIntercept: {model.intercept_:.4f}")