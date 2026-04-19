import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. LOAD DATA
df = sns.load_dataset('tips')

# 2. CLEANING & PREPROCESSING
# Check for nulls
print("Null values check:\n", df.isnull().sum())

# Outlier Treatment (IQR Method) for 'total_bill'
Q1 = df['total_bill'].quantile(0.25)
Q3 = df['total_bill'].quantile(0.75)
IQR = Q3 - Q1
df_clean = df[~((df['total_bill'] < (Q1 - 1.5 * IQR)) | (df['total_bill'] > (Q3 + 1.5 * IQR)))]

print(f"Original rows: {len(df)}, Rows after IQR cleaning: {len(df_clean)}")

# 3. PREPARING FEATURES
# Simple Regression = 1 Independent Variable (X) and 1 Dependent (y)
X = df_clean[['total_bill']] # Features must be a 2D array/DataFrame
y = df_clean['tip']          # Target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. MODELING
model = LinearRegression()
model.fit(X_train, y_train)

# 5. PREDICTION
y_pred = model.predict(X_test)

# 6. VISUALIZATION (The "Portion" Requirement)
plt.figure(figsize=(10, 6))

# Scatter plot of actual values
plt.scatter(X_test, y_test, color='gray', label='Actual Data', alpha=0.6)

# Regression line
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Regression Line')

plt.title('Simple Linear Regression: Total Bill vs Tip')
plt.xlabel('Total Bill ($)')
plt.ylabel('Tip ($)')
plt.legend()
plt.show()

# 7. EVALUATION METRICS (What teachers look for in Regression)
print("\n--- Model Evaluation ---")
print(f"R-Squared Score: {r2_score(y_test, y_pred):.4f}")
print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred):.4f}")
print(f"Coefficient (Slope): {model.coef_[0]:.4f}")
print(f"Intercept: {model.intercept_:.4f}")