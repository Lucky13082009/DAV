import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# 1. LOAD DATA
df = sns.load_dataset('flights')
print("Initial Data Structure:")
print(df.head())

# 2. DATA CLEANING (The "Datetime" Step)
# We must combine 'year' and 'month' into a single date column
df['date'] = pd.to_datetime(df['year'].astype(str) + '-' + df['month'].astype(str))

# Set the date as the index (Required for Time Series analysis)
df.set_index('date', inplace=True)

# Drop redundant columns
df.drop(['year', 'month'], axis=1, inplace=True)

print("\nData after cleaning (Date as Index):")
print(df.head())

# 3. VISUALIZATION (Plotting the raw series)
plt.figure(figsize=(12, 6))
plt.plot(df['passengers'], color='blue', label='Monthly Passengers')
plt.title('Airline Passengers (1949 - 1960)')
plt.xlabel('Year')
plt.ylabel('Number of Passengers')
plt.grid(True)
plt.legend()
plt.show()

# 4. ROLLING STATISTICS (Cleaning/Smoothing)
# We use a 12-month rolling mean to see the trend more clearly
df['rolling_mean'] = df['passengers'].rolling(window=12).mean()
df['rolling_std'] = df['passengers'].rolling(window=12).std()

plt.figure(figsize=(12, 6))
plt.plot(df['passengers'], color='blue', alpha=0.3, label='Original')
plt.plot(df['rolling_mean'], color='red', label='12-Month Rolling Mean (Trend)')
plt.title('Passenger Trend (Smoothed)')
plt.legend()
plt.show()

# 5. SEASONAL DECOMPOSITION (The "Analytics" Part)
# This breaks the data into Trend, Seasonality, and Noise (Residuals)
# Use 'multiplicative' because the variance increases over time
result = seasonal_decompose(df['passengers'], model='multiplicative', period=12)

# Plotting the decomposition
plt.rcParams.update({'figure.figsize': (10,10)})
result.plot()
plt.show()