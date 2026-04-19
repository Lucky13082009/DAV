import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# 1. LOAD & CLEAN (Same as Exp 4)
df = sns.load_dataset('flights')
df['date'] = pd.to_datetime(df['year'].astype(str) + '-' + df['month'].astype(str))
df.set_index('date', inplace=True)
series = df['passengers']

# 2. SPLIT DATA (Train on old data, Test on recent data)
# We take data until 1958 for training, and 1959-1960 for testing
train = series[:'1958']
test = series['1959':]

# 3. BUILD ARIMA MODEL
# Order (p,d,q) -> (5,1,0) is a safe default for this dataset
model = ARIMA(train, order=(5, 1, 0)) 
model_fit = model.fit()

# 4. FORECAST
forecast = model_fit.forecast(steps=len(test))

# 5. VISUALIZATION
plt.figure(figsize=(10, 6))
plt.plot(train, label='Training Data')
plt.plot(test, label='Actual Passengers (Test)')
plt.plot(test.index, forecast, label='ARIMA Forecast', color='red', linestyle='--')
plt.title('ARIMA: Flight Passenger Forecasting')
plt.legend()
plt.show()

# 6. EVALUATION
error = mean_squared_error(test, forecast)
print(f"Test MSE: {error:.3f}")
print(model_fit.summary()) # Teachers love the summary table!