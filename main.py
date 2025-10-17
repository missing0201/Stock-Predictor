from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score
from sklearn.base import clone
import pandas as pd

from Extractor import Extractor
import numpy as np

# Model and data
model = RandomForestClassifier(n_estimators=200, min_samples_split=50, random_state=1)
extractor = Extractor()
data = extractor.get_data()

data['Return_1d'] = data['Close'].pct_change()
data['Log_Return_1d'] = np.log(data['Close'] / data['Close'].shift(1))
data['Return_5d'] = data['Close'].pct_change(5)
data['Return_10d'] = data['Close'].pct_change(10)

# --- Candle shape (price range) features ---
data['High_Low_Range'] = (data['High'] - data['Low']) / data['Close']
data['Open_Close_Diff'] = (data['Close'] - data['Open']) / data['Open']

# Lagged features
for lag in [1, 2, 3, 5]:
    data[f'Return_1d_Lag_{lag}'] = data['Return_1d'].shift(lag)

data = data.dropna()

# --- Rolling statistics (trend + volatility) ---
for horizon in [5, 10, 20, 50, 100]:
    data[f'Close_Ratio_{horizon}'] = data['Close'] / data['Close'].rolling(horizon).mean()
    data[f'Return_Mean_{horizon}'] = data['Return_1d'].rolling(horizon).mean()
    data[f'Volatility_{horizon}'] = data['Return_1d'].rolling(horizon).std()

# --- Volume normalization ---
data['Volume_Ratio_20'] = data['Volume'] / data['Volume'].rolling(20).mean()

data = data.dropna()

predictors = [
    'Return_1d', 'Return_5d', 'Return_10d', 'High_Low_Range', 'Open_Close_Diff',
    'Close_Ratio_5', 'Close_Ratio_10', 'Close_Ratio_20', 'Close_Ratio_50',
    'Return_Mean_5', 'Return_Mean_10', 'Volatility_5', 'Volatility_20',
    'Volume_Ratio_20'
]
# Train/test split
training = data.iloc[:-100]
testing = data.iloc[-100:]

# Initial test
model.fit(training[predictors], training['Increased'])
prediction = model.predict(testing[predictors])
result = pd.Series(prediction, index=testing.index)
print("Initial precision:", precision_score(testing['Increased'], result))

horizons=[2,50,60,250,1000]
new_predictors=[]

for horizon in horizons:
    rolling_averages=data.rolling(horizon).mean()
    ratio_column=f"Close_Ratio_{horizon}"
    data[ratio_column]=data["Close"]/rolling_averages["Close"]
    trend_column=f"Trend_{horizon}"
    data[trend_column] = data['Close'].shift(1).rolling(horizon).sum()
    new_predictors+=[ratio_column,trend_column]

# Define functions
def predict(training, testing, predictors, model):
    model.fit(training[predictors], training['Increased'])
    pred = model.predict_proba(testing[predictors])[:,1]
    pred[pred>=.59]=1
    pred[pred<.59]=0
    pred = pd.Series(pred, index=testing.index, name="Predictions")
    combined = pd.concat([testing["Increased"], pred], axis=1)
    return combined

def backtest(data, model, predictors, start=2500, step=250):
    all_predictions = []
    for i in range(start, data.shape[0], step):
        train = data.iloc[0:i].copy()
        test = data.iloc[i:(i+step)].copy()
        model_clone = clone(model)
        predictions = predict(train, test, predictors, model_clone)
        all_predictions.append(predictions)
    return pd.concat(all_predictions)

# Run backtest
predictions = backtest(data, model, predictors)
print("Backtest precision:", precision_score(predictions["Increased"], predictions["Predictions"]))
