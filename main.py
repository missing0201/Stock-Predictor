from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score
from sklearn.base import clone
import pandas as pd
from Extractor import Extractor

# Model and data
model = RandomForestClassifier(n_estimators=200, min_samples_split=50, random_state=1)
extractor = Extractor()
data = extractor.get_data()

predictors = ['Open', 'High', 'Low', 'Close', 'Volume']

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
    pred[pred>=.6]=1
    pred[pred<.6]=0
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
