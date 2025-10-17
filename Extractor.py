import yfinance as yf
import pandas as pd

class Extractor:
    def __init__(self):
        self.sp500 = None
        self.result = None

    def get_data(self):
        # Get SP500 and VIX from Yahoo Finance
        self.sp500 = yf.Ticker("^GSPC").history(period="max")

        # Clean SP500
        for col in ["Dividends", "Stock Splits"]:
            if col in self.sp500.columns:
                del self.sp500[col]

        # Add helper columns to SP500
        self.sp500["Tomorrow"] = self.sp500["Close"].shift(-1)
        self.sp500["Increased"] = (self.sp500["Close"] > self.sp500["Tomorrow"]).astype(int)

        return self.sp500.loc["2000-01-01":].copy()