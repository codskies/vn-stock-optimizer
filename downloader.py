import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import os

TICKERS = ['FPT.VN', 'VNM.VN', 'VIC.VN', 'VCB.VN', 'HPG.VN', 'TCB.VN', 'MSN.VN', 'VHM.VN']

END_DATE = datetime.today()
START_DATE = END_DATE - timedelta(days=3 * 365)

print(f"Downloading data from {START_DATE.date()} to {END_DATE.date()} ...")

raw = yf.download(
    tickers=TICKERS,
    start=START_DATE.strftime('%Y-%m-%d'),
    end=END_DATE.strftime('%Y-%m-%d'),
    auto_adjust=True,
    progress=True,
)

# Extract Close prices (auto_adjust=True makes Close == Adjusted Close)
prices = raw['Close'].copy()
prices.columns = [col if isinstance(col, str) else col for col in prices.columns]

print(f"\nRaw shape: {prices.shape}")
print(f"Missing values before cleaning:\n{prices.isnull().sum()}")

# Forward-fill then back-fill to handle market holidays / missing days
prices = prices.ffill().bfill()

# Drop any remaining all-NaN rows (e.g. weekends already excluded by yfinance)
prices = prices.dropna(how='all')

print(f"\nClean shape: {prices.shape}")
print(f"Missing values after cleaning:\n{prices.isnull().sum()}")

os.makedirs('data', exist_ok=True)
out_path = os.path.join('data', 'vn30_prices.csv')
prices.to_csv(out_path)

print(f"\nSaved to {out_path}")
print(prices.tail())
