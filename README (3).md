# Stock Price Predictor

A beginner-friendly stock price prediction app built with Python, Streamlit, yfinance, and Scikit-learn Linear Regression.

## Features

- Downloads historical stock prices using Yahoo Finance data via `yfinance`
- Lets the user enter a stock ticker and choose a historical period
- Trains a Linear Regression model on historical closing prices
- Evaluates the model on a held-out portion of the historical data using MAE and RMSE
- Forecasts a user-selected number of future trading days
- Displays a historical/forecast chart and a forecast table
- Allows forecast data to be downloaded as a CSV file

## Project files

```text
stock-price-predictor/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Run locally

1. Install Python 3.9 or newer.
2. Download or clone this repository.
3. Open a terminal in the project folder.
4. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal.

## Deploy online

GitHub stores the project source code, but GitHub Pages does not run Python/Streamlit applications.

To publish this app:
1. Create a GitHub repository and upload all project files.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Choose **Create app** and connect your GitHub account.
4. Select this repository, branch, and `app.py` as the main file.
5. Deploy the app.

## Example ticker symbols

- `AAPL` — Apple
- `MSFT` — Microsoft
- `GOOGL` — Alphabet
- `TCS.NS` — Tata Consultancy Services (NSE)
- `RELIANCE.NS` — Reliance Industries (NSE)

## Model note

This project uses a simple Linear Regression model with the trading-day index as its input feature. Financial prices are affected by many factors that this basic model does not capture. The forecast is intended for learning and demonstration, not investment decisions.

Market data availability and accuracy depend on the external Yahoo Finance data source.
