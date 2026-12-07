import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from datetime import date, timedelta

st.set_page_config(page_title="Stock Price Predictor", page_icon="📈", layout="wide")

st.title("📈 Stock Price Predictor")
st.write("Explore historical stock prices and create a simple Linear Regression forecast.")

with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Stock ticker", value="AAPL").strip().upper()
    period = st.selectbox("Historical data period", ["1y", "2y", "5y", "10y"], index=1)
    forecast_days = st.slider("Days to forecast", min_value=7, max_value=90, value=30)

if st.button("Predict stock price", type="primary):
    if not ticker:
        st.error("Please enter a stock ticker symbol.")
        st.stop()

    with st.spinner("Downloading historical market data..."):
        data = yf.download(ticker, period=period, auto_adjust=True, progress=False)

    if data.empty:
        st.error("No data found. Check the ticker symbol and try again.")
        st.stop()

    # Handle both regular and MultiIndex columns returned by yfinance.
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna().astype(float)

    if len(close) < 30:
        st.error("Not enough historical data to train the model. Choose a longer period.")
        st.stop()

    df = pd.DataFrame({"Date": close.index, "Close": close.values})
    df["Day"] = np.arange(len(df))

    # Keep the final 20% for a basic out-of-sample evaluation.
    split = int(len(df) * 0.8)
    train = df.iloc[:split]
    test = df.iloc[split:]

    model = LinearRegression()
    model.fit(train[["Day"]], train["Close"])

    test_predictions = model.predict(test[["Day"]])
    mae = mean_absolute_error(test["Close"], test_predictions)
    rmse = np.sqrt(mean_squared_error(test["Close"], test_predictions))

    # Refit on all available observations before forecasting.
    final_model = LinearRegression()
    final_model.fit(df[["Day"]], df["Close"])

    future_days = np.arange(len(df), len(df) + forecast_days)
    future_prices = final_model.predict(future_days.reshape(-1, 1))
    future_dates = pd.bdate_range(
        start=pd.Timestamp(df["Date"].iloc[-1]) + pd.Timedelta(days=1),
        periods=forecast_days
    )
    forecast = pd.DataFrame({"Date": future_dates, "Predicted Close": future_prices})

    latest_price = float(close.iloc[-1])
    last_prediction = float(future_prices[-1])
    change_pct = ((last_prediction - latest_price) / latest_price) * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Latest close", f"${latest_price:,.2f}")
    col2.metric(f"Predicted ({forecast_days} trading days)", f"${last_prediction:,.2f}", f"{change_pct:+.2f}%")
    col3.metric("Test MAE", f"${mae:,.2f}")
    col4.metric("Test RMSE", f"${rmse:,.2f}")

    st.subheader(f"{ticker} — Historical prices and forecast")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["Date"], df["Close"], label="Historical close")
    ax.plot(forecast["Date"], forecast["Predicted Close"], linestyle="--", label="Linear Regression forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Adjusted close price")
    ax.legend()
    ax.grid(alpha=0.25)
    st.pyplot(fig)

    st.subheader("Forecast values")
    st.dataframe(forecast.set_index("Date").style.format({"Predicted Close": "${:,.2f}"}), use_container_width=True)

    csv = forecast.to_csv(index=False).encode("utf-8")
    st.download_button("Download forecast as CSV", data=csv, file_name=f"{ticker.lower()}_forecast.csv", mime="text/csv")

    st.caption("The model uses trading-day sequence as its only input. It is a learning/demo baseline, not a reliable trading system.")

st.info("Enter a ticker such as AAPL, MSFT, GOOGL, or TCS.NS, then click **Predict stock price**.")
st.warning("Stock forecasts are uncertain. This project is for educational purposes only and is not financial advice.")
