import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Function to fetch stock data
def fetch_stock_data(ticker, start_date, end_date):
    data = yf.download(ticker, start=start_date, end=end_date)
    return data

# Function to preprocess data
def preprocess_data(data):
    data = data[['Close']].copy()  # Use closing price
    data['Date'] = data.index
    data['Date'] = pd.to_datetime(data['Date'])
    data['Date'] = data['Date'].map(pd.Timestamp.toordinal)
    data.dropna(inplace=True)
    return data

# Function to train model
def train_model(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

# Function to predict
def predict(model, X_test):
    predictions = model.predict(X_test)
    return predictions

# Main function
def main():
    ticker = 'AAPL'  # Example ticker
    start_date = '2020-01-01'
    end_date = '2023-01-01'

    # Fetch data
    data = fetch_stock_data(ticker, start_date, end_date)
    print("Data fetched successfully")

    # Preprocess
    data = preprocess_data(data)
    X = data[['Date']]
    y = data['Close']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = train_model(X_train, y_train)
    print("Model trained")

    # Predict
    predictions = predict(model, X_test)

    # Evaluate
    mse = mean_squared_error(y_test, predictions)
    print(f"Mean Squared Error: {mse}")

    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(y_test.values, label='Actual')
    plt.plot(predictions, label='Predicted')
    plt.legend()
    plt.savefig('prediction_plot.png')
    print("Plot saved as prediction_plot.png")

if __name__ == "__main__":
    main()