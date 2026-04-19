# Stock Price Predictor

A machine learning-based stock price prediction application with an interactive web interface.

## Setup

1. Create a virtual environment:
   ```
   python -m venv venv
   ```

2. Activate the virtual environment:
   - On Windows: `.\venv\Scripts\activate`
   - On macOS/Linux: `source venv/bin/activate`

3. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

## Usage

### Option 1: Web Interface (Recommended)

Launch the interactive Streamlit web app:

```bash
streamlit run app.py
```

This will open a local web browser with an interactive interface where you can:
- Input any stock ticker
- Select custom date ranges
- Adjust model parameters
- View predictions and metrics in real-time

### Option 2: Command Line

Run the script directly:

```
python main.py
```

This will fetch historical data for AAPL (Apple Inc.), train a linear regression model, and save predictions.

## Features

- **Streamlit Web Interface**: User-friendly dashboard for stock price predictions
- **Real-time Data Fetching**: Uses yfinance to download current market data
- **Data Preprocessing**: Cleans and prepares data for ML model
- **Linear Regression Model**: Trains model on historical price data
- **Performance Metrics**: Displays MSE, MAE, RMSE, and R² score
- **Interactive Visualizations**: Charts showing actual vs predicted prices
- **Detailed Predictions Table**: View individual predictions and errors

## Supported Stocks

Any valid stock ticker from Yahoo Finance:
- US Stocks: AAPL, MSFT, GOOGL, TSLA, AMZN, etc.
- International: TSM (Taiwan), ASML (Netherlands), SAP (Germany), etc.
- Indices: ^GSPC (S&P 500), ^DJI (Dow Jones), etc.

## Customization

- Change the default `ticker` in the sidebar
- Modify date ranges for different time periods
- Adjust test size percentage
- Experiment with different ML models in the code

## Files

- `app.py`: Streamlit web application
- `main.py`: Command-line script
- `requirements.txt`: Project dependencies
- `.gitignore`: Git ignore rules

## Future Improvements

- Support for multiple ML models (Random Forest, XGBoost, LSTM)
- Technical indicators (Moving Averages, RSI, MACD)
- Cross-validation and hyperparameter tuning
- Model comparison dashboard
- Real-time prediction updates