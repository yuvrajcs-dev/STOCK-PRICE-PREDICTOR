# Movie Recommendation System

A machine learning-based movie recommendation system with an interactive web interface. Uses collaborative filtering and content-based filtering techniques to suggest movies based on user ratings and genres.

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
- Rate movies
- Select your favorite genres
- Get personalized movie recommendations
- View recommendations using two methods: Collaborative Filtering and Content-Based Filtering

### Option 2: Command Line

Run the script directly:

```
python main.py
```

This will generate sample recommendations using both filtering techniques.

## Features

- **Collaborative Filtering**: Recommends movies based on similar user preferences
- **Content-Based Filtering**: Recommends movies based on genre similarity
- **Streamlit Web Interface**: User-friendly dashboard for movie recommendations
- **Rating System**: Rate movies and get personalized recommendations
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