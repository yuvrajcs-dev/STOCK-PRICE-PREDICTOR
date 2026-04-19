import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Set page config
st.set_page_config(page_title="Stock Price Predictor", layout="wide")

# Company name to ticker mapping
COMPANY_TICKER_MAP = {
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "Google": "GOOGL",
    "Alphabet": "GOOGL",
    "Amazon": "AMZN",
    "Tesla": "TSLA",
    "Meta": "META",
    "Facebook": "META",
    "Nvidia": "NVDA",
    "Intel": "INTC",
    "AMD": "AMD",
    "JP Morgan": "JPM",
    "Bank of America": "BAC",
    "Walmart": "WMT",
    "Procter & Gamble": "PG",
    "Johnson & Johnson": "JNJ",
    "Coca Cola": "KO",
    "PepsiCo": "PEP",
    "Disney": "DIS",
    "Netflix": "NFLX",
    "IBM": "IBM",
    "Cisco": "CSCO",
    "Oracle": "ORCL",
    "Adobe": "ADBE",
    "Salesforce": "CRM",
    "Zoom": "ZM",
    "Airbnb": "ABNB",
    "Uber": "UBER",
    "PayPal": "PYPL",
    "Square": "SQ",
    "Shopify": "SHOP",
    "Twitter": "X",
    "LinkedIn": "MSFT",
    "Spotify": "SPOT",
    "Snapchat": "SNAP",
    "Pinterest": "PINS",
    "Stripe": "STRIPE",
    "Figma": "FIGMA",
    "Canva": "CNVA",
}

# Title
st.title("📈 Stock Price Predictor")
st.markdown("Predict stock prices using Machine Learning")

# Sidebar for inputs
st.sidebar.header("Configuration")

# Company/Ticker input - now accepts both
company_input = st.sidebar.selectbox(
    "Select Company (or enter ticker:",
    ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "META", "NVDA"] + list(COMPANY_TICKER_MAP.keys())
)

# Convert company name to ticker if needed
if company_input in COMPANY_TICKER_MAP:
    ticker = COMPANY_TICKER_MAP[company_input]
    display_name = company_input
else:
    ticker = company_input.upper()
    display_name = company_input.upper()

# Date range
col1, col2 = st.sidebar.columns(2)
with col1:
    start_date = st.date_input("Start Date", value=datetime(2020, 1, 1))
with col2:
    end_date = st.date_input("End Date", value=datetime(2023, 1, 1))

# Test size slider
test_size = st.sidebar.slider("Test Size (%)", 10, 50, 20) / 100

# Predict button
predict_button = st.sidebar.button("🚀 Generate Prediction", use_container_width=True)

# Function definitions
def fetch_stock_data(ticker, start_date, end_date):
    """Fetch stock data from yfinance"""
    try:
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if data is None or len(data) == 0:
            return None
        # Check if we got valid data
        if isinstance(data, pd.DataFrame) and len(data) > 0:
            return data
        else:
            st.error(f"No data found for ticker: {ticker}")
            return None
    except Exception as e:
        st.error(f"Error fetching data for {ticker}: {str(e)}")
        return None

def preprocess_data(data):
    """Preprocess the stock data"""
    data = data[['Close']].copy()
    data['Date'] = data.index
    data['Date'] = pd.to_datetime(data['Date'])
    data['Date'] = data['Date'].map(pd.Timestamp.toordinal)
    data.dropna(inplace=True)
    return data

def train_model(X_train, y_train):
    """Train linear regression model"""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def predict(model, X_test):
    """Make predictions"""
    predictions = model.predict(X_test)
    return predictions

# Main app logic
if predict_button:
    with st.spinner(f"Fetching data for {display_name}..."):
        data = fetch_stock_data(ticker, start_date, end_date)
    
    if data is not None and len(data) > 0:
        st.success(f"✅ Data fetched successfully for {display_name} ({len(data)} records)")
        
        # Preprocess data
        with st.spinner("Processing data..."):
            processed_data = preprocess_data(data)
            X = processed_data[['Date']]
            y = processed_data['Close']
        
        # Split data
        with st.spinner("Training model..."):
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            # Train model
            model = train_model(X_train, y_train)
            
            # Make predictions
            predictions = predict(model, X_test)
        
        # Convert to 1D numpy arrays
        y_test_array = np.asarray(y_test).flatten()
        predictions_array = np.asarray(predictions).flatten()
        
        # Calculate metrics
        mse = mean_squared_error(y_test_array, predictions_array)
        mae = mean_absolute_error(y_test_array, predictions_array)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test_array, predictions_array)
        
        # Display metrics
        st.header("📊 Model Performance")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Mean Squared Error", f"{mse:.2f}")
        with col2:
            st.metric("Mean Absolute Error", f"{mae:.2f}")
        with col3:
            st.metric("RMSE", f"{rmse:.2f}")
        with col4:
            st.metric("R² Score", f"{r2:.4f}")
        
        # Create prediction chart
        st.header(f"📈 {display_name} - Actual vs Predicted Prices")
        
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(range(len(y_test_array)), y_test_array, label='Actual Price', marker='o', linewidth=2)
        ax.plot(range(len(predictions_array)), predictions_array, label='Predicted Price', marker='s', linewidth=2)
        ax.set_xlabel('Test Sample')
        ax.set_ylabel('Price ($)')
        ax.set_title(f'{display_name} ({ticker}) Stock Price Prediction')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        st.pyplot(fig)
        
        # Display prediction table
        st.header("📋 Detailed Predictions")
        
        # Create dataframe with proper arrays
        difference = y_test_array - predictions_array
        error_pct = (difference / y_test_array) * 100
        
        prediction_df = pd.DataFrame({
            'Actual Price': y_test_array,
            'Predicted Price': predictions_array,
            'Difference': difference,
            'Error %': error_pct
        })
        
        st.dataframe(prediction_df, use_container_width=True)
        
        # Model information
        st.header("ℹ️ Model Information")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**Company:** {display_name}")
            st.write(f"**Ticker:** {ticker}")
            st.write(f"**Total Records:** {len(processed_data)}")
            st.write(f"**Training Samples:** {len(X_train)}")
        
        with col2:
            st.write(f"**Test Samples:** {len(X_test)}")
            st.write(f"**Date Range:** {start_date} to {end_date}")
            st.write(f"**Model:** Linear Regression")
            st.write(f"**Model Accuracy:** {r2*100:.2f}%")

else:
    # Welcome message
    st.info("👈 Select a company from the dropdown in the sidebar and click **Generate Prediction** to start!")
    
    st.markdown("""
    ## How to use:
    1. Select a company from the dropdown (or it will show common companies)
    2. Select your date range
    3. Adjust the test size percentage
    4. Click the 'Generate Prediction' button
    
    ## Features:
    - 📊 Easy company selection from dropdown
    - 🌐 Real-time stock data fetching
    - 🤖 Machine learning-based price prediction
    - 📈 Comprehensive model metrics
    - 📉 Interactive visualizations
    
    ## Supported Companies:
    **Technology:** Apple, Microsoft, Google, Amazon, Tesla, Meta, Nvidia, Intel, AMD
    
    **Finance:** JP Morgan, Bank of America
    
    **Consumer:** Walmart, Procter & Gamble, Johnson & Johnson, Coca Cola, PepsiCo
    
    **Entertainment:** Disney, Netflix
    
    **Other Tech:** IBM, Cisco, Oracle, Adobe, Salesforce
    
    ## Quick Tips:
    - Longer date ranges = more data = better predictions
    - Start with at least 2 years of historical data
    - Linear Regression works best with trending data
    """)

