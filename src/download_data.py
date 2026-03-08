import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import os

# Create directories if they don't exist
def create_directories():
    """Create required data directories"""
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    print("✓ Directories created/verified")

# Download NSE stock data
def download_nse_data(symbol, days=365):
    """
    Download historical stock data from NSE
    symbol: Stock ticker (e.g., 'RELIANCE.NS')
    days: Number of days of history to download
    """
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    print(f"Downloading {symbol} data from {start_date.date()} to {end_date.date()}...")
    
    try:
        data = yf.download(symbol, start=start_date, end=end_date)
        print(f"✓ Downloaded {len(data)} records")
        return data
    except Exception as e:
        print(f"✗ Error downloading data: {e}")
        return None

# Save data to CSV
def save_data(data, filename):
    """Save downloaded data to CSV file"""
    data.to_csv(f'data/raw/{filename}.csv')
    print(f"✓ Saved to data/raw/{filename}.csv")

# Main execution
if __name__ == "__main__":
    create_directories()
    
    # Download data for popular NSE stocks
    stocks = ['RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'WIPRO.NS']
    
    for stock in stocks:
        data = download_nse_data(stock, days=365)
        if data is not None:
            save_data(data, stock.split('.')[0])