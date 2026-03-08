import pandas as pd
import matplotlib.pyplot as plt

# Load and display data
def explore_stock_data(filename):
    """Load and display basic info about stock data"""
    data = pd.read_csv(f'../data/raw/{filename}.csv')
    
    print(f"\n{'='*50}")
    print(f"Stock: {filename}")
    print(f"{'='*50}")
    print(f"Total records: {len(data)}")
    print(f"\nFirst 5 rows:")
    print(data.head())
    print(f"\nBasic statistics:")
    print(data.describe())
    
    # Plot closing price
    data['Date'] = pd.to_datetime(data['Date'])
    plt.figure(figsize=(12, 6))
    plt.plot(data['Date'], data['Close'], label='Close Price')
    plt.title(f'{filename} Stock Price (Last 1 Year)')
    plt.xlabel('Date')
    plt.ylabel('Price (₹)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'../data/processed/{filename}_chart.png')
    print(f"\n✓ Chart saved to data/processed/{filename}_chart.png")

if __name__ == "__main__":
    stocks = ['RELIANCE', 'TCS', 'INFY', 'WIPRO']
    for stock in stocks:
        explore_stock_data(stock)