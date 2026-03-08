import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

# Load data
def load_data(filename):
    """Load CSV file"""
    data = pd.read_csv(f'data/raw/{filename}.csv')
    
    # Convert Date column to datetime
    data['Date'] = pd.to_datetime(data['Date'])
    
    # Set Date as index
    data.set_index('Date', inplace=True)
    
    return data

# Create technical indicators
def add_technical_indicators(data):
    """Add useful features for prediction"""
    
    # Moving averages
    data['MA_5'] = data['Close'].rolling(window=5).mean()
    data['MA_10'] = data['Close'].rolling(window=10).mean()
    data['MA_20'] = data['Close'].rolling(window=20).mean()
    
    # Price change percentage
    data['Price_Change'] = data['Close'].pct_change()
    
    # Volume change
    data['Volume_Change'] = data['Volume'].pct_change()
    
    # Daily high-low range (avoid division by zero)
    data['HL_Range'] = (data['High'] - data['Low']) / (data['Close'] + 1e-8)
    
    # Remove rows with NaN values
    data = data.dropna()
    
    # Replace any infinity or very large values with 0
    data = data.replace([np.inf, -np.inf], 0)
    
    return data

# Normalize data (scale to 0-1)
def normalize_data(data):
    """Scale all columns to 0-1 range"""
    scaler = MinMaxScaler(feature_range=(0, 1))
    
    # Select columns to normalize
    columns_to_scale = ['Open', 'High', 'Low', 'Close', 'Volume', 
                        'MA_5', 'MA_10', 'MA_20', 'Price_Change', 
                        'Volume_Change', 'HL_Range']
    
    data[columns_to_scale] = scaler.fit_transform(data[columns_to_scale])
    
    return data, scaler

# Create sequences for ML model
def create_sequences(data, seq_length=60):
    """
    Create training sequences
    seq_length: Number of days to look back (e.g., 60 days)
    """
    X = []  # Input (previous 60 days)
    y = []  # Output (next day price)
    
    close_index = data.columns.get_loc('Close')
    
    for i in range(len(data) - seq_length):
        X.append(data.iloc[i:i+seq_length].values)
        y.append(data.iloc[i+seq_length, close_index])
    
    return np.array(X), np.array(y)

# Main preprocessing pipeline
def preprocess_stock(filename, seq_length=60):
    """Complete preprocessing pipeline"""
    print(f"\n{'='*50}")
    print(f"Processing: {filename}")
    print(f"{'='*50}")
    
    # Load data
    data = load_data(filename)
    print(f"✓ Loaded {len(data)} records")
    
    # Add indicators
    data = add_technical_indicators(data)
    print(f"✓ Added technical indicators")
    
    # Normalize
    data, scaler = normalize_data(data)
    print(f"✓ Data normalized (0-1 scale)")
    
    # Create sequences
    X, y = create_sequences(data, seq_length=seq_length)
    print(f"✓ Created {len(X)} training sequences")
    
    # Save processed data
    np.save(f'data/processed/{filename}_X.npy', X)
    np.save(f'data/processed/{filename}_y.npy', y)
    print(f"✓ Saved to data/processed/{filename}_X.npy and {filename}_y.npy")
    
    return X, y, scaler

# Main execution
if __name__ == "__main__":
    stocks = ['RELIANCE', 'TCS', 'INFY', 'WIPRO']
    
    for stock in stocks:
        try:
            X, y, scaler = preprocess_stock(stock, seq_length=60)
        except Exception as e:
            print(f"✗ Error processing {stock}: {e}")