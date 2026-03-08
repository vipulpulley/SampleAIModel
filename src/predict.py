import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import math

# Load trained model
def load_trained_model(filename):
    """Load saved LSTM model"""
    model = load_model(f'data/processed/{filename}_model.keras')
    return model

# Load test data
def load_test_data(filename):
    """Load preprocessed test data"""
    X = np.load(f'data/processed/{filename}_X.npy')
    y = np.load(f'data/processed/{filename}_y.npy')
    
    # Split same way as training
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    
    return X_test, y_test

# Make predictions
def make_predictions(filename):
    """Make predictions on test data"""
    print(f"\n{'='*50}")
    print(f"Making Predictions: {filename}")
    print(f"{'='*50}")
    
    # Load model and data
    model = load_trained_model(filename)
    X_test, y_test = load_test_data(filename)
    
    print(f"✓ Model loaded")
    print(f"✓ Test data loaded: {len(X_test)} samples")
    
    # Make predictions
    y_pred = model.predict(X_test, verbose=0)
    y_pred = y_pred.flatten()
    
    print(f"✓ Predictions made: {len(y_pred)} predictions")
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = math.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n📊 Model Performance Metrics:")
    print(f"  MAE (Mean Absolute Error):  {mae:.6f}")
    print(f"  RMSE (Root Mean Squared):   {rmse:.6f}")
    print(f"  R² Score:                   {r2:.4f}")
    
    # Plot predictions vs actual
    plt.figure(figsize=(14, 6))
    plt.plot(y_test, label='Actual Price', linewidth=2)
    plt.plot(y_pred, label='Predicted Price', linewidth=2, alpha=0.7)
    plt.title(f'{filename} - Stock Price Prediction vs Actual')
    plt.xlabel('Time Steps')
    plt.ylabel('Normalized Price')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'data/processed/{filename}_predictions.png', dpi=100)
    print(f"\n✓ Chart saved to data/processed/{filename}_predictions.png")
    
    # Plot residuals (errors)
    residuals = y_test - y_pred
    plt.figure(figsize=(14, 6))
    plt.plot(residuals, label='Prediction Error', color='red', alpha=0.7)
    plt.axhline(y=0, color='black', linestyle='--', linewidth=1)
    plt.title(f'{filename} - Prediction Errors (Residuals)')
    plt.xlabel('Time Steps')
    plt.ylabel('Error (Actual - Predicted)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'data/processed/{filename}_residuals.png', dpi=100)
    print(f"✓ Chart saved to data/processed/{filename}_residuals.png")
    
    return y_test, y_pred, mae, rmse, r2

# Predict next day
def predict_next_day(filename):
    """Predict next day's stock price"""
    print(f"\n{'='*50}")
    print(f"Predicting Next Day: {filename}")
    print(f"{'='*50}")
    
    model = load_trained_model(filename)
    X = np.load(f'data/processed/{filename}_X.npy')
    
    # Use last sequence to predict next day
    last_sequence = X[-1:, :, :]
    next_price = model.predict(last_sequence, verbose=0)[0][0]
    
    print(f"✓ Next day predicted normalized price: {next_price:.6f}")
    print(f"  (Note: This is normalized 0-1. Denormalize with actual scaler for real price)")
    
    return next_price

# Main execution
if __name__ == "__main__":
    stocks = ['RELIANCE', 'TCS', 'INFY', 'WIPRO']
    results = {}
    
    for stock in stocks:
        try:
            y_test, y_pred, mae, rmse, r2 = make_predictions(stock)
            next_price = predict_next_day(stock)
            results[stock] = {'MAE': mae, 'RMSE': rmse, 'R2': r2}
        except Exception as e:
            print(f"✗ Error processing {stock}: {e}")
            import traceback
            traceback.print_exc()
    
    # Summary
    print(f"\n{'='*50}")
    print(f"SUMMARY - All Models")
    print(f"{'='*50}")
    for stock, metrics in results.items():
        print(f"\n{stock}:")
        print(f"  MAE:  {metrics['MAE']:.6f}")
        print(f"  RMSE: {metrics['RMSE']:.6f}")
        print(f"  R²:   {metrics['R2']:.4f}")