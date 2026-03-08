import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import math

# Load model and make predictions
def get_model_metrics(filename):
    """Get metrics for a stock model"""
    try:
        # Load model
        model = load_model(f'data/processed/{filename}_model.keras')
        
        # Load data
        X = np.load(f'data/processed/{filename}_X.npy')
        y = np.load(f'data/processed/{filename}_y.npy')
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        
        # Make predictions
        y_pred = model.predict(X_test, verbose=0).flatten()
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        rmse = math.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        return {
            'y_test': y_test,
            'y_pred': y_pred,
            'mae': mae,
            'rmse': rmse,
            'r2': r2
        }
    except Exception as e:
        print(f"Error loading {filename}: {e}")
        return None

# Create comprehensive dashboard
def create_dashboard():
    """Create multi-panel dashboard for all stocks"""
    stocks = ['RELIANCE', 'TCS', 'INFY', 'WIPRO']
    models_data = {}
    
    print("Loading all models...")
    for stock in stocks:
        data = get_model_metrics(stock)
        if data:
            models_data[stock] = data
            print(f"✓ {stock} loaded")
    
    if not models_data:
        print("✗ No models loaded")
        return
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. Predictions for each stock (2x2)
    for idx, stock in enumerate(stocks):
        ax = fig.add_subplot(gs[0, idx])
        data = models_data[stock]
        ax.plot(data['y_test'], label='Actual', linewidth=2)
        ax.plot(data['y_pred'], label='Predicted', linewidth=2, alpha=0.7)
        ax.set_title(f'{stock} - Predictions vs Actual', fontweight='bold')
        ax.set_xlabel('Time Steps')
        ax.set_ylabel('Normalized Price')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # 2. Model Performance Comparison (metrics)
    ax_metrics = fig.add_subplot(gs[1, :2])
    stocks_list = list(models_data.keys())
    mae_values = [models_data[s]['mae'] for s in stocks_list]
    rmse_values = [models_data[s]['rmse'] for s in stocks_list]
    r2_values = [models_data[s]['r2'] for s in stocks_list]
    
    x = np.arange(len(stocks_list))
    width = 0.25
    
    ax_metrics.bar(x - width, mae_values, width, label='MAE', alpha=0.8)
    ax_metrics.bar(x, rmse_values, width, label='RMSE', alpha=0.8)
    ax_metrics.bar(x + width, r2_values, width, label='R² Score', alpha=0.8)
    
    ax_metrics.set_xlabel('Stock', fontweight='bold')
    ax_metrics.set_ylabel('Error / Score', fontweight='bold')
    ax_metrics.set_title('Model Performance Comparison', fontweight='bold')
    ax_metrics.set_xticks(x)
    ax_metrics.set_xticklabels(stocks_list)
    ax_metrics.legend()
    ax_metrics.grid(True, alpha=0.3, axis='y')
    
    # 3. R² Score comparison
    ax_r2 = fig.add_subplot(gs[1, 2:])
    colors = ['green' if r2 > 0.7 else 'orange' if r2 > 0.5 else 'red' for r2 in r2_values]
    ax_r2.barh(stocks_list, r2_values, color=colors, alpha=0.7)
    ax_r2.set_xlabel('R² Score', fontweight='bold')
    ax_r2.set_title('Model Accuracy (R² Score)', fontweight='bold')
    ax_r2.axvline(x=0.7, color='green', linestyle='--', alpha=0.5, label='Good (0.7)')
    ax_r2.axvline(x=0.5, color='orange', linestyle='--', alpha=0.5, label='Fair (0.5)')
    ax_r2.legend(fontsize=8)
    ax_r2.set_xlim([0, 1])
    ax_r2.grid(True, alpha=0.3, axis='x')
    
    # 4. Residuals for each stock
    for idx, stock in enumerate(stocks):
        ax = fig.add_subplot(gs[2, idx])
        data = models_data[stock]
        residuals = data['y_test'] - data['y_pred']
        ax.plot(residuals, color='red', alpha=0.7, linewidth=1)
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax.fill_between(range(len(residuals)), residuals, 0, alpha=0.3, color='red')
        ax.set_title(f'{stock} - Residuals', fontweight='bold')
        ax.set_xlabel('Time Steps')
        ax.set_ylabel('Error')
        ax.grid(True, alpha=0.3)
    
    # Add overall title
    fig.suptitle('NSE Stock Price Prediction - Dashboard', fontsize=16, fontweight='bold', y=0.995)
    
    # Save dashboard
    plt.savefig('data/processed/DASHBOARD.png', dpi=150, bbox_inches='tight')
    print("\n✓ Dashboard saved to data/processed/DASHBOARD.png")
    
    # Print summary table
    print(f"\n{'='*70}")
    print(f"{'STOCK':<12} {'MAE':<12} {'RMSE':<12} {'R² Score':<12}")
    print(f"{'='*70}")
    for stock in stocks_list:
        data = models_data[stock]
        print(f"{stock:<12} {data['mae']:<12.6f} {data['rmse']:<12.6f} {data['r2']:<12.4f}")
    print(f"{'='*70}")
    
    plt.show()

# Main execution
if __name__ == "__main__":
    print("Creating comprehensive dashboard...\n")
    create_dashboard()
    print("\n✓ Dashboard creation complete!")