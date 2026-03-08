import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import os

# Load preprocessed data
def load_preprocessed_data(filename):
    """Load X and y from saved files"""
    X = np.load(f'data/processed/{filename}_X.npy')
    y = np.load(f'data/processed/{filename}_y.npy')
    return X, y

# Build LSTM model
def build_model(input_shape):
    """Create LSTM neural network for stock prediction"""
    model = Sequential([
        LSTM(50, activation='relu', input_shape=input_shape, return_sequences=True),
        Dropout(0.2),
        LSTM(50, activation='relu', return_sequences=False),
        Dropout(0.2),
        Dense(25, activation='relu'),
        Dense(1)  # Output: next day price
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

# Train model
def train_model(filename):
    """Train LSTM model on stock data"""
    print(f"\n{'='*50}")
    print(f"Training Model: {filename}")
    print(f"{'='*50}")
    
    # Load data
    X, y = load_preprocessed_data(filename)
    print(f"✓ Loaded {len(X)} sequences")
    print(f"  Input shape: {X.shape}")
    print(f"  Output shape: {y.shape}")
    
    # Split into train (80%) and test (20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    print(f"✓ Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Build model
    model = build_model((X_train.shape[1], X_train.shape[2]))
    print(f"✓ Model created")
    print(f"  Layers: LSTM(50) -> Dropout -> LSTM(50) -> Dropout -> Dense(25) -> Dense(1)")
    
    # Train model
    print(f"\n→ Starting training...")
    history = model.fit(
        X_train, y_train,
        epochs=30,
        batch_size=16,
        validation_data=(X_test, y_test),
        verbose=1
    )
    
    # Save model
    model.save(f'data/processed/{filename}_model.keras')
    print(f"\n✓ Model saved to data/processed/{filename}_model.keras")
    
    # Evaluate
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"✓ Test Loss (MSE): {test_loss:.6f}")
    print(f"✓ Test MAE: {test_mae:.6f}")
    
    # Plot training history
    plt.figure(figsize=(12, 6))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'{filename} - Model Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'data/processed/{filename}_training_history.png')
    print(f"✓ Chart saved to data/processed/{filename}_training_history.png")
    
    return model, history, X_test, y_test

# Main execution
if __name__ == "__main__":
    stocks = ['RELIANCE', 'TCS', 'INFY', 'WIPRO']
    
    for stock in stocks:
        try:
            model, history, X_test, y_test = train_model(stock)
        except Exception as e:
            print(f"✗ Error training {stock}: {e}")
            import traceback
            traceback.print_exc()