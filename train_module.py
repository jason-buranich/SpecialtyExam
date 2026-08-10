import time
import torch
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def extract_numpy_from_loader(loader):
    """Utility to extract flattened X and y arrays from a PyTorch DataLoader for Scikit-Learn."""
    X_list, y_list = [], []
    for X_batch, y_batch in loader:
        X_list.append(X_batch.numpy())
        y_list.append(y_batch.numpy())
        
    X_arr = np.vstack(X_list)
    y_arr = np.vstack(y_list)
    
    # Flatten lookback window for Random Forest
    X_arr_flat = X_arr.reshape(X_arr.shape[0], -1) 
    return X_arr_flat, y_arr

def evaluate_random_forest_baseline(train_loader, test_loader, scaler, input_features):
    """
    Trains a Random Forest on the flattened training data, predicts the full multi-step 
    horizon on the test set, and un-scales the output back to actual kilowatts (kW).
    Returns the predictions and the raw inference time.
    """
    X_train, y_train = extract_numpy_from_loader(train_loader)
    X_test, y_test = extract_numpy_from_loader(test_loader)
    
    print("   Training Random Forest...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    
    print("   Generating RF Predictions...")
    inf_start = time.time()
    rf_preds_scaled = rf_model.predict(X_test)
    rf_inference_time = time.time() - inf_start
    
    rf_predictions_full_kw = np.zeros_like(rf_preds_scaled)
    for i in range(rf_preds_scaled.shape[1]):
        dummy_preds = np.zeros((len(rf_preds_scaled), input_features))
        dummy_preds[:, 0] = rf_preds_scaled[:, i]
        rf_predictions_full_kw[:, i] = scaler.inverse_transform(dummy_preds)[:, 0]
        
    return rf_predictions_full_kw, rf_inference_time

def train_model(model, train_loader, valid_loader, epochs=30, patience=10, save_path='best_model.pth', is_single_step=False):
    """
    Standard PyTorch training loop adapted to handle dynamic architectures and sequence limits.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    best_loss = float('inf')
    epochs_no_improve = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            # Sub-slice target if model is designed to only predict t+1
            if is_single_step:
                y_batch = y_batch[:, 0:1]
                
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        model.eval()
        valid_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in valid_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                
                if is_single_step:
                    y_batch = y_batch[:, 0:1]
                    
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                valid_loss += loss.item()
                
        train_loss /= len(train_loader)
        valid_loss /= len(valid_loader)
        
        print(f"   Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.5f}, Valid Loss: {valid_loss:.5f}")
        
        if valid_loss < best_loss:
            best_loss = valid_loss
            torch.save(model.state_dict(), save_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve == patience:
                print("   Early stopping triggered.")
                break