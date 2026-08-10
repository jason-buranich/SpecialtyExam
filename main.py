import time
import tracemalloc
import torch
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Import from modules
from data_module import load_and_assemble_data, seasonal_block_split, prepare_data
from model_module import SingleStepLSTM, DirectMultiStepLSTM, EncoderDecoderLSTM
from train_module import evaluate_random_forest_baseline, train_model
from evaluate_module import generate_comparison_table, plot_results

def run_dl_pipeline(model_class, model_name, train_loader, valid_loader, test_loader, scaler, input_features, horizon, is_single_step=False):
    """Helper function to cleanly profile and evaluate different DL architectures."""
    print(f"\n--- Initializing {model_name} ---")
    
    if is_single_step:
        model = model_class(input_dim=input_features, hidden_dim=128, num_layers=2)
    else:
        model = model_class(input_dim=input_features, hidden_dim=128, num_layers=2, horizon=horizon)
        
    save_path = f"{model_name.replace(' ', '_').lower()}.pth"
    
    train_start = time.time()
    train_model(model, train_loader, valid_loader, save_path=save_path, is_single_step=is_single_step)
    train_time = time.time() - train_start

    print(f"\nEvaluating {model_name} on Test Set...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(save_path, weights_only=True))
    model.eval()
    
    actuals, predictions = [], []
    
    # Calculate PyTorch Model Footprint
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    peak_mem_mb = (param_size + buffer_size) / (1024 ** 2)
    
    # Start inference timer
    infer_start = time.time()
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            
            if is_single_step:
                # Recursive Forecasting Logic
                batch_preds = []
                current_X = X_batch.clone()
                
                for _ in range(horizon):
                    # Forward pass for next step
                    pred = model(current_X) # Shape: (batch_size, 1)
                    batch_preds.append(pred)
                    
                    # Build next timestep array
                    next_step = current_X[:, -1:, :].clone() 
                    
                    # Overwrite target variable with new prediction
                    next_step[:, 0, 0] = pred[:, 0] 
                    
                    # Mathematically advance clock features (last 4 columns)
                    raw_clock = (next_step[:, 0, -4:] * 2) - 1
                    hour_angle = torch.atan2(raw_clock[:, 0], raw_clock[:, 1])
                    day_angle = torch.atan2(raw_clock[:, 2], raw_clock[:, 3])
                    
                    hour_angle += 2 * torch.pi * (0.25 / 24)
                    day_angle += 2 * torch.pi * (0.25 / (24 * 7))
                    
                    next_step[:, 0, -4] = (torch.sin(hour_angle) + 1) / 2
                    next_step[:, 0, -3] = (torch.cos(hour_angle) + 1) / 2
                    next_step[:, 0, -2] = (torch.sin(day_angle) + 1) / 2
                    next_step[:, 0, -1] = (torch.cos(day_angle) + 1) / 2
                    
                    # Slide 96-step window forward by 1
                    current_X = torch.cat((current_X[:, 1:, :], next_step), dim=1)
                    
                # Combine 8 sequential predictions into single array
                preds = torch.cat(batch_preds, dim=1).cpu().numpy()
                predictions.append(preds)
                actuals.append(y_batch.cpu().numpy())
                
            else:
                # Standard multi-step forward pass
                preds = model(X_batch).cpu().numpy()
                predictions.append(preds)
                actuals.append(y_batch.cpu().numpy())
            
    infer_time = time.time() - infer_start
    
    predictions = np.vstack(predictions)
    actuals = np.vstack(actuals)
    
    latency_ms = (infer_time / len(predictions)) * 1000
    
    print(f"[{model_name} Profiling] Train Time: {train_time:.2f} s | Latency: {latency_ms:.4f} ms | Memory: {peak_mem_mb:.4f} MB")
    
    metrics = {
        'train_time': train_time,
        'latency': latency_ms,
        'memory': peak_mem_mb
    }
    return predictions, actuals, metrics

def run_pipeline():
    # Data Prep
    print("Initializing Data Pipeline...")
    df = load_and_assemble_data()
    train_df, valid_df, test_df = seasonal_block_split(df) 
    lookback_window = 96 
    horizon = 8
    train_loader, valid_loader, test_loader, scaler = prepare_data(train_df, valid_df, test_df, lookback_window)
    input_features = train_df.shape[1] 
    
    # Random Forest
    print("\n--- Running Random Forest Baseline ---")
    tracemalloc.start()
    rf_start_time = time.time()
    
    rf_preds_full_kw, rf_inference_time = evaluate_random_forest_baseline(train_loader, test_loader, scaler)
    
    total_rf_time = time.time() - rf_start_time
    rf_train_time = total_rf_time - rf_inference_time 
    _, peak_rf_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    total_rf_samples = sum(len(y) for _, y in test_loader)
    rf_latency_ms = (rf_inference_time / total_rf_samples) * 1000
    peak_rf_mem_mb = peak_rf_mem / (1024**2)
    
    print(f"[RF Profiling] Train Time: {rf_train_time:.2f} s | Latency: {rf_latency_ms:.4f} ms | Memory: {peak_rf_mem_mb:.4f} MB")
    
    rf_metrics = {'train_time': rf_train_time, 'latency': rf_latency_ms, 'memory': peak_rf_mem_mb}
    
    # Deep Learning Architectures
    # Single-Step LSTM
    ss_preds, ss_actuals, ss_metrics = run_dl_pipeline(
        SingleStepLSTM, "Single Step LSTM", train_loader, valid_loader, test_loader, scaler, input_features, horizon, is_single_step=True
    )
    
    # Direct Multi-Step LSTM
    dms_preds, dms_actuals, dms_metrics = run_dl_pipeline(
        DirectMultiStepLSTM, "Direct Multi-Step LSTM", train_loader, valid_loader, test_loader, scaler, input_features, horizon
    )
    
    # Encoder-Decoder LSTM
    ed_preds, ed_actuals, ed_metrics = run_dl_pipeline(
        EncoderDecoderLSTM, "Encoder Decoder LSTM", train_loader, valid_loader, test_loader, scaler, input_features, horizon
    )

    # Un-scale Multi-Output Forecasts and Package Results
    print("\nCompiling Final Results...")
    
    # 1. Update the definition to accept 'num_features'
    def unscale_predictions(preds, actuals, scaler, num_features):
        unscaled_p = np.zeros_like(preds)
        unscaled_a = np.zeros_like(actuals)
        
        for i in range(preds.shape[1]):
            dummy_p = np.zeros((len(preds), num_features)) 
            dummy_a = np.zeros((len(actuals), num_features))
            
            dummy_p[:, 0] = preds[:, i]
            dummy_a[:, 0] = actuals[:, i]
            
            unscaled_p[:, i] = scaler.inverse_transform(dummy_p)[:, 0]
            unscaled_a[:, i] = scaler.inverse_transform(dummy_a)[:, 0]
                
        return unscaled_p, unscaled_a

    # 2. Update the calls to pass 'input_features' as the 4th argument
    ss_unscaled_preds, ss_unscaled_actuals = unscale_predictions(ss_preds, ss_actuals, scaler, input_features)
    dms_unscaled_preds, dms_unscaled_actuals = unscale_predictions(dms_preds, dms_actuals, scaler, input_features)
    ed_unscaled_preds, _ = unscale_predictions(ed_preds, ed_actuals, scaler, input_features)

    # Package everything into dictionary for eval
    model_results_dict = {
        'Random Forest Baseline': {
            'actuals': dms_unscaled_actuals, # Actuals are identical across multi-step models
            'preds': rf_preds_full_kw,
            'metrics': rf_metrics
        },
        'Single-Step LSTM': {
            'actuals': ss_unscaled_actuals,
            'preds': ss_unscaled_preds,
            'metrics': ss_metrics
        },
        'Direct Multi-Step LSTM': {
            'actuals': dms_unscaled_actuals,
            'preds': dms_unscaled_preds,
            'metrics': dms_metrics
        },
        'Encoder-Decoder LSTM': {
            'actuals': dms_unscaled_actuals,
            'preds': ed_unscaled_preds,
            'metrics': ed_metrics
        }
    }

    # Final Eval
    generate_comparison_table(model_results_dict)
    plot_results(test_df, model_results_dict)

if __name__ == "__main__":
    run_pipeline()