import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

def generate_comparison_table(model_results_dict):
    """
    Generates a performance table comparing multiple models 
    across 15-min, 1-hour, and 2-hour horizons.
    """
    print("\n" + "="*110)
    print(" Architecture Performance Comparison (15-min, 1-Hour, 2-Hour)")
    print("="*110)
    
    table_data = []
    horizons = {'15-min': 0, '1-Hour': 3, '2-Hour': 7}
    
    for model_name, data in model_results_dict.items():
        actuals = data['actuals']
        preds = data['preds']
        metrics = data['metrics']
        
        row = {'Architecture': model_name}
        
        for h_label, idx in horizons.items():
            # Models now output 2D arrays
            step_actuals = actuals[:, idx]
            step_preds = preds[:, idx]
            row[f'{h_label} RMSE'] = f"{np.sqrt(mean_squared_error(step_actuals, step_preds)):.2f}"
            row[f'{h_label} MAE'] = f"{mean_absolute_error(step_actuals, step_preds):.2f}"
                
        row['Train Time (s)'] = f"{metrics['train_time']:.2f}"
        row['Latency (ms)'] = f"{metrics['latency']:.4f}"
        row['Memory (MB)'] = f"{metrics['memory']:.2f}"
        
        table_data.append(row)
        
    df_results = pd.DataFrame(table_data)
    print(df_results.to_string(index=False))
    print("="*110 + "\n")
    
    return df_results

def plot_results(test_df, model_results_dict, plot_samples=200):
    """
    Creates a 3-panel subplot comparing actuals vs. predictions for 15-min, 1-hour, and 2-hour horizons.
    """
    fig, axes = plt.subplots(3, 1, figsize=(14, 15), sharex=True)
    horizons = [('15-Minute Horizon', 0), ('1-Hour Horizon', 3), ('2-Hour Horizon', 7)]
    
    first_model_data = list(model_results_dict.values())[0]
    actuals = first_model_data['actuals']
    time_axis = test_df.index[:plot_samples] if hasattr(test_df, 'index') else range(plot_samples)
    colors = ['blue', 'orange', 'green', 'purple', 'red']
    
    for ax, (title, idx) in zip(axes, horizons):
        step_actuals = actuals[:, idx][:plot_samples]
        ax.plot(time_axis, step_actuals, label='Actual Load (kW)', color='black', linewidth=2, linestyle='--')
            
        color_idx = 0
        for model_name, data in model_results_dict.items():
            step_preds = data['preds'][:, idx][:plot_samples]
            ax.plot(time_axis, step_preds, label=model_name, color=colors[color_idx % len(colors)], alpha=0.8)
            color_idx += 1
            
        ax.set_title(f'Virtual Power Plant Load Forecast - {title}')
        ax.set_ylabel('Power Draw (kW)')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
    axes[-1].set_xlabel('Time Steps (Sequential)')
    plt.tight_layout()
    plt.show()