import pandas as pd
import numpy as np
import torch
import meteostat as ms
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

def load_and_assemble_data(filepath="15minute_data_austin.csv"):
    df = pd.read_csv(filepath, parse_dates=['local_15min'])
    df['local_15min'] = pd.to_datetime(df['local_15min'], utc=True)
    
    if 'solar' in df.columns:
        df['solar'] = df['solar'].fillna(0)
    
    vpp_df = df.groupby('local_15min')['grid'].sum().reset_index()
    vpp_df.set_index('local_15min', inplace=True)
    
    try:
        start = vpp_df.index.min().replace(tzinfo=None)
        end = vpp_df.index.max().replace(tzinfo=None)
        
        austin_point = ms.Point(30.2672, -97.7431)
        nearby_stations = ms.stations.nearby(austin_point, limit=5)
        weather_data = None
        
        for station_id in nearby_stations.index:
            weather_query = ms.hourly(station_id, start, end)
            temp_data = weather_query.fetch()
            
            if temp_data is not None and not temp_data.empty:
                weather_data = temp_data
                break 
                
        if weather_data is not None and not weather_data.empty:
            if isinstance(weather_data.index, pd.MultiIndex):
                weather_data = weather_data.reset_index().set_index('time')
            
            weather = weather_data[['temp', 'rhum']] 
            weather_15m = weather.resample('15min').ffill()
            weather_15m.index = weather_15m.index.tz_localize('UTC')
            
            final_df = vpp_df.join(weather_15m, how='inner')
            return final_df.dropna()
        else:
            raise ValueError("All stations returned empty.")
            
    except Exception as e:
        print(f"Weather API failed ({e}). Bypassing weather.")
        return vpp_df.dropna()

def seasonal_block_split(df):
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True)
        
    test_months = [8, 12]
    valid_months = [4, 10]
    train_months = [1, 2, 3, 5, 6, 7, 9, 11]
    
    train_df = df[df.index.month.isin(train_months)].copy()
    valid_df = df[df.index.month.isin(valid_months)].copy()
    test_df = df[df.index.month.isin(test_months)].copy()
    
    train_df.sort_index(inplace=True)
    valid_df.sort_index(inplace=True)
    test_df.sort_index(inplace=True)
    return train_df, valid_df, test_df

def prepare_data(train_df, valid_df, test_df, lookback=96):
    for dataset in [train_df, valid_df, test_df]:
        dataset['hour_sin'] = np.sin(2 * np.pi * dataset.index.hour / 24)
        dataset['hour_cos'] = np.cos(2 * np.pi * dataset.index.hour / 24)
        dataset['day_sin'] = np.sin(2 * np.pi * dataset.index.dayofweek / 7)
        dataset['day_cos'] = np.cos(2 * np.pi * dataset.index.dayofweek / 7)

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_df)
    valid_scaled = scaler.transform(valid_df)
    test_scaled  = scaler.transform(test_df)

    def create_sequences(data, seq_length):
        xs, ys = [], []
        for i in range(len(data) - seq_length - 8): #[cite: 2]
            xs.append(data[i:(i + seq_length)])
            
            # Slice next 8 timesteps for feature 0 (grid load)
            future_targets = data[i + seq_length : i + seq_length + 8, 0]
            ys.append(future_targets) 
        return np.array(xs), np.array(ys)

    X_train, y_train = create_sequences(train_scaled, lookback)
    X_valid, y_valid = create_sequences(valid_scaled, lookback)
    X_test, y_test   = create_sequences(test_scaled, lookback)

    batch_size = 32
    train_loader = DataLoader(TensorDataset(torch.Tensor(X_train), torch.Tensor(y_train)), batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(TensorDataset(torch.Tensor(X_valid), torch.Tensor(y_valid)), batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(TensorDataset(torch.Tensor(X_test), torch.Tensor(y_test)), batch_size=batch_size, shuffle=False)

    return train_loader, valid_loader, test_loader, scaler