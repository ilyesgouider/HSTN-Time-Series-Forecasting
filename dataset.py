import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

# ============================================================
# CUSTOM TIME SERIES DATASET
# ============================================================
class TimeSeriesDataset(Dataset):
    def __init__(self, data, input_len, output_len):
        self.data = data
        self.input_len = input_len
        self.output_len = output_len

    def __len__(self):
        return len(self.data) - self.input_len - self.output_len

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.input_len]
        y = self.data[
            idx + self.input_len : idx + self.input_len + self.output_len
        ]
        return x, y

# ============================================================
# DATA LOADING AND PREPROCESSING WRAPPER
# ============================================================
def get_dataloaders(dataset_name, input_len, output_len, batch_size):
    # --- DATASET LOADING ---
    if dataset_name == "ETTm1":
        try:
            df = pd.read_csv("datasets/ETTm1.csv")
            data = df["OT"].values.reshape(-1, 1)
        except FileNotFoundError:
            data = np.random.randn(1000, 1)

    elif dataset_name == "ETTm2":
        df = pd.read_csv("datasets/ETTm2.csv")
        data = df["OT"].values.reshape(-1, 1)

    elif dataset_name == "ETTh1":
        df = pd.read_csv("datasets/ETTh1.csv")
        data = df["OT"].values.reshape(-1, 1)

    elif dataset_name == "ETTh2":
        df = pd.read_csv("datasets/ETTh2.csv")
        data = df["OT"].values.reshape(-1, 1)

    elif dataset_name == "weather":
        df = pd.read_csv("datasets/weather.csv")
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        data = df.iloc[:, 1:].values

    elif dataset_name == "electricity":
        df = pd.read_csv("datasets/electricity.csv")
        data = df.iloc[:, 1:].values

    elif dataset_name == "exchange":
        try:
            df = pd.read_csv("C:\\Users\\M\\Desktop\\test\\exchange_rate.csv")
            data = df.iloc[:, 1:].values
        except FileNotFoundError:
            df = pd.read_csv("datasets/exchange_rate.csv")
            data = df.iloc[:, 1:].values
    else:
        raise ValueError("Unknown dataset")

    # --- DATA SPLITTING ---
    train_size = int(len(data) * 0.7)
    val_size = int(len(data) * 0.1)

    train_data = data[:train_size]
    val_data = data[train_size : train_size + val_size]
    test_data = data[train_size + val_size :]

    # --- DATA NORMALIZATION ---
    scaler = StandardScaler()
    train_data = scaler.fit_transform(train_data)
    val_data = scaler.transform(val_data)
    test_data = scaler.transform(test_data)

    # --- CONVERT TO TENSORS ---
    train_data = torch.tensor(train_data, dtype=torch.float32)
    val_data = torch.tensor(val_data, dtype=torch.float32)
    test_data = torch.tensor(test_data, dtype=torch.float32)

    # --- CREATE DATASETS ---
    train_dataset = TimeSeriesDataset(train_data, input_len, output_len)
    val_dataset = TimeSeriesDataset(val_data, input_len, output_len)
    test_dataset = TimeSeriesDataset(test_data, input_len, output_len)

    # --- CREATE DATALOADERS ---
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    return train_loader, val_loader, test_loader, data.shape[1]