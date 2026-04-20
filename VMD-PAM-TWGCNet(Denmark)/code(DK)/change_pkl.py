import pickle
import numpy as np
import torch
from tqdm import tqdm
from datetime import datetime, timedelta
import argparse
import sys
import os
import tempfile
import atexit
import shutil

# Add project root to sys.path for module imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# Note: We don't import data_loader_wind_nl here anymore
# The generate_dataset_in_memory function implements the logic directly

def save_loader_to_pkl(loader, output_path, start_offset_hour=0):
    x_list, y_list, xtime_list, ytime_list = [], [], [], []

    start_datetime = datetime(2000, 1, 1, 0, 0, 0)
    base_idx = 0

    for batch in tqdm(loader, desc=f"Saving {output_path}"):
        x_batch, y_batch = batch
        x_np = x_batch.permute(0, 2, 3, 1).numpy()
        y_np = y_batch.permute(0, 2, 3, 1).numpy()

        batch_size = x_np.shape[0]
        for i in range(batch_size):
            offset = base_idx + start_offset_hour
            xtime = np.array([
                np.datetime64(start_datetime + timedelta(hours=h), 'us')
                for h in range(offset, offset + 30)
            ], dtype='datetime64[us]')

            ytime = np.array([
                np.datetime64(start_datetime + timedelta(hours=h), 'us')
                for h in range(offset + 30, offset + 31)
            ], dtype='datetime64[us]')

            xtime_list.append(xtime)
            ytime_list.append(ytime)
            base_idx += 1

        x_list.append(x_np)
        y_list.append(y_np)

    data_dict = {
        "x": np.concatenate(x_list, axis=0),
        "y": np.concatenate(y_list, axis=0),
        "xtime": np.array(xtime_list),
        "ytime": np.array(ytime_list)
    }

    with open(output_path, "wb") as f:
        pickle.dump(data_dict, f, protocol=pickle.HIGHEST_PROTOCOL)


def generate_dataset_in_memory(raw_data_path, predict_hours):
    """
    Generate train/val/test data in memory for given raw data and prediction hours.

    Returns a dictionary with the same structure as load_dataset() from dataloader.py.

    Args:
        raw_data_path: path to raw dataset pkl (e.g., dataset.pkl)
        predict_hours: prediction time steps (hours)

    Returns:
        dict: Contains 'x_train', 'xtime_train', 'y_train', 'ytime_train',
              'x_val', 'xtime_val', 'y_val', 'ytime_val',
              'x_test', 'xtime_test', 'y_test', 'ytime_test'
    """
    # Load raw data
    with open(raw_data_path, "rb") as f:
        raw_data = pickle.load(f)

    train_data = raw_data["train"]  # shape: (70128, 7, 6)
    test_data = raw_data["test"]    # shape: (10872, 7, 6)

    # Parameters
    input_timesteps = 30  # fixed input window
    train_len = train_data.shape[0]  # total training timesteps
    val_split = int(0.9 * train_len)  # 90% for train, 10% for val

    # Helper function to generate sequences from data
    def generate_sequences(data, start_idx, end_idx, predict_hours):
        """
        Generate (x, y) sequences from data.

        Args:
            data: raw data array of shape (T, N, C)
            start_idx: start index in the time dimension
            end_idx: end index in the time dimension
            predict_hours: prediction time steps

        Returns:
            x, y: input and target sequences
        """
        sequences = []
        targets = []

        # Iterate through time dimension
        for i in range(start_idx, end_idx - input_timesteps - predict_hours + 1):
            # Input sequence: data[i:i+input_timesteps]
            x = data[i:i+input_timesteps]  # shape: (30, 7, 6)

            # Target: data[i+input_timesteps+predict_hours-1]
            # This matches the logic in dataset_wind_nl.py:
            # y = self.x[:, item + self.inputTimesteps + self.predictTimestep - 1:item + self.inputTimesteps + self.predictTimestep, :]
            y = data[i+input_timesteps+predict_hours-1:i+input_timesteps+predict_hours]  # shape: (1, 7, 6)

            sequences.append(x)
            targets.append(y)

        # Stack sequences
        x_array = np.stack(sequences, axis=0)  # shape: (num_samples, 30, 7, 6)
        y_array = np.stack(targets, axis=0)    # shape: (num_samples, 1, 7, 6)

        # Permute to match expected format: (batch, channels, height, width) -> (batch, height, width, channels)?
        # Let's check what format is expected by looking at save_loader_to_pkl
        # In save_loader_to_pkl: x_np = x_batch.permute(0, 2, 3, 1).numpy()
        # So original shape is (batch, channels, height, width) -> permuted to (batch, height, width, channels)
        # We need to create shape: (batch, channels, seq_len, nodes) = (batch, 6, 30, 7)

        # Current shape: (batch, seq_len, nodes, channels) = (batch, 30, 7, 6)
        # Need: (batch, channels, seq_len, nodes) = (batch, 6, 30, 7)
        # x_array = np.transpose(x_array, (0, 3, 1, 2))  # (batch, channels, seq_len, nodes)
        # y_array = np.transpose(y_array, (0, 3, 1, 2))  # (batch, channels, 1, nodes)

        return x_array, y_array

    # Generate time arrays
    def generate_time_arrays(num_samples, start_hour):
        """
        Generate time arrays matching the format in save_loader_to_pkl.

        Returns:
            xtime: shape (num_samples, 30) with datetime64[us]
            ytime: shape (num_samples, 1) with datetime64[us]
        """
        start_datetime = datetime(2011, 1, 1, 0, 0, 0)

        xtime_list = []
        ytime_list = []

        for i in range(num_samples):
            offset = start_hour + i
            xtime = np.array([
                np.datetime64(start_datetime + timedelta(hours=h), 'us')
                for h in range(offset, offset + 30)
            ], dtype='datetime64[us]')

            ytime = np.array([
                np.datetime64(start_datetime + timedelta(hours=h), 'us')
                for h in range(offset + 30, offset + 31)
            ], dtype='datetime64[us]')

            xtime_list.append(xtime)
            ytime_list.append(ytime)

        return np.array(xtime_list), np.array(ytime_list)

    # Generate training data (0 to val_split)
    train_end_idx = val_split
    x_train, y_train = generate_sequences(train_data, 0, train_end_idx, predict_hours)
    xtime_train, ytime_train = generate_time_arrays(x_train.shape[0], 0)

    # Generate validation data (val_split to end of training)
    val_end_idx = train_len
    x_val, y_val = generate_sequences(train_data, val_split, val_end_idx, predict_hours)
    xtime_val, ytime_val = generate_time_arrays(x_val.shape[0], val_split)

    # Generate test data (from test dataset)
    test_len = test_data.shape[0]
    x_test, y_test = generate_sequences(test_data, 0, test_len, predict_hours)
    xtime_test, ytime_test = generate_time_arrays(x_test.shape[0], train_len)

    # Create result dictionary matching load_dataset format
    result = {
        'x_train': x_train, 'xtime_train': xtime_train, 'y_train': y_train, 'ytime_train': ytime_train,
        'x_val': x_val, 'xtime_val': xtime_val, 'y_val': y_val, 'ytime_val': ytime_val,
        'x_test': x_test, 'xtime_test': xtime_test, 'y_test': y_test, 'ytime_test': ytime_test
    }

    print(f"[INFO] Generated dataset in memory for prediction hours: {predict_hours}")
    print(f"[INFO] Train samples: {x_train.shape[0]}, Val samples: {x_val.shape[0]}, Test samples: {x_test.shape[0]}")

    return result







# Model to raw dataset mapping
MODEL_TO_RAW_DATA = {
    "MyModel": "dataset_BVMD.pkl",
    "VMD-CA-EWT-KANInformer": "dataset-VMD-CA-EWT.pkl",
    # Default for other models
    "WeatherGCNet": "dataset_BVMD.pkl",
    "Multistream GAT": "dataset.pkl",
    "KANInformer": "dataset.pkl",
    "pathFormer": "dataset.pkl",
}


def get_raw_data_path(model_name, data_base_dir):
    """
    Get raw dataset path based on model name.
    """
    if model_name not in MODEL_TO_RAW_DATA:
        raise ValueError(f"Unknown model name: {model_name}")
    filename = MODEL_TO_RAW_DATA[model_name]
    return os.path.join(data_base_dir, filename)


def ensure_dataset_exists(model_name, predict_hours, data_base_dir):
    """
    Generate dataset in memory (does not save to disk).

    Returns:
        A virtual path string for compatibility.
    """
    print(f"[INFO] Generating dataset in memory for model {model_name}, prediction hours {predict_hours}")
    raw_data_path = get_raw_data_path(model_name, data_base_dir)
    if not os.path.exists(raw_data_path):
        raise FileNotFoundError(f"Raw dataset file not found: {raw_data_path}")

    # Generate dataset in memory to validate it works
    try:
        data = generate_dataset_in_memory(raw_data_path, predict_hours)
        print(f"[INFO] Successfully generated dataset in memory")
        print(f"[INFO] Train samples: {data['x_train'].shape[0]}, "
              f"Val samples: {data['x_val'].shape[0]}, "
              f"Test samples: {data['x_test'].shape[0]}")
    except Exception as e:
        raise RuntimeError(f"Failed to generate dataset in memory: {e}")

    # Return a virtual path for compatibility
    return f"memory://{model_name}/{predict_hours}h"


def main():
    """Command line interface for generating datasets."""
    parser = argparse.ArgumentParser(description="Generate processed dataset from raw data")
    parser.add_argument('--model_name', required=True,
                       choices=["MyModel", "WeatherGCNet", "Multistream GAT", "pathFormer", "KANInformer", "VMD-CA-EWT-KANInformer"],
                       help='Model name')
    parser.add_argument('--predict_hours', required=True, type=int,
                       help='Prediction time steps (hours)')
    parser.add_argument('--data_base_dir', default="data", type=str,
                       help='Base data directory')

    args = parser.parse_args()

    try:
        dataset_dir = ensure_dataset_exists(args.model_name, args.predict_hours, args.data_base_dir)
        print(f"[SUCCESS] Dataset ready at: {dataset_dir}")
    except Exception as e:
        print(f"[ERROR] Failed to generate dataset: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()



