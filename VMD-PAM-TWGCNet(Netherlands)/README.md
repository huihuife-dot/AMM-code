## 🚀 Quick Start

### Environment Setup

1. **Create conda environment** (recommended):
   ```bash
   conda create -n TWGCNet python=3.11
   conda activate TWGCNet
   ```

2. **Install PyTorch** (choose based on your CUDA version):
   ```bash
   # CUDA 12.1
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

   # CUDA 11.8
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

   # CPU version
   pip install torch torchvision torchaudio
   ```

3. **Install project dependencies**:
   ```bash
   pip install -r requirements.txt
   ```


**Pretrained Weights Location**:
The code includes pretrained weights for the proposed model at various time durations. You can directly test and view them. The specific weight locations are as follows:
- `data/model/MyModel/2h/best_model.pth`
- `data/model/MyModel/4h/best_model.pth`
- `data/model/MyModel/6h/best_model.pth`
- `data/model/MyModel/8h/best_model.pth`
- `data/model/MyModel/10h/best_model.pth`




### Test Pretrained Model (MyModel)

BVMD-PAM-TWGCNet provides pretrained weights for 5 prediction durations, which can be directly used for inference:

**Run directly in project root directory** (recommended):
```bash
# Test 2-hour prediction
python run.py --model_name MyModel --predict_hours 2 --mode test

# Test 4-hour prediction
python run.py --model_name MyModel --predict_hours 4 --mode test

# Test 6-hour prediction
python run.py --model_name MyModel --predict_hours 6 --mode test

# Test 8-hour prediction
python run.py --model_name MyModel --predict_hours 8 --mode test

# Test 10-hour prediction
python run.py --model_name MyModel --predict_hours 10 --mode test
```

**Or manually enter the model folder to run**:
```bash
cd model
python run.py --model_name MyModel --predict_hours 2 --mode test
```




### Train New Model

#### Train BVMD-PAM-TWGCNet
```bash
# Run in project root directory
python run.py --model_name MyModel --predict_hours 2 --mode train --epochs 100 --batch_size 192
```

#### Train Other Models
```bash
# Train WeatherGCNet
python run.py --model_name WeatherGCNet --predict_hours 2 --mode train --epochs 100

# Train Multistream GAT
python run.py --model_name "Multistream GAT" --predict_hours 2 --mode train --epochs 100

# Train pathFormer
python run.py --model_name pathFormer --predict_hours 2 --mode train --epochs 100

# Train KANInformer
python run.py --model_name KANInformer --predict_hours 2 --mode train --epochs 100

# Train VMD-CA-EWT-KANInformer
python run.py --model_name VMD-CA-EWT-KANInformer --predict_hours 2 --mode train --epochs 100
```

### Test Other Models (This framework does not provide pretrained weights for other models, training is required first)
```bash
# Test WeatherGCNet
python run.py --model_name WeatherGCNet --predict_hours 2 --mode test

# Test Multistream GAT
python run.py --model_name "Multistream GAT" --predict_hours 2 --mode test

# Test pathFormer
python run.py --model_name pathFormer --predict_hours 2 --mode test

# Test KANInformer
python run.py --model_name KANInformer --predict_hours 2 --mode test

# Test VMD-CA-EWT-KANInformer
python run.py --model_name VMD-CA-EWT-KANInformer --predict_hours 2 --mode test
```




## 📊 Dataset Description

### Original Dataset
The model uses the Dutch meteorological dataset. Detailed data information can be found in \data\dataset.pkl



```

## 📁 Project Structure

```
BVMD-PAM-TWGCNet(HL)/
├── model/                    # Model code
│   ├── run.py              # Main running script
│   ├── Trainer.py          # Trainer
│   ├── MyModel.py          # Core model (BVMD-PAM-TWGCNet)
│   ├── WeatherGCNet.py     # WeatherGCNet model
│   ├── MGAT.py             # Multistream GAT model
│   ├── KANInformer.py      # KAN-Informer model
│   ├── pathFormer/         # Pathformer model
│   ├── data_loader_wind_nl.py  # Data loader
│   └── __init__.py
├── script/                  # Utility scripts
│   ├── dataloader.py       # Data loading (supports dynamic generation)
│   ├── TrainInits.py       # Training initialization
│   ├── metrics.py          # Evaluation metrics
│   ├── TimeFeature.py      # Time feature encoding
│   ├── normalization.py    # Data normalization
│   └── logger.py           # Logging utility
├── data/                   # Data directory
│   ├── dataset.pkl        # General dataset
│   ├── dataset_BVMD.pkl   # BVMD preprocessing specific
│   ├── dataset-VMD-CA-EWT.pkl  # VMD-CA-EWT preprocessing specific
│   └── model/             # Model weights
│       └── MyModel/       # MyModel pretrained weights
│           ├── 2h/
│           ├── 4h/
│           ├── 6h/
│           ├── 8h/
│           └── 10h/
├── change_pkl.py          # Dynamic data generation tool
├── requirements.txt       # Dependency list
├── run.py                # Root directory running script (wrapper)
```



## 📈 Performance Metrics
Below are the performance metrics of our model at various prediction durations. Additionally, you can view detailed screenshots in the screenshots folder, or check the training logs of our model at various durations in the \data\model\MyModel folder. The specific files are the run.log files for each prediction duration.


2h:
========================= FINAL TEST RESULTS (Original Scale) =========================
2025-11-10 21:07: Test MAE per node: [1.4514673  0.8050696  1.3106805  1.2137872  1.4034169  0.90719855  0.91705495]
2025-11-10 21:07: Test RMSE per node: [1.9604689  1.0373112  1.7210503  1.6501863  1.8793449  1.1760943  1.182015]
2025-11-10 21:07: -------------------------------------------------------------------------------------
2025-11-10 21:07: Average MAE: 1.1441, Average RMSE: 1.5546
2025-11-10 21:07: 
===== Inference Time Statistics =====
2025-11-10 21:07: Total inference time: 0.6095 seconds
2025-11-10 21:07: Total batch count: 57
2025-11-10 21:07: Average batch inference time: 0.0107 seconds
2025-11-10 21:07: Total data points: 10944
2025-11-10 21:07: Average inference time per data point: 0.0408 milliseconds
2025-11-10 21:07: =====================================


4h:
========================= FINAL TEST RESULTS (Original Scale) =========================
2025-11-10 21:43: Test MAE per node: [2.1662054 1.1484659 2.0231917 1.8826413 2.4671226 1.1664672 1.1976238]
2025-11-10 21:43: Test RMSE per node: [2.8120937 1.4704429 2.6296563 2.4696488 3.1791015 1.5237658 1.5371022]
2025-11-10 21:43: -------------------------------------------------------------------------------------
2025-11-10 21:43: Average MAE: 1.7217, Average RMSE: 2.3261
2025-11-10 21:43: 
===== Inference Time Statistics =====
2025-11-10 21:43: Total inference time: 0.5908 seconds
2025-11-10 21:43: Total batch count: 57
2025-11-10 21:43: Average batch inference time: 0.0104 seconds
2025-11-10 21:43: Total data points: 10944
2025-11-10 21:43: Average inference time per data point: 0.0421 milliseconds
2025-11-10 21:43: =====================================


6h:
========================= FINAL TEST RESULTS (Original Scale) =========================
2025-11-11 12:02: Test MAE per node: [4.279148  2.3060203 4.58609   3.9263484 4.5858865 2.9785423 2.9176002]
2025-11-11 12:02: Test RMSE per node: [5.5548053 2.9680772 6.0074987 5.1279426 5.9911118 3.919582  3.7760792]
2025-11-11 12:02: -------------------------------------------------------------------------------------
2025-11-11 12:02: Average MAE: 3.6542, Average RMSE: 4.8927
2025-11-11 12:02: 
===== Inference Time Statistics =====
2025-11-11 12:02: Total inference time: 0.6152 seconds
2025-11-11 12:02: Total batch count: 57
2025-11-11 12:02: Average batch inference time: 0.0108 seconds
2025-11-11 12:02: Total data points: 10944
2025-11-11 12:02: Average inference time per data point: 0.0426 milliseconds
2025-11-11 12:02: =====================================


8h:
========================= FINAL TEST RESULTS (Original Scale) =========================
2025-11-10 20:51: Test MAE per node: [6.5641675 4.8260636 5.896365  5.4677677 6.5183425 5.0579596 5.4492865]
2025-11-10 20:51: Test RMSE per node: [8.601232  6.331767  7.70105   7.207867  8.526424  6.673975  7.0188985]
2025-11-10 20:51: -------------------------------------------------------------------------------------
2025-11-10 20:51: Average MAE: 5.6829, Average RMSE: 7.4818
2025-11-10 20:51: 
===== Inference Time Statistics =====
2025-11-10 20:51: Total inference time: 0.6023 seconds
2025-11-10 20:51: Total batch count: 57
2025-11-10 20:51: Average batch inference time: 0.0106 seconds
2025-11-10 20:51: Total data points: 10944
2025-11-10 20:51: Average inference time per data point: 0.0430 milliseconds
2025-11-10 20:51: =====================================


10h:
========================= FINAL TEST RESULTS (Original Scale) =========================
2025-11-11 12:06: Test MAE per node: [7.116152  5.391658  5.829782  5.901729  6.644103  5.749606  5.7745876]
2025-11-11 12:06: Test RMSE per node: [9.305302  7.0770655 7.72624   7.807772  8.638335  7.669525  7.4734774]
2025-11-11 12:06: -------------------------------------------------------------------------------------
2025-11-11 12:06: Average MAE: 6.0582, Average RMSE: 7.9877
2025-11-11 12:06: 
===== Inference Time Statistics =====
2025-11-11 12:06: Total inference time: 0.6165 seconds
2025-11-11 12:06: Total batch count: 57
2025-11-11 12:06: Average batch inference time: 0.0108 seconds
2025-11-11 12:06: Total data points: 10944
2025-11-11 12:06: Average inference time per data point: 0.0502 milliseconds
2025-11-11 12:06: =====================================

---