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
- `data/model/MyModel/6h/best_model.pth`
- `data/model/MyModel/12h/best_model.pth`
- `data/model/MyModel/18h/best_model.pth`
- `data/model/MyModel/24h/best_model.pth`





### Test Pretrained Model (MyModel)

BVMD-PAM-TWGCNet provides pretrained weights for 5 prediction durations, which can be directly used for inference:

**Run directly in project root directory** (recommended):
```bash
# Test 6-hour prediction
python run.py --model_name MyModel --predict_hours 6 --mode test

# Test 12-hour prediction
python run.py --model_name MyModel --predict_hours 12 --mode test

# Test 18-hour prediction
python run.py --model_name MyModel --predict_hours 18 --mode test

# Test 24-hour prediction
python run.py --model_name MyModel --predict_hours 24 --mode test


```

**Or manually enter the model folder to run**:
```bash
cd model
python run.py --model_name MyModel --predict_hours 6 --mode test
```




### Train New Model

#### Train BVMD-PAM-TWGCNet
```bash
# Run in project root directory
python run.py --model_name MyModel --predict_hours 6 --mode train --epochs 100 --batch_size 192
```

#### Train Other Models
```bash
# Train WeatherGCNet
python run.py --model_name WeatherGCNet --predict_hours 6 --mode train --epochs 100

# Train Multistream GAT
python run.py --model_name "Multistream GAT" --predict_hours 6 --mode train --epochs 100

# Train pathFormer
python run.py --model_name pathFormer --predict_hours 6 --mode train --epochs 100

# Train KANInformer
python run.py --model_name KANInformer --predict_hours 6 --mode train --epochs 100

# Train VMD-CA-EWT-KANInformer
python run.py --model_name VMD-CA-EWT-KANInformer --predict_hours 6 --mode train --epochs 100
```





## 📊 Dataset Description

### Original Dataset
The model uses the Denmark meteorological dataset. Detailed dataset information can be found in \data\dataset.pkl


```

## 📁 Project Structure

```
BVMD-PAM-TWGCNet(DK)/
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
│           ├── 6h/
│           ├── 12h/
│           ├── 18h/
│           ├── 24h/
├── change_pkl.py          # Dynamic data generation tool
├── requirements.txt       # Dependency list
├── run.py                # Root directory running script (wrapper)
```



## 📈 Performance Metrics
Below are the performance metrics of our model at various prediction durations. Additionally, you can view detailed screenshots in the screenshots folder, or check the training logs of our model at various durations in the \data\model\MyModel folder. The specific files are the run.log files for each prediction duration.


6h:
2026-03-29 19:28: Saving current best model to E:\jmh\TGCRN-DK\model\experiments\../data\windVMD/6h\20260329191534\best_model.pth
2026-03-29 19:28: Test MAE per node: [0.65145946 0.6506189  0.58051085]
2026-03-29 19:28: Test MSE per node: [0.7522011 0.7135195 0.5672691]
2026-03-29 19:28: 
2026-03-29 19:28: MAE: 0.627530
2026-03-29 19:28: RMSE: 0.823203
2026-03-29 19:28: MAPE: 0.220657
2026-03-29 19:28: R2: 0.887278
2026-03-29 19:28: Total_Inference_Time(s): 0.198498
2026-03-29 19:28: Avg_Inference_Time_per_Sample(ms): 0.020271
2026-03-29 19:28: Total_Train_Time(s): 799.517578
2026-03-29 19:28: Avg_Epoch_Train_Time(s): 7.993359
2026-03-29 19:28: Total_Parameters(M): 0.291998


12h:
========================= FINAL TEST RESULTS (Original Scale) =========================
2026-03-29 19:14: Saving current best model to E:\jmh\TGCRN-DK\model\experiments\../data\windVMD/12h\20260329190112\best_model.pth
2026-03-29 19:14: Test MAE per node: [0.71285963 0.6960425  0.66149306]
2026-03-29 19:14: Test MSE per node: [0.87777174 0.8201278  0.7416889 ]
2026-03-29 19:14: 
2026-03-29 19:14: MAE: 0.690132
2026-03-29 19:14: RMSE: 0.901774
2026-03-29 19:14: MAPE: 0.248499
2026-03-29 19:14: R2: 0.864370
2026-03-29 19:14: Total_Inference_Time(s): 0.205430
2026-03-29 19:14: Avg_Inference_Time_per_Sample(ms): 0.020979
2026-03-29 19:14: Total_Train_Time(s): 799.440942
2026-03-29 19:14: Avg_Epoch_Train_Time(s): 7.992561
2026-03-29 19:14: Total_Parameters(M): 0.291998


18h:
2026-03-29 19:45: Saving current best model to E:\jmh\TGCRN-DK\model\experiments\../data\windVMD/18h\20260329193229\best_model.pth
2026-03-29 19:45: Test MAE per node: [0.78749686 0.7796128  0.7117229 ]
2026-03-29 19:45: Test MSE per node: [1.0790203  1.0109857  0.86344504]
2026-03-29 19:45: 
2026-03-29 19:45: MAE: 0.759611
2026-03-29 19:45: RMSE: 0.992212
2026-03-29 19:45: MAPE: 0.272789
2026-03-29 19:45: R2: 0.835808
2026-03-29 19:45: Total_Inference_Time(s): 0.196887
2026-03-29 19:45: Avg_Inference_Time_per_Sample(ms): 0.020107
2026-03-29 19:45: Total_Train_Time(s): 798.203235
2026-03-29 19:45: Avg_Epoch_Train_Time(s): 7.980014
2026-03-29 19:45: Total_Parameters(M): 0.291998


24h:
2026-03-29 19:59: Saving current best model to E:\jmh\TGCRN-DK\model\experiments\../data\windVMD/24h\20260329194606\best_model.pth
2026-03-29 19:59: Test MAE per node: [1.1653974 1.1381509 1.0867391]
2026-03-29 19:59: Test MSE per node: [2.3036203 2.0612686 1.9123527]
2026-03-29 19:59: 
2026-03-29 19:59: MAE: 1.130096
2026-03-29 19:59: RMSE: 1.446518
2026-03-29 19:59: MAPE: 0.424761
2026-03-29 19:59: R2: 0.650429
2026-03-29 19:59: Total_Inference_Time(s): 0.179336
2026-03-29 19:59: Avg_Inference_Time_per_Sample(ms): 0.018315
2026-03-29 19:59: Total_Train_Time(s): 798.191181
2026-03-29 19:59: Avg_Epoch_Train_Time(s): 7.979841
2026-03-29 19:59: Total_Parameters(M): 0.291998

---