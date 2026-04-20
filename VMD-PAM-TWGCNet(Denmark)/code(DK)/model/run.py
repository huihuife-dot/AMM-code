import os
import sys

# set path
file_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(file_dir)

import platform
import torch
import numpy as np
import torch.nn as nn
import argparse
from datetime import datetime
from model import Model,WeatherGCNet,MGAT,KANInformer,PathformerWrapper,VMD_CA_EWT_KANInformer
from Trainer import Trainer
from script.TrainInits import init_seed, str_to_bool
from script.dataloader import load_dataset, load_dataset_dynamic
from script.TrainInits import print_model_parameters
from script.metrics import MAE_torch,WeightedTrendMSELoss
from script.normalization import MinMaxScaler

# Import for dynamic dataset generation
try:
    # Add parent directory to sys.path to import change_pkl
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from change_pkl import get_raw_data_path, MODEL_TO_RAW_DATA
except ImportError as e:
    print(f"[ERROR] Cannot import change_pkl module: {e}")
    raise

#--------------------Parameter Setting-------------------------------------#
args = argparse.ArgumentParser(description='arguments')
# Model selection parameters
args.add_argument('--model_name', default="WeatherGCNet", type=str,
                  choices=["MyModel", "WeatherGCNet", "Multistream GAT","pathFormer","KANInformer","VMD-CA-EWT-KANInformer"],
                  help='Select model: MyModel, WeatherGCNet, Multistream GAT, pathFormer, KANInformer, VMD-CA-EWT-KANInformer')
args.add_argument('--dataset_base', default="../data", type=str, help='Base data directory')
args.add_argument('--mode', default='train', type=str)
args.add_argument('--device', default="cuda:1", type=str, help='indices of GPUs')
args.add_argument('--debug', default="False", type=str_to_bool)
args.add_argument('--model', default="Model")

# switchM
args.add_argument('--time_embedding', default="True", type=str_to_bool, help="if use timeslot embedding")

# data
args.add_argument('--normalizer', default="other", type=str)
args.add_argument('--predict_hours', default=24, type=int, help='prediction time steps (hours), e.g., 2, 4, 6, 8, 10')

#model
args.add_argument('--input_dim', default=10, type=int)

#train
args.add_argument('--loss_func', default="mae", type=str)
args.add_argument('--seed', default=123, type=int)
args.add_argument('--batch_size', default=192, type=int)
args.add_argument('--epochs', default=20, type=int)
args.add_argument('--lr_init', default=0.001, type=float)
args.add_argument('--lr_decay', default="False", type=str_to_bool)
args.add_argument('--lr_decay_rate', default=0.3, type=float)
args.add_argument('--lr_decay_step', default="5, 20, 40,70,90,100,130,150", type=str)

args.add_argument('--early_stop', default="True", type=str_to_bool)
args.add_argument('--early_stop_patience', default=20, type=int)
args.add_argument('--grad_norm', default="False", type=str_to_bool)
args.add_argument('--max_grad_norm', default=5, type=int)

#log
args.add_argument('--log_step', default=40, type=int)
#-------------------------------------------------------------------------#

def masked_mae_loss(scaler, mask_value):
    def loss(preds, labels):
        if scaler:
            preds = scaler.inverse_transform(preds)
            labels = scaler.inverse_transform(labels)
        mae = MAE_torch(pred=preds, true=labels, mask_value=mask_value)
        return mae
    return loss

#-------------------Initialize Training Device----------------------------#
args = args.parse_args()
init_seed(args.seed)

if torch.cuda.is_available() and args.device.startswith('cuda:'):
    torch.cuda.set_device(int(args.device[5]))
else:
    args.device = 'cpu'

def main():
    print("=" * 60)
    print(f"Wind Speed Prediction System - Model: {args.model_name}, Prediction Time: {args.predict_hours}h")
    print("=" * 60)

    # Select dataset directory based on model name (for args.data parameter)
    if args.model_name == "MyModel":
        dataset_subdir = "windVMD"
    elif args.model_name == "VMD-CA-EWT-KANInformer":
        dataset_subdir = "windVMD-CA-EWT"
    else:
        dataset_subdir = "wind"

    args.data = dataset_subdir

    # Get raw data path based on model name
    try:
        raw_data_path = get_raw_data_path(args.model_name, args.dataset_base)
        print(f"[INFO] Using raw dataset: {raw_data_path}")

        # Dynamically generate dataset in memory
        print(f"[INFO] Dynamically generating dataset for model: {args.model_name}, prediction hours: {args.predict_hours}")
        data = load_dataset_dynamic(raw_data_path, args.predict_hours, args.normalizer, args.batch_size, args, args.time_embedding)

        # Set dataset path to empty or a placeholder (not used for dynamic generation)
        args.dataset = "dynamic_generated"
        print(f"[INFO] Dataset dynamically generated in memory")

    except Exception as e:
        print(f"[ERROR] Failed to dynamically generate dataset: {e}")
        print("[INFO] Falling back to file-based dataset loading...")

        # Fallback to original file-based loading
        base_dataset_dir = os.path.join(args.dataset_base, dataset_subdir)
        predict_hours_dir = os.path.join(base_dataset_dir, f"{args.predict_hours}h")

        if not os.path.exists(predict_hours_dir):
            raise FileNotFoundError(f"Dataset directory does not exist: {predict_hours_dir}")

        required_files = ["train.pkl", "val.pkl", "test.pkl"]
        missing_files = []
        for file in required_files:
            file_path = os.path.join(predict_hours_dir, file)
            if not os.path.exists(file_path):
                missing_files.append(file)

        if missing_files:
            raise FileNotFoundError(f"Dataset files incomplete: {missing_files}")

        args.dataset = predict_hours_dir
        data = load_dataset(args.dataset, args.normalizer, args.batch_size, args, args.time_embedding)
        print(f"[INFO] Using existing dataset from: {predict_hours_dir}")
    data["scaler"] = MinMaxScaler(min=0.0, max=240.0)

    # Select corresponding model class based on model name
    if args.model_name == "MyModel":
        model = Model(device=args.device)
    elif args.model_name == "WeatherGCNet":
        model = WeatherGCNet(device=args.device)
    elif args.model_name == "Multistream GAT":
        model = MGAT(device=args.device)           
    elif args.model_name == "KANInformer":
        model = KANInformer(device=args.device)
    elif args.model_name == "pathFormer":
        model = PathformerWrapper(device=args.device,pred_len=args.predict_hours)
    elif args.model_name == "VMD-CA-EWT-KANInformer":
        model = VMD_CA_EWT_KANInformer(device=args.device)
    else:
        raise ValueError(f"Unknown model name: {args.model_name}")

    model = model.to(args.device)
    
    # 仅保留一次参数量统计用于网络初始化
    total_params = print_model_parameters(model, only_num=False) 

    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.uniform_(p)
    
    if args.loss_func == 'mask_mae':
        loss = masked_mae_loss(data["scaler"], mask_value=0.0)
    elif args.loss_func == 'mae':
        loss = torch.nn.L1Loss().to(args.device)
    elif args.loss_func == 'mse':
        loss = torch.nn.MSELoss().to(args.device)
    elif args.loss_func  == 'WeightedTrendMSELoss':
        loss=WeightedTrendMSELoss().to(args.device)
    else:
        raise ValueError

    optimizer = torch.optim.Adam(params=model.parameters(), lr=args.lr_init, eps=1.0e-8,
                             weight_decay=0.0001, amsgrad=False)
    
    lr_scheduler = None
    if args.lr_decay:
        print('Applying learning rate decay.')
        lr_decay_steps = [int(i) for i in list(args.lr_decay_step.split(','))]
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer,
                                                            milestones=lr_decay_steps,
                                                            gamma=args.lr_decay_rate)
    # log setup
    current_time = datetime.now().strftime('%Y%m%d%H%M%S')
    current_dir = os.path.dirname(os.path.realpath(__file__))
    log_dir = os.path.join(current_dir,'experiments', args.dataset, current_time)
    args.log_dir = log_dir

    true_val_len = data["y_val"].shape[0]
    true_test_len = data["y_test"].shape[0]
    args.val_len = true_val_len
    args.test_len = true_test_len

    trainer = Trainer(model, loss, optimizer, data["train_loader"], data["val_loader"],
                    data["test_loader"], data["scaler"], args, lr_scheduler=lr_scheduler)

    if args.mode == 'train':
        print(f"[INFO] Starting training for {args.model_name}...")
        # 核心修改：直接运行 train，舍弃所有后续的冗余解包和打印
        trainer.train()
        print("\n" + "="*60 + "\n[SUCCESS] Training and Testing Complete!\n" + "="*60)
        
    elif args.mode == 'test':
        if args.model_name == "MyModel":
            model_dir = f'../data/model/MyModel'
        elif args.model_name == "WeatherGCNet":
            model_dir = f'../data/model/WeatherGCNet'
        elif args.model_name == "Multistream GAT":
            model_dir = f'../data/model/MGAT'
        elif args.model_name == "KANInformer":
            model_dir = f'../data/model/KANInformer'
        elif args.model_name == "pathFormer":
            model_dir = f'../data/model/pathFormer'
        elif args.model_name == "VMD-CA-EWT-KANInformer":
            model_dir = f'../data/model/VMD-CA-EWT-KANInformer'
        else:
            raise ValueError(f"Unknown model name: {args.model_name}")

        model_path = f'{model_dir}/{args.predict_hours}h/best_model.pth'
        abs_model_path = os.path.abspath(model_path)

        if not os.path.exists(abs_model_path):
            raise FileNotFoundError(f"Model weight file does not exist: {abs_model_path}")

        model.load_state_dict(torch.load(abs_model_path))
        print("[SUCCESS] Model loaded successfully, starting inference...")
        
        # 核心修改：直接运行 test 进行打印
        trainer.test(model, trainer.args, data["test_loader"], data["scaler"], trainer.logger)

if __name__=="__main__":
    main()






