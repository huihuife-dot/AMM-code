import torch
import math
import os
import time
import copy
import numpy as np
from script.logger import get_logger
from script.metrics import All_Metrics
import sys
import torch.nn.functional as F
from torch.nn import L1Loss, MSELoss
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import gaussian_filter1d  
import pandas as pd  

class Trainer(object):
    def __init__(self, model, loss, optimizer, train_loader, val_loader, test_loader,
                 scaler, args, lr_scheduler=None):
        super(Trainer, self).__init__()
        self.model = model
        self.loss = loss
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.train_num_batch = train_loader.num_batch
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.scaler = scaler
        self.args = args
        self.lr_scheduler = lr_scheduler
        if val_loader != None:
            self.val_per_epoch = val_loader.num_batch
        self.best_path = os.path.join(self.args.log_dir, 'best_model.pth')
        self.loss_figure_path = os.path.join(self.args.log_dir, 'loss.png')
        
        if os.path.isdir(args.log_dir) == False and not args.debug:
            os.makedirs(args.log_dir, exist_ok=True)
        self.logger = get_logger(args.log_dir, name=args.model, debug=args.debug)
        self.logger.info('Experiment log path in: {}'.format(args.log_dir))
        self.logger.info(args)

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        self.train_loader.shuffle()

        for iter, inputs in enumerate(self.train_loader.gen_iterator()):
            if self.args.time_embedding:
                X, X_TIME, Y, Y_TIME = inputs
                X_TIME = X_TIME.to(self.args.device)
                Y_TIME = Y_TIME.to(self.args.device)
            else:
                X, Y = inputs
            
            X = X[..., :self.args.input_dim].to(self.args.device) 
            
            # --- 维度锁定修改 1：使用 reshape(-1, 3) 强制对齐 ---
            # 原 Y: [B, 1, 5, 4] -> 切片: [B, 1, 3, 1] -> 变为 [B, 3]
            Y_target = Y[:, :, 2:5, 2:3].to(self.args.device).reshape(-1, 3)

            self.optimizer.zero_grad()

            if self.args.time_embedding:
                output = self.model((X, X_TIME, Y_TIME))
            else:
                output = self.model(X)
            
            # 同样对 output 进行维度锁定，确保形状为 [B, 3]
            output = output.reshape(-1, 3)
            
            loss = self.loss(output, Y_target)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

            if iter % self.args.log_step == 0: 
                self.logger.info('Train Epoch {}: {}/{} Loss: {:.6f}'.format(
                    epoch, iter, self.train_num_batch, loss.item()))
        
        train_epoch_loss = total_loss / self.train_num_batch
        self.logger.info('**********Train Epoch {}: averaged Loss: {:.6f}'.format(epoch, train_epoch_loss))

        if self.args.lr_decay:
            self.lr_scheduler.step()
        return train_epoch_loss

    def val_epoch(self, epoch, val_dataloader):
        self.model.eval()
        total_val_loss = 0
        
        with torch.no_grad():
            for iter, inputs in enumerate(val_dataloader.gen_iterator()):
                if self.args.time_embedding:
                    X, X_TIME, Y, Y_TIME = inputs
                    X_TIME = X_TIME.to(self.args.device)
                    Y_TIME = Y_TIME.to(self.args.device)
                else:
                    X, Y = inputs
                
                X = X[..., :self.args.input_dim].to(self.args.device)  
                
                # 同步切片逻辑，强制 reshape 为 [B, 3]
                Y_target = Y[:, :, 2:5, 2:3].to(self.args.device).reshape(-1, 3)

                if self.args.time_embedding:
                    output = self.model((X, X_TIME, Y_TIME))
                else:
                    output = self.model(X)

                output = output.reshape(-1, 3)
                loss = self.loss(output, Y_target)
                
                if not torch.isnan(loss):
                    total_val_loss += loss.item()
        
        val_loss = total_val_loss / val_dataloader.num_batch
        self.logger.info('**********Val Epoch {}: average Loss: {:.6f}'.format(epoch, val_loss))
        return val_loss

    def train(self):
        best_model = None
        best_loss = float('inf')
        patient = 0
        train_loss_list = []
        val_loss_list = []
        epoch_times = []  

        start_time = time.time()
        for epoch in range(1, self.args.epochs + 1):
            epoch_start_time = time.time()  

            train_epoch_loss = self.train_epoch(epoch)
            if self.val_loader == None:
                val_dataloader = self.test_loader
            else:
                val_dataloader = self.val_loader
            val_epoch_loss = self.val_epoch(epoch, val_dataloader)

            epoch_end_time = time.time()  
            epoch_time = epoch_end_time - epoch_start_time
            epoch_times.append(epoch_time)

            self.logger.info('Epoch {} completed in {:.2f}s'.format(epoch, epoch_time))

            train_loss_list.append(train_epoch_loss)
            val_loss_list.append(val_epoch_loss)
            if train_epoch_loss > 1e6:
                self.logger.warning('Gradient explosion detected. Ending...')
                break

            if val_epoch_loss < best_loss:
                best_loss = val_epoch_loss
                patient = 0
                best_state = True
            else:
                patient += 1
                best_state = False
                
            if self.args.early_stop:
                if patient == self.args.early_stop_patience:
                    self.logger.info("Validation performance didn\'t improve for {} epochs. Training stops.".format(self.args.early_stop_patience))
                    break
                    
            if best_state == True:
                self.logger.info('*********************************Current best model saved!')
                best_model = copy.deepcopy(self.model.state_dict())

        training_time = time.time() - start_time
        total_epochs = len(epoch_times)
        avg_epoch_time = sum(epoch_times) / total_epochs if total_epochs > 0 else 0
        min_epoch_time = min(epoch_times) if epoch_times else 0
        max_epoch_time = max(epoch_times) if epoch_times else 0

        if not self.args.debug:
            torch.save(best_model, self.best_path)
            self.logger.info("Saving current best model to " + self.best_path)

        self.model.load_state_dict(best_model)
        
        test_results = self.test(self.model, self.args, self.test_loader, self.scaler, self.logger, 
                                 total_train_time=training_time, avg_epoch_time=avg_epoch_time)

        return {
            'total_training_time': training_time,
            'total_epochs': total_epochs,
            'avg_epoch_time': avg_epoch_time,
            'min_epoch_time': min_epoch_time,
            'max_epoch_time': max_epoch_time,
            'best_val_loss': best_loss,
            'test_results': test_results
        }

    @staticmethod
    def test(model, args, data_loader, scaler, logger, path=None, total_train_time=0.0, avg_epoch_time=0.0):
        model_name = "model"
        if path is not None:
            check_point = torch.load(path)
            state_dict = check_point['state_dict']
            args = check_point['config']
            model.load_state_dict(state_dict)
            model.to(args.device)

        model.eval()
        # --- 针对后三个站点的特殊反归一化系数 ---
        target_scales = torch.tensor([28.3, 62.52179487, 25.0]).to(args.device)
        
        mae_fn = torch.nn.L1Loss(reduction='none')
        mse_fn = torch.nn.MSELoss(reduction='none')

        mae_total, mse_total, mape_sum, mape_count, total_samples = 0.0, 0.0, 0.0, 0, 0
        sum_y, sum_y_squared, sum_residual_squared = 0.0, 0.0, 0.0

        all_y_true, all_y_pred = [], []
        total_inference_time, inference_count = 0.0, 0

        with torch.no_grad():
            for inputs in data_loader.gen_iterator():
                batch_start_time = time.time()

                if args.time_embedding:
                    X, X_TIME, Y, Y_TIME = inputs
                    X, X_TIME, Y, Y_TIME = X.to(args.device), X_TIME.to(args.device), Y.to(args.device), Y_TIME.to(args.device)
                    X = X[..., :args.input_dim].to(args.device)
                    output = model((X, X_TIME, Y_TIME))
                else:
                    X, Y = inputs
                    X, Y = X.to(args.device), Y.to(args.device)
                    X = X[..., :args.input_dim].to(args.device)
                    output = model(X)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                batch_end_time = time.time()
                total_inference_time += (batch_end_time - batch_start_time)
                inference_count += 1

                # --- 维度锁定修改 2：彻底对齐 Y_true 和 Y_pred 为 [B, 3] ---
                Y_true = Y[:, :, 2:5, 2:3].to(args.device).reshape(-1, 3)
                Y_pred = output.reshape(-1, 3)

                # 应用 3 个站点各自的 Scale 还原为 m/s
                Y_true = Y_true * target_scales
                Y_pred = Y_pred * target_scales

                batch_mae = mae_fn(Y_pred, Y_true)
                batch_mse = mse_fn(Y_pred, Y_true)

                mask = torch.gt(Y_true, 0.0) # 形状 [B, 3]
                if mask.any():
                    # 掩码索引后，两者都会被拉平为 [有效元素数]，维度必然匹配
                    absolute_percentage_error = torch.abs((Y_true[mask] - Y_pred[mask]) / Y_true[mask])
                    mape_sum += torch.sum(absolute_percentage_error)
                    mape_count += absolute_percentage_error.numel()

                mae_total += torch.sum(batch_mae, dim=0) # [3]
                mse_total += torch.sum(batch_mse, dim=0) # [3]
                total_samples += Y_pred.size(0)

                sum_y += torch.sum(Y_true, dim=0)
                sum_y_squared += torch.sum(Y_true ** 2, dim=0)
                sum_residual_squared += torch.sum((Y_true - Y_pred) ** 2, dim=0)

                all_y_true.append(Y_true.cpu())
                all_y_pred.append(Y_pred.cpu())

        # 指标聚合逻辑
        mae_per_node = mae_total / total_samples
        mse_per_node = mse_total / total_samples    #----------
        mse_sum = torch.sum(mse_total).cpu().double().item() 
        mse_sum_normalized = mse_sum / (total_samples * 3) # 对三个城市所有样本取平均
        rmse_avg_final = math.sqrt(mse_sum_normalized)  


        logger.info("Test MAE per node: {}".format(mae_per_node.cpu().numpy()))     #------
        logger.info("Test MSE per node: {}".format(mse_per_node.cpu().numpy()))     #------

        mape = (mape_sum / mape_count) if mape_count > 0 else torch.tensor(0.0)

        epsilon = 1e-8
        total_ss = sum_y_squared - (sum_y ** 2) / total_samples
        r2_per_node = 1 - (sum_residual_squared / (total_ss + epsilon))
        avg_r2 = r2_per_node.mean()

        total_data_time = total_inference_time / total_samples
        avg_data_time_ms = total_data_time * 1000
        total_params_m = sum(p.numel() for p in model.parameters()) / 1e6

        final_metrics = {
            'MAE': float(mae_per_node.mean().item()),
            'RMSE': float(rmse_avg_final),
            'MAPE': float(mape.item()),
            'R2': float(avg_r2.item()),
            'Total_Inference_Time(s)': float(total_inference_time),
            'Avg_Inference_Time_per_Sample(ms)': float(avg_data_time_ms),
            'Total_Train_Time(s)': float(total_train_time),
            'Avg_Epoch_Train_Time(s)': float(avg_epoch_time),
            'Total_Parameters(M)': float(total_params_m)
        }

        # 打印纯净指标
        logger.info("") 
        for k, v in final_metrics.items():
            logger.info(f"{k}: {v:.6f}")

        # 保存结果文件
        result_dir = os.path.join(args.log_dir, 'results')
        if not os.path.exists(result_dir): os.makedirs(result_dir)
        with open(os.path.join(result_dir, "metrics_final.txt"), 'w', encoding='utf-8') as f:
            for k, v in final_metrics.items():
                f.write(f"{k}: {v:.6f}\n")

        # 整理并保存结果
        y_true_all = torch.cat(all_y_true, dim=0)[:args.test_len]
        y_pred_all = torch.cat(all_y_pred, dim=0)[:args.test_len]



#         # ================== 新增：保存到一个CSV ==================
#         y_true_np = y_true_all.numpy()
#         y_pred_np = y_pred_all.numpy()

#         num_samples, num_nodes = y_true_np.shape

#         # 构造DataFrame
#         data = {}

#         # index
#         data['index'] = np.arange(num_samples)

#         # 每个节点展开
#         for i in range(num_nodes):
#             data[f'true_{i}'] = y_true_np[:, i]
#             data[f'pred_{i}'] = y_pred_np[:, i]

#         df = pd.DataFrame(data)

#         # 保存路径
#         save_path = os.path.join(args.log_dir, 'prediction_vs_true.csv')

#         df.to_csv(save_path, index=False, encoding='utf-8-sig')

#         logger.info(f"预测值和真实值已保存到: {save_path}")

# #====================================================================================




        np.save(os.path.join(args.log_dir, 'true.npy'), y_true_all.numpy())
        np.save(os.path.join(args.log_dir, f'pred_{model_name}.npy'), y_pred_all.numpy()) 

        return {
            'total_inference_time': final_metrics['Total_Inference_Time(s)'],
            'avg_data_time_ms': final_metrics['Avg_Inference_Time_per_Sample(ms)'],
            'average_mae': final_metrics['MAE'],
            'average_rmse': final_metrics['RMSE'],
            'average_mape': final_metrics['MAPE'],
            'average_r2': final_metrics['R2']
        }