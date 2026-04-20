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
                 scaler, args,lr_scheduler=None):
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
        #log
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
            Y = Y[..., 0:1].to(self.args.device)

            self.optimizer.zero_grad()

            if self.args.time_embedding:
                output = self.model((X, X_TIME, Y_TIME))
            else:
                output = self.model(X)
            
            loss = self.loss(output, Y)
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
                Y = Y[..., 0:1].to(self.args.device)

                if self.args.time_embedding:
                    output = self.model((X, X_TIME, Y_TIME))
                else:
                    output = self.model(X)

                loss = self.loss(output, Y)
                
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
        
        # 将训练时间透传给 test 函数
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

    def save_checkpoint(self):
        state = {
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'config': self.args
        }
        torch.save(state, self.best_path)
        self.logger.info("Saving current best model to " + self.best_path)

    plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC", "Arial"]
    plt.rcParams['axes.unicode_minus'] = False  

   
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
        mae_fn = torch.nn.L1Loss(reduction='none')
        mse_fn = torch.nn.MSELoss(reduction='none')

        mae_total = 0.0
        mse_total = 0.0
        mape_sum = 0.0  
        mape_count = 0  
        total_samples = 0

        sum_y = 0.0
        sum_y_squared = 0.0
        sum_residual_squared = 0.0

        all_y_true = []
        all_y_pred = []

        total_inference_time = 0.0
        inference_count = 0  

        with torch.no_grad():
            for inputs in data_loader.gen_iterator():
                batch_start_time = time.time()

                if args.time_embedding:
                    X, X_TIME, Y, Y_TIME = inputs
                    X, X_TIME, Y, Y_TIME = X.to(args.device), X_TIME.to(args.device), Y.to(args.device), Y_TIME.to(args.device)
                    X = X[..., :args.input_dim].to(args.device)
                    Y = Y[..., 0:1].to(args.device)
                    output = model((X, X_TIME, Y_TIME))
                else:
                    X, Y = inputs
                    X = X[..., :args.input_dim].to(args.device)
                    Y = Y[..., 0:1].to(args.device)
                    output = model(X)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                batch_end_time = time.time()
                total_inference_time += (batch_end_time - batch_start_time)
                inference_count += 1

                Y = scaler.inverse_transform(Y)
                output = scaler.inverse_transform(output)

                if output.dim() == 4:
                    output = output.squeeze(1).squeeze(-1)
                    Y = Y.squeeze(1).squeeze(-1)
                elif output.dim() == 3:
                    output = output.squeeze(1)
                    Y = Y.squeeze(1)

                batch_mae = mae_fn(output, Y)
                batch_mse = mse_fn(output, Y)

                mask = torch.gt(Y, 0.0)
                if mask.any():
                    y_masked = Y[mask]
                    output_masked = output[mask]
                    absolute_percentage_error = torch.abs((y_masked - output_masked) / y_masked)
                    mape_sum += torch.sum(absolute_percentage_error)
                    mape_count += absolute_percentage_error.numel()

                mae_total += torch.sum(batch_mae, dim=0)
                mse_total += torch.sum(batch_mse, dim=0)
                total_samples += output.size(0)

                sum_y += torch.sum(Y, dim=0)
                sum_y_squared += torch.sum(Y ** 2, dim=0)
                sum_residual_squared += torch.sum((Y - output) ** 2, dim=0)

                all_y_true.append(Y.cpu())
                all_y_pred.append(output.cpu())


        mae_per_node = mae_total / total_samples
        mse_per_node = mse_total / total_samples    #----------
        mse_sum = torch.sum(mse_total).cpu().double().item() 
        mse_sum_normalized = mse_sum / total_samples
        mse_avg_final = mse_sum_normalized / len(mse_total)
        rmse_per_node = math.sqrt(mse_avg_final)  

        logger.info("Test MAE per node: {}".format(mae_per_node.cpu().numpy()))     #------
        logger.info("Test MSE per node: {}".format(mse_per_node.cpu().numpy()))     #------

        # 去掉 * 100，让 MAPE 输出 0.25... 而不是 25...
        if mape_count > 0:
            mape = (mape_sum / mape_count) 
        else:
            mape = torch.tensor(0.0).to(mae_total.device)

        epsilon = 1e-8
        total_ss = sum_y_squared - (sum_y ** 2) / total_samples
        r2_per_node = 1 - (sum_residual_squared / (total_ss + epsilon))
        avg_r2 = r2_per_node.mean()

        total_data_time = total_inference_time / total_samples
        avg_data_time_ms = total_data_time * 1000

        # 计算参数量 M
        total_params = sum(p.numel() for p in model.parameters())
        total_params_m = total_params / 1e6

        # ================== 构建纯净版 9 项指标 ==================
        final_metrics = {
            'MAE': float(mae_per_node.mean().item()),
            'RMSE': float(rmse_per_node),
            'MAPE': float(mape.item()),
            'R2': float(avg_r2.item()),
            'Total_Inference_Time(s)': float(total_inference_time),
            'Avg_Inference_Time_per_Sample(ms)': float(avg_data_time_ms),
            'Total_Train_Time(s)': float(total_train_time),
            'Avg_Epoch_Train_Time(s)': float(avg_epoch_time),
            'Total_Parameters(M)': float(total_params_m)
        }

        # 打印到控制台，不含任何冗余信息
        logger.info("") # 换行
        for k, v in final_metrics.items():
            logger.info(f"{k}: {v:.6f}")

        # 将文件也同步写入
        result_dir = os.path.join(args.log_dir, 'results')
        if not os.path.exists(result_dir): 
            os.makedirs(result_dir)
        with open(os.path.join(result_dir, "metrics_final.txt"), 'w', encoding='utf-8') as f:
            for k, v in final_metrics.items():
                f.write(f"{k}: {v:.6f}\n")

        y_true = torch.cat(all_y_true, dim=0)[:args.test_len]  
        y_pred = torch.cat(all_y_pred, dim=0)[:args.test_len]  

        np.save(os.path.join(args.log_dir, 'true.npy'), y_true.cpu().numpy())
        np.save(os.path.join(args.log_dir, f'pred_{model_name}.npy'), y_pred.cpu().numpy())  

        # 保留底层的 key，防止 run.py 报 KeyError
        return {
            'total_inference_time': final_metrics['Total_Inference_Time(s)'],
            'avg_data_time_ms': final_metrics['Avg_Inference_Time_per_Sample(ms)'],
            'average_mae': final_metrics['MAE'],
            'average_rmse': final_metrics['RMSE'],
            'average_mape': final_metrics['MAPE'],
            'average_r2': final_metrics['R2']
        }