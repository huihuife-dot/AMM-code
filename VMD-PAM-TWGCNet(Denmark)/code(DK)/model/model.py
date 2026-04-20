import torch
import torch.nn as nn
import torch.nn.functional as F
# from TimeEncode import TimeEncode














# ================================BVMD-PAM-MyModel=========================================
class Model(nn.Module):
    def __init__(self, device='cuda:0'):
        super(Model, self).__init__()
        self.device = device
        self.input_dim = 14

        from MyModel import TGNet as MyModelTGNet
        self.tgnet = MyModelTGNet(device=device)
        
    def forward(self, _input):
        """
        if time_embedding is true:
            input: X [batch, T, node, feat], X_time [batch, T], Y_time [batch, T]
        else:
            input: X
        """ 
           
        _input, x_time, y_time = _input


        # Use VMD decomposition features, remove wind speed features
        # _input = _input[:, :, :, 1:]  # Remove the first wind speed feature as input
        
        _input = torch.cat([_input[:, :, :, :2], _input[:, :, :, 3:]], dim=3)


        # Step 1: Expand x1 to [192, 30, 7, 4]
        x_time = x_time.unsqueeze(2).expand(-1, -1, 5, -1)  # Or use .repeat(1, 1, 7, 1)

        # y_time = y_time.unsqueeze(2).expand(-1, -1, 7, -1)  # Or use .repeat(1, 1, 7, 1)

        # Step 2: Concatenate along the last dimension
        _input = torch.cat([_input, x_time], dim=-1)  # Equivalent to dim=3
        


        # current_inputs shape: [B, T, N, D]
        # → unit_gcn expects input: [B, D, T, N]
        _input = _input.permute(0, 3, 1, 2).contiguous()  # → [B, C, T, N]

        # y_time = y_time.permute(0, 3, 1, 2).contiguous()  # → [B, C, T, N]
    
        # x_time = x_time.permute(0, 3, 1, 2).contiguous()  # → [B, C, T, N]
        outs = self.tgnet(_input)  # → [B, C', T, N]
        
     
        outs=outs.unsqueeze(1).unsqueeze(3)
     

        return outs
#=================================================================================







 
 # ================================KANInformer =========================================
class KANInformer(nn.Module):
    def __init__(self, device='cuda:0'):
        super().__init__()
        self.device = device

        from KANInformer import KANInformer

      # --- 2. 实例化真正的 KANInformer ---
        self.kan_net = KANInformer(
            enc_in=4,   # 输入的特征数 (比如 14)
            c_out=1,                 # 预测输出特征数 (风速，即 1)
            seq_len=30,    # 历史时间窗口长度 (比如 30)
            d_model=64,              # KANInformer 的隐藏层维度
            n_heads=8,               # 注意力头数
            e_layers=1,              # Encoder 层数
            d_layers=1,              # Decoder 层数 (因为我们只用前向推理单步，1层足矣)
            device=self.device       # 传入设备
        )
        
    def forward(self, _input):
        """
        你的框架输入 _input 是个 tuple: (X, X_TIME, Y_TIME)
        X 的原始形状预计为: [Batch, Time, Node, Feature] -> [B, T, N, C]
        """
        # 1. 拆包你的输入
        _input_data, x_time, y_time = _input

        # (如果你还需要像以前一样截取特征，比如去掉风速特征，可以在这里做)
        # _input_data = _input_data[:, :, :, 1:] 
        
        B, T, N, C = _input_data.shape
        
        # ==========================================
        # 2. 维度转换: 图结构 -> 纯时间序列格式
        # ==========================================
        # 将 N (Node) 维度提前: [B, T, N, C] -> [B, N, T, C]
        x_enc = _input_data.permute(0, 2, 1, 3).contiguous()
        
        # 展平前两个维度，假装这是一个巨大的单节点 Batch: [Batch * Node, Time, Feature]
        # 此时各个节点的数据是物理隔离的，满足审稿人“单节点预测”的要求
        x_enc = x_enc.view(B * N, T, C)
        
        # ==========================================
        # 3. 送入 KANInformer 进行计算
        # ==========================================
        # 输出形状为: [Batch * Node, 1] (因为 c_out=1)
        out = self.kan_net(x_enc)
        
        # ==========================================
        # 4. 转换回你的 Trainer 需要的输出形状
        # ==========================================
        # 重新拆解回独立站点: [B*N, 1] -> [B, N]
        out = out.view(B, N)

        out = out[:, -3:]

        
        # 扩展为 [B, 1, N, 1]，这完美匹配你 Trainer.test 函数里的解包逻辑：
        # if output.dim() == 4: output = output.squeeze(1).squeeze(-1)
        out = out.unsqueeze(1).unsqueeze(3)
        
        return out
#=================================================================================








# ================================VMD-CA-EWT-KANInformer =========================================
class VMD_CA_EWT_KANInformer(nn.Module):
    def __init__(self, device='cuda:0'):
        super().__init__()
        self.device = device

        from KANInformer import KANInformer

      # --- 2. 实例化真正的 KANInformer ---
        self.kan_net = KANInformer(
            enc_in=9,   # 输入的特征数 (比如 14)EWT-
            c_out=1,                 # 预测输出特征数 (风速，即 1)
            seq_len=30,    # 历史时间窗口长度 (比如 30)
            d_model=64,              # KANInformer 的隐藏层维度
            n_heads=8,               # 注意力头数
            e_layers=1,              # Encoder 层数
            d_layers=1,              # Decoder 层数 (因为我们只用前向推理单步，1层足矣)
            device=self.device       # 传入设备
        )
        
    def forward(self, _input):
        """
        你的框架输入 _input 是个 tuple: (X, X_TIME, Y_TIME)
        X 的原始形状预计为: [Batch, Time, Node, Feature] -> [B, T, N, C]
        """
        # 1. 拆包你的输入
        _input_data, x_time, y_time = _input

        # (如果你还需要像以前一样截取特征，比如去掉风速特征，可以在这里做)
        # _input_data = _input_data[:, :, :, 1:] 
        
        B, T, N, C = _input_data.shape
        
        # ==========================================
        # 2. 维度转换: 图结构 -> 纯时间序列格式
        # ==========================================
        # 将 N (Node) 维度提前: [B, T, N, C] -> [B, N, T, C]
        x_enc = _input_data.permute(0, 2, 1, 3).contiguous()
        
        # 展平前两个维度，假装这是一个巨大的单节点 Batch: [Batch * Node, Time, Feature]
        # 此时各个节点的数据是物理隔离的，满足审稿人“单节点预测”的要求
        x_enc = x_enc.view(B * N, T, C)
        
        # ==========================================
        # 3. 送入 KANInformer 进行计算
        # ==========================================
        # 输出形状为: [Batch * Node, 1] (因为 c_out=1)
        out = self.kan_net(x_enc)
        
        # ==========================================
        # 4. 转换回你的 Trainer 需要的输出形状
        # ==========================================
        # 重新拆解回独立站点: [B*N, 1] -> [B, N]
        out = out.view(B, N)

        out = out[:, -3:]
        
        # 扩展为 [B, 1, N, 1]，这完美匹配你 Trainer.test 函数里的解包逻辑：
        # if output.dim() == 4: output = output.squeeze(1).squeeze(-1)
        out = out.unsqueeze(1).unsqueeze(3)
        
        return out
#=================================================================================













# #=================================WeatherGCNet=========================================
class WeatherGCNet(nn.Module):
    def __init__(self, device='cuda:0'):
        super(WeatherGCNet, self).__init__()
        self.device = device
        # WeatherGCNet uses wind dataset (10 features), becomes 14 after adding 4D time features
        self.input_dim = 6

        from WeatherGCNet import WeatherGCNet as WeatherGCNetModel
        self.tgnet = WeatherGCNetModel(device=device)
        
    def forward(self, _input):
        """
        if time_embedding is true:
            input: X [batch, T, node, feat], X_time [batch, T], Y_time [batch, T]
        else:
            input: X
        """
        
 
           
        _input, x_time, y_time = _input




        x_time = x_time.unsqueeze(2).expand(-1, -1, 5, -1)  # Or use .repeat(1, 1, 7, 1)

        # y_time = y_time.unsqueeze(2).expand(-1, -1, 7, -1)  # Or use .repeat(1, 1, 7, 1)

        # Step 2: Concatenate along the last dimension
        _input = torch.cat([_input, x_time], dim=-1)  # Equivalent to dim=3






        _input = _input.permute(0, 3, 1, 2).contiguous()  # → [B, C, T, N]

        # y_time = y_time.permute(0, 3, 1, 2).contiguous()  # → [B, C, T, N]

        # x_time = x_time.permute(0, 3, 1, 2).contiguous()  # → [B, C, T, N]
        outs = self.tgnet(_input)  # → [B, C', T, N]
        

        outs=outs.unsqueeze(1).unsqueeze(3)
     

        return outs
# #=================================================================================






# =================================MGAT=========================================
class MGAT(nn.Module):
    def __init__(self, device='cuda:0'):
        super(MGAT, self).__init__()
        self.device = device
        # MGAT uses wind dataset (6 features), does not concatenate time features
        self.input_dim = 6

        from MGAT import MGAT as MGAT_Model
        self.tgnet = MGAT_Model(device=device)
        
    def forward(self, _input):
        """
        if time_embedding is true:
            input: X [batch, T, node, feat], X_time [batch, T], Y_time [batch, T]
        else:
            input: X
        """
        
 
           
        _input, x_time, y_time = _input


        # Step 1: Expand x1 to [192, 30, 7, 4]
        # x_time = x_time.unsqueeze(2).expand(-1, -1, 7, -1)  # Or use .repeat(1, 1, 7, 1)

        # y_time = y_time.unsqueeze(2).expand(-1, -1, 7, -1)  # Or use .repeat(1, 1, 7, 1)

        # Step 2: Concatenate along the last dimension
        # _input = torch.cat([_input, x_time], dim=-1)  # Equivalent to dim=3
        


        # current_inputs shape: [B, T, N, D]
        # → unit_gcn expects input: [B, D, T, N]
        _input = _input.permute(0, 3, 1, 2).contiguous()  # → [B, C, T, N]

        # y_time = y_time.permute(0, 3, 1, 2).contiguous()  # → [B, C, T, N]

        # x_time = x_time.permute(0, 3, 1, 2).contiguous()  # → [B, C, T, N]
        outs = self.tgnet(_input)  # → [B, C', T, N]
        

        outs=outs.unsqueeze(1).unsqueeze(3)
     

        return outs
#=================================================================================





import torch
import torch.nn as nn
import sys
import os
class PathformerWrapper(nn.Module):
    def __init__(self, device='cuda:0',pred_len=2):
        super(PathformerWrapper, self).__init__()
        self.device = torch.device(device)
        
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        pathformer_dir = os.path.join(curr_dir, 'pathFormer')
        if pathformer_dir not in sys.path:
            sys.path.insert(0, pathformer_dir)

        class Configs:
                def __init__(self):
                    self.layer_nums = 1            # 保持 1 层最稳妥
                    self.num_nodes = 5             # 你的站点数
                    self.seq_len = 30              # 历史步长
                    self.pred_len = pred_len             # 预测步长
                    self.k = 1                     # 极小化 k 防止高频截断
                    
                    # --- 终极核心匹配 ---
                    self.num_experts_list = [4]    # 告诉模型我们需要 4 个专家
                    
                    # 4 个专家必须对应 4 个 patch_size！
                    # 30 的约数：15, 10, 6, 5。这完美契合了原模型的多尺度机制！
                    self.patch_size_list = [[15, 10, 6, 5]] 
                    # --------------------

                    self.d_model = 32              
                    self.d_ff = 64
                    self.residual_connection = True
                    self.revin = True             
                    self.batch_norm = False
                    self.gpu = int(device.split(':')[-1]) if 'cuda' in str(device) else 0

        self.configs = Configs()
        from PathFormer import Model as PathformerModel
        self.model = PathformerModel(self.configs).to(self.device)
        
        # 存储辅助损失
        self.current_balance_loss = torch.tensor(0.0).to(self.device)

    def forward(self, _input):
        x_raw, x_time, y_time = _input
        # 提取风速特征 (索引 2)
        # 确保 x 的维度最后是 5
        # print(x_raw.shape)    #torch.Size([192, 30, 5, 4])
        x = x_raw[:, :, :, 2].to(self.device).float() # [B, 30, 5]

        # 运行模型
        # 由于我们已经在 AMS.py 做了“暴力补齐”，这里即便内部逻辑出错也会被修正
        preds, balance_loss = self.model(x)

        # 业务逻辑：取后 3 个站点
        preds = preds[:, -1:, -3:]

        
        return preds.unsqueeze(3)