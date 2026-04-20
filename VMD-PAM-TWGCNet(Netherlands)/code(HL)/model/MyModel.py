
import torch.nn as nn
import torch
import math
from torch.autograd import Variable
from fightingcv_attention.attention.ExternalAttention import ExternalAttention
import torch.nn.functional as F
from torch.nn.utils import weight_norm





def conv_init(conv):
    nn.init.kaiming_normal_(conv.weight, mode='fan_out')
    nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)


class unit_tcn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super(unit_tcn, self).__init__()

        pad = int((kernel_size - 1) / 2)

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, 1), padding=(pad, 0), stride=(stride, 1))
        self.bn = nn.BatchNorm2d(out_channels)

        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x
    

def conv_branch_init(conv, branches):
    weight = conv.weight
    n = weight.size(0)
    k1 = weight.size(1)
    k2 = weight.size(2)
    nn.init.normal_(weight, mean=0, std=math.sqrt(2. / (n * k1 * k2 * branches)))
    nn.init.constant_(conv.bias, 0)




class TemporalTransformer(nn.Module):
    def __init__(self, input_dim, output_dim, num_heads=4, num_layers=2, dropout=0.1):
        super(TemporalTransformer, self).__init__()
        self.seq_len = 30
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.input_proj = nn.Linear(input_dim, output_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=output_dim,
            nhead=num_heads,

            # dim_feedforward=output_dim*4, 

            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_proj = nn.Linear(output_dim, output_dim)

    def forward(self, x):  # x: [B, C, T, V]
        B, C, T, V = x.shape
        x = x.permute(0, 3, 2, 1).contiguous()  # -> [B, V, T, C]
        x = x.view(B * V, T, C)                 # 合并批次和节点为一个批次项

        x = self.input_proj(x)       # [B*V, T, output_dim]
        x = self.transformer(x)      # [B*V, T, output_dim]
        x = self.output_proj(x)      # [B*V, T, output_dim]

        x = x.view(B, V, T, self.output_dim).permute(0, 3, 2, 1)  # -> [B, output_dim, T, V]
        return x





# ===========================================效果最好==============================================
class unit_gcn(nn.Module):
    def __init__(self, in_channels, out_channels, device='cuda:0'):
        super(unit_gcn, self).__init__()

        self.device = device  # ✅ 存储设备信息
        self.conv = nn.Conv2d(in_channels, out_channels, 1) 
        # self.B = nn.Parameter(torch.zeros(7, 7) + 1e-6)   #-------------------
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.gamma = nn.Parameter(torch.tensor(1e-6))

        # ✅ 直接初始化 self.A 并放到指定设备上
        # self.A = Variable(torch.eye(7).to(self.device), requires_grad=False)   #-------------------

        #-------------------
        corr_matrix = [
            [1.00, 0.84, 0.79, 0.78, 0.88, 0.79, 0.69],
            [0.84, 1.00, 0.74, 0.75, 0.84, 0.80, 0.70],
            [0.79, 0.74, 1.00, 0.85, 0.73, 0.68, 0.57],
            [0.78, 0.75, 0.85, 1.00, 0.74, 0.71, 0.62],
            [0.88, 0.84, 0.73, 0.74, 1.00, 0.80, 0.72],
            [0.79, 0.80, 0.68, 0.71, 0.80, 1.00, 0.79],
            [0.69, 0.70, 0.57, 0.62, 0.72, 0.79, 1.00]
        ]

        # 转换为 PyTorch Tensor
        self.B = Variable(torch.tensor(corr_matrix, dtype=torch.float32).to(self.device))
        #-------------------

        if in_channels != out_channels:
            self.down = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.down = lambda x: x

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)
        bn_init(self.bn, 1e-6)
        conv_branch_init(self.conv, 1)
    # x[64,6,30,7]
    def forward(self, x):
        N, C, T, V = x.size()
        f_in = x.contiguous().view(N, C * T, V)
        # ✅ 这里不再使用 x.get_device()，改用 self.device
        # adj_mat = self.B[:,:] + self.gamma * self.A.to(self.device)    #-------------------------
        adj_mat = self.B[:,:]             #------------------------------
        adj_mat_min = torch.min(adj_mat)
        adj_mat_max = torch.max(adj_mat)
        adj_mat = (adj_mat - adj_mat_min) / (adj_mat_max - adj_mat_min)
        D = Variable(torch.diag(torch.sum(adj_mat, axis=1)), requires_grad=False).to(self.device)
        D_12 = torch.sqrt(torch.inverse(D))
        adj_mat_norm_d12 = torch.matmul(torch.matmul(D_12, adj_mat), D_12)
        y = self.conv(torch.matmul(f_in, adj_mat_norm_d12).view(N, C, T, V))
        y = self.bn(y)
        y += self.down(x)
        y = self.relu(y)
        return y    # y=[64,16,30,7]
# ===========================================效果最好==============================================





# ===========================================效果最好==============================================
class Split_TCN_GCN_Unit(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, seq_len=30, device='cuda:0'):
        super(Split_TCN_GCN_Unit, self).__init__()
        self.device = device

        # TemporalTransformer 接收 [风速(1) + 时间周期(4)] → 共 5 通道
        self.temporal = TemporalTransformer(
            input_dim=9,
            output_dim=mid_channels,  # 输出中间维度
            num_heads=4,
            num_layers=2,
            dropout=0.1
        ).to(device)

        # unit_gcn 接收 [其他特征通道数] → 比如剩下 5 个通道
        self.gcn = unit_gcn(in_channels=10, out_channels=mid_channels, device=device).to(device)

        # 拼接后通道为 2*mid_channels → 送入 tcn
        self.tcn = unit_tcn(in_channels=2 * mid_channels, out_channels=out_channels).to(device)

        # 残差
        if in_channels == out_channels:
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1).to(device)

        self.relu = nn.ReLU()

    def forward(self, x):  # x: [B, C=10, T, V=7]
        B, C, T, V = x.shape

        # 正确划分各类特征
        wind_feat = x[:, 5:10, :, :]      # [B, 1, T, V]
        other_feat = x[:, 0:10, :, :]     # [B, 5, T, V]
        time_feat = x[:, 10:14, :, :]     # [B, 4, T, V]

        
        wind_time = torch.cat([wind_feat, time_feat], dim=1)  # [B, 5, T, V]

        # 2. 送入各自分支
        trans_out = self.temporal(wind_time)  # [B, mid_channels, T, V=1]，注意V=1
        gcn_out = self.gcn(other_feat)        # [B, mid_channels, T, V=7]

        # 3. 拼接并送入 TCN
        fused = torch.cat([trans_out, gcn_out], dim=1)  # [B, 2*mid_channels, T, V]


        # fused = self.relu(fused)

        out = self.tcn(fused)+self.residual(x)
        out = self.relu(out)

        return out  # [B, out_channels, T, V]
# ===========================================效果最好==============================================




















class TGNet(nn.Module):
    def __init__(self, device='cuda:0'):
        super(TGNet, self).__init__()

        self.device = device  # ✅ 存储设备信息
        # ✅ 让所有子模块都转移到设备上

        self.data_bn = nn.BatchNorm1d(14 * 7)  # channels (C) * vertices (V) ###
        self.l1 = Split_TCN_GCN_Unit(14, 32, 64, device=self.device)

        self.conv_reduce_dim = unit_tcn(64, 4, kernel_size=1, stride=1).to(self.device)
        self.fc = nn.Linear(840, 7).to(self.device)  # ✅ 确保 FC 层也在 GPU 上    #T*C*N

        nn.init.normal_(self.fc.weight, 0, math.sqrt(2. / 7))
        bn_init(self.data_bn, 1)

    def forward(self, x):
        N, C, T, V = x.size()
        x = x.permute(0, 3, 1, 2).contiguous().view(N, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, V, C, T).permute(0, 2, 3, 1).contiguous().view(N, C, T, V)

        x = self.l1(x)

        x = self.conv_reduce_dim(x)
        x = x.reshape(x.size(0), -1)  # 替换原view操作
        x = self.fc(x)
        return x

















