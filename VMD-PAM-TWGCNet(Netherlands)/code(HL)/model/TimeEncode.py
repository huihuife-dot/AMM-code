import torch
import torch.nn as nn
import numpy as np




class TimeEncode(nn.Module):
    '''
    2020 ICLR
    '''
    def __init__(self, time_dim, factor=5):
        super(TimeEncode, self).__init__()
        self.time_dim = time_dim
        self.factor = factor
        # (0,9) equally divided time_dim 
        self.basis_freq = nn.Parameter((torch.from_numpy(1 / 10 ** np.linspace(0, 9, time_dim)).float()))
        self.phase = nn.Parameter(torch.zeros(time_dim).float())
    
    def forward(self, ts):
        # ts: [batch, time, node]
        ts = ts.type(torch.FloatTensor).to(ts.device)
        batch_size = ts.size(0)
        seq_len = ts.size(1)
        node_num = ts.size(2)
        ts = ts.view(batch_size, seq_len, node_num, 1)
        map_ts = ts * self.basis_freq.view(1, 1, 1, -1)
        map_ts += self.phase.view(1, 1, 1, -1)
        harmonic = torch.cos(map_ts)

        return harmonic






class time_encoding(nn.Module):
    ''' shift-invariant time encoding kernal

    inputs : [N, max_len]
    Returns: 3d float tensor which includes embedding dimension
    '''
    def __init__(self, time_dim):
        super(time_encoding, self).__init__()

        self.effe_numits = time_dim // 2
        self.time_dim = time_dim

        init_freq_base = np.linspace(0, 9, self.effe_numits).astype(np.float32)
        self.cos_freq_var = nn.Parameter((torch.from_numpy(1 / 10.0 ** init_freq_base).float()), requires_grad=False)
        self.sin_freq_var = nn.Parameter((torch.from_numpy(1 / 10.0 ** init_freq_base).float()), requires_grad=False)

        self.beta_var = nn.Parameter((torch.from_numpy(np.ones(time_dim).astype(np.float32)).float()), requires_grad=False)

    def forward(self, inputs):
        batch_size = inputs.size(0)
        seq_len = inputs.size(1)
        inputs = inputs.type(torch.FloatTensor).to(inputs.device)
        inputs = inputs.view(batch_size, seq_len, 1).repeat(1, 1, self.effe_numits)
        cos_feat = torch.sin(torch.mul(inputs, self.cos_freq_var.view(1, 1, self.effe_numits)))
        sin_feat = torch.cos(torch.mul(inputs, self.sin_freq_var.view(1, 1, self.effe_numits)))

        freq_feat = torch.cat((cos_feat, sin_feat), dim=-1)

        out = torch.mul(freq_feat, self.beta_var.view(1, 1, self.time_dim))
        return out






class Time2Vec(nn.Module):
    def __init__(self, time_dim):
        super(Time2Vec, self).__init__()

        self.time_dim = time_dim
        self.w_0 = nn.Parameter(torch.FloatTensor(1, 1), requires_grad=True)
        self.p_0 = nn.Parameter(torch.FloatTensor(1, 1), requires_grad=True)
        self.W = nn.Parameter(torch.FloatTensor(1, time_dim-1), requires_grad=True)
        self.P = nn.Parameter(torch.FloatTensor(1, time_dim-1), requires_grad=True)
        self.F = torch.sin
    
    def forward(self, inputs):
        """
        inputs [batch, times]
        return [batch, times, dim]
        """
        b_s = inputs.size(0)
        t_s = inputs.size(1)
        # import pdb; pdb.set_trace()
        v1 = self.F(torch.matmul(inputs.view(-1, t_s, 1), self.W) + self.P)
        v0 = torch.matmul(inputs.view(-1, t_s, 1), self.w_0) + self.p_0
        
        return torch.cat([v0, v1], -1)