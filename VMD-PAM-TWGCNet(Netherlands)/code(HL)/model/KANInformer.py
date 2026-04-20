import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from math import sqrt
from kan import KAN  # 确保你的环境里已经安装了 pykan

# ==========================================
# 0. 完整复现: CycleNet (周期残差组件)
# ==========================================
class CycleNet(nn.Module):
    def __init__(self, W=24, D=1):
        super(CycleNet, self).__init__()
        self.W = W
        self.D = D
        # 完全复现原作者的周期队列矩阵
        self.cycleQueue = nn.Parameter(torch.zeros(W, D))
        # 自适应 Batch 映射层（替代原作者不支持 Batch 的写死索引）
        self.adaptive_mapper = nn.Linear(D, W)

    def forward(self, x_last_step):
        # x_last_step: [Batch, D]
        # 计算当前样本在 W 周期中的权重分布
        cycle_weights = F.softmax(self.adaptive_mapper(x_last_step), dim=-1) # [Batch, W]
        # 提取周期残差
        cycle_res = torch.matmul(cycle_weights, self.cycleQueue) # [Batch, D]
        return cycle_res

# ==========================================
# 1. 各种 Mask 机制
# ==========================================
class TriangularCausalMask():
    def __init__(self, B, L, gau=False, device="cpu"):
        if gau:
            mask_shape = [B, L, L]
        else:
            mask_shape = [B, 1, L, L]
        with torch.no_grad():
            self._mask = torch.triu(torch.ones(mask_shape, dtype=torch.bool), diagonal=1).to(device)
    @property
    def mask(self):
        return self._mask

class ProbMask():
    def __init__(self, B, H, L, index, scores, device="cpu"):
        _mask = torch.ones(L, scores.shape[-1], dtype=torch.bool).to(device).triu(1)
        _mask_ex = _mask[None, None, :].expand(B, H, L, scores.shape[-1])
        indicator = _mask_ex[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], index, :].to(device)
        self._mask = indicator.view(scores.shape).to(device)
    @property
    def mask(self):
        return self._mask

# ==========================================
# 2. Embedding 嵌入层
# ==========================================
class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    def forward(self, x):
        return self.pe[:, :x.size(1)]

class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model, kernel_size=3, padding=padding, padding_mode='circular')
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x

class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()
        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False
        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)
        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)
    def forward(self, x):
        return self.emb(x).detach()

class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='fixed', freq='h'):
        super(TemporalEmbedding, self).__init__()
        minute_size, hour_size, weekday_size, day_size, month_size = 4, 24, 7, 32, 13
        self.freq = freq
        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding
        if self.freq == 't': self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)
    def forward(self, x):
        x = x.long()
        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(self, 'minute_embed') else 0.
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])
        return hour_x + weekday_x + day_x + month_x + minute_x

class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='timeF', freq='h'):
        super(TimeFeatureEmbedding, self).__init__()
        freq_map = {'h': 4, 't': 5, 's': 6, 'm': 1, 'a': 1, 'w': 2, 'd': 3, 'b': 3, "10min": 3}
        d_inp = freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model)
    def forward(self, x):
        return self.embed(x)

class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding, self).__init__()
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type, freq=freq) if embed_type != 'timeF' else TimeFeatureEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)
        self.dropout = nn.Dropout(p=dropout)
    def forward(self, x, x_mark=None):
        x = self.value_embedding(x) + self.position_embedding(x)
        if x_mark is not None: x = x + self.temporal_embedding(x_mark)
        return self.dropout(x)

# ==========================================
# 3. 注意力机制
# ==========================================
class FullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
    def forward(self, queries, keys, values, attn_mask):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        if self.mask_flag and attn_mask is not None: scores.masked_fill_(attn_mask.mask, -np.inf)
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)
        return (V.contiguous(), A) if self.output_attention else (V.contiguous(), None)

class ProbAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(ProbAttention, self).__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
    def _prob_QK(self, Q, K, sample_k, n_top):
        B, H, L_K, E = K.shape
        _, _, L_Q, _ = Q.shape
        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)
        index_sample = torch.randint(L_K, (L_Q, sample_k))
        K_sample = K_expand[:, :, torch.arange(L_Q).unsqueeze(1), index_sample, :]
        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze(-2)
        M = Q_K_sample.max(-1)[0] - torch.div(Q_K_sample.sum(-1), L_K)
        M_top = M.topk(n_top, sorted=False)[1]
        Q_reduce = Q[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], M_top, :]
        Q_K = torch.matmul(Q_reduce, K.transpose(-2, -1))
        return Q_K, M_top
    def _get_initial_context(self, V, L_Q):
        B, H, L_V, D = V.shape
        if not self.mask_flag:
            V_sum = V.mean(dim=-2)
            contex = V_sum.unsqueeze(-2).expand(B, H, L_Q, V_sum.shape[-1]).clone()
        else:
            contex = V.cumsum(dim=-2)
        return contex
    def _update_context(self, context_in, V, scores, index, L_Q, attn_mask):
        B, H, L_V, D = V.shape
        if self.mask_flag:
            attn_mask = ProbMask(B, H, L_Q, index, scores, device=V.device)
            scores.masked_fill_(attn_mask.mask, -np.inf)
        attn = torch.softmax(scores, dim=-1)
        context_in[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], index, :] = torch.matmul(attn, V).type_as(context_in)
        if self.output_attention:
            attns = (torch.ones([B, H, L_V, L_V]) / L_V).type_as(attn).to(attn.device)
            attns[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], index, :] = attn
            return (context_in, attns)
        return (context_in, None)
    def forward(self, queries, keys, values, attn_mask):
        B, L_Q, H, D = queries.shape
        _, L_K, _, _ = keys.shape
        queries, keys, values = queries.transpose(2, 1), keys.transpose(2, 1), values.transpose(2, 1)
        U_part = self.factor * np.ceil(np.log(L_K)).astype('int').item()
        u = self.factor * np.ceil(np.log(L_Q)).astype('int').item()
        U_part, u = min(U_part, L_K), min(u, L_Q)
        scores_top, index = self._prob_QK(queries, keys, sample_k=U_part, n_top=u)
        scale = self.scale or 1. / sqrt(D)
        if scale is not None: scores_top = scores_top * scale
        context = self._get_initial_context(values, L_Q)
        context, attn = self._update_context(context, values, scores_top, index, L_Q, attn_mask)
        return context.transpose(2, 1).contiguous(), attn

class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None, mix=False):
        super(AttentionLayer, self).__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads
        self.mix = mix
    def forward(self, queries, keys, values, attn_mask):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        out, attn = self.inner_attention(queries, keys, values, attn_mask)
        if self.mix: out = out.transpose(2, 1).contiguous()
        out = out.view(B, L, -1)
        return self.out_projection(out), attn

class ConvLayer(nn.Module):
    def __init__(self, c_in):
        super(ConvLayer, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.downConv = nn.Conv1d(in_channels=c_in, out_channels=c_in, kernel_size=3, padding=padding, padding_mode='circular')
        self.norm = nn.BatchNorm1d(c_in)
        self.activation = nn.ELU()
        self.maxPool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
    def forward(self, x):
        x = self.downConv(x.permute(0, 2, 1))
        x = self.norm(x)
        x = self.activation(x)
        x = self.maxPool(x)
        x = x.transpose(1, 2)
        return x

# ==========================================
# 4. KAN-based Encoder & Decoder Layers (防卡死极速优化版)
# ==========================================
class KANEncoderLayer(nn.Module):
    def __init__(self, attention, d_model, seq_len, d_ff=None, dropout=0.1, activation="relu", device="cuda:0"):
        super(KANEncoderLayer, self).__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.attention = attention
        self.conv = KAN(width=[d_model, 20, d_model], grid=5, k=3).to(device)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x, attn_mask=None):
        new_x, attn = self.attention(x, x, x, attn_mask=attn_mask)
        x = x + self.dropout(new_x)
        y = x = self.norm1(x)
        B, L, D = y.shape
        y = y.reshape(B * L, D) 
        y = self.conv(y)
        y = self.dropout(y.reshape(B, L, D))
        return self.norm2(x + y), attn

class Encoder(nn.Module):
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer
    def forward(self, x, attn_mask=None):
        attns = []
        if self.conv_layers is not None:
            for attn_layer, conv_layer in zip(self.attn_layers, self.conv_layers):
                x, attn = attn_layer(x, attn_mask=attn_mask)
                x = conv_layer(x)
                attns.append(attn)
            x, attn = self.attn_layers[-1](x, attn_mask=attn_mask)
            attns.append(attn)
        else:
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask)
                attns.append(attn)
        if self.norm is not None:
            x = self.norm(x)
        return x, attns

class KANDecoderLayer(nn.Module):
    def __init__(self, self_attention, cross_attention, d_model, dec_len, d_ff=None, dropout=0.1, activation="relu", device="cuda:0"):
        super(KANDecoderLayer, self).__init__()
        self.dec_len = dec_len
        self.d_model = d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv = KAN(width=[d_model, 20, d_model], grid=5, k=3).to(device)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x, cross, x_mask=None, cross_mask=None):
        x = x + self.dropout(self.self_attention(x, x, x, attn_mask=x_mask)[0])
        x = self.norm1(x)
        x = x + self.dropout(self.cross_attention(x, cross, cross, attn_mask=cross_mask)[0])
        y = x = self.norm2(x)
        B, L, D = y.shape
        y = y.reshape(B * L, D)
        y = self.conv(y)
        y = self.dropout(y.reshape(B, L, D))
        return self.norm3(x + y)

class Decoder(nn.Module):
    def __init__(self, layers, norm_layer=None):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
    def forward(self, x, cross, x_mask=None, cross_mask=None):
        for layer in self.layers:
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask)
        if self.norm is not None:
            x = self.norm(x)
        return x

# ==========================================
# 5. 主网络: KANInformer (完整集成 CycleNet)
# ==========================================
class KANInformer(nn.Module):
    def __init__(self, 
                 enc_in,           # 输入特征维度
                 seq_len=7,        # 输入序列长度
                 dec_in=None,      # Decoder 输入特征维度
                 c_out=None,       # 输出维度
                 d_model=64,       # 模型维度
                 n_heads=8,        # 注意力头数
                 e_layers=1,       # Encoder 层数
                 d_layers=1,       # Decoder 层数
                 d_ff=2048,        # 全连接维度
                 factor=5,         # ProbSparse attention factor
                 dropout=0.0,      # Dropout 率
                 attn='prob',      # 注意力类型 ('prob' 或 'full')
                 embed='timeF',    # 编码类型
                 freq='h',         # 时间频率
                 activation='gelu',
                 distil=True,      # 是否在 Encoder 中使用卷积池化下采样
                 mix=True,         # Decoder 是否 mix attention
                 output_attention=False,
                 device='cuda:0'): # 接受外部传入的 device
        
        super(KANInformer, self).__init__()
        self.device = device
        self.enc_in = enc_in
        self.dec_in = dec_in if dec_in is not None else enc_in
        self.c_out = c_out if c_out is not None else enc_in
        self.seq_len = seq_len
        self.dec_len = seq_len - 1 
        self.output_attention = output_attention
        
        # 【新增】：完全集成原作者的 CycleNet (自适应版)
        self.cycle_net = CycleNet(W=24, D=self.c_out).to(self.device)
        
        # 嵌入层
        self.enc_embedding = DataEmbedding(self.enc_in, d_model, embed, freq, dropout)
        self.dec_embedding = DataEmbedding(self.dec_in, d_model, embed, freq, dropout)
        Attn = ProbAttention if attn == 'prob' else FullAttention
        
        # Encoder & Decoder
        self.encoder = Encoder(
            [KANEncoderLayer(AttentionLayer(Attn(False, factor, attention_dropout=dropout, output_attention=output_attention),
                             d_model, n_heads, mix=False), d_model, seq_len=self.seq_len, d_ff=d_ff, dropout=dropout, activation=activation, device=self.device) for _ in range(e_layers)],
            [ConvLayer(d_model) for _ in range(e_layers - 1)] if distil and e_layers > 1 else None,
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        self.decoder = Decoder(
            [KANDecoderLayer(AttentionLayer(Attn(True, factor, attention_dropout=dropout, output_attention=False), d_model, n_heads, mix=mix),
                             AttentionLayer(FullAttention(False, factor, attention_dropout=dropout, output_attention=False), d_model, n_heads, mix=False),
                             d_model, dec_len=self.dec_len, d_ff=d_ff, dropout=dropout, activation=activation, device=self.device) for _ in range(d_layers)],
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        self.output_linear = nn.Linear(d_model, self.c_out)

    def _generate_square_subsequent_mask(self, sz, device):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask.to(device)

    def forward(self, x_enc, x_mark_enc=None, x_mark_dec=None):
        current_device = x_enc.device
        tgt = x_enc[:, 1:, :] 
        
        # --- 1. Encoder 编码 ---
        src = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, _ = self.encoder(src, attn_mask=None)
        
        # --- 2. Decoder 解码 ---
        tgt_emb = self.dec_embedding(tgt, x_mark_dec)
        dec_mask = self._generate_square_subsequent_mask(tgt.size(1), current_device)
        dec_out = self.decoder(tgt_emb, enc_out, cross_mask=None, x_mask=dec_mask)
        
        # --- 3. KANInformer 主体预测结果 ---
        out = self.output_linear(dec_out)
        out = out[:, -1, :] # [Batch, c_out]
        
        # --- 4. CycleNet 周期残差补偿 ---
        # 提取历史序列的最后一步特征（假设目标预测变量在最前面 c_out 个维度）
        last_step_features = x_enc[:, -1, 0:self.c_out] 
        cycle_res = self.cycle_net(last_step_features)
        
        # 最终输出 = 主体预测 + 周期补偿
        final_out = out + cycle_res
        
        return final_out