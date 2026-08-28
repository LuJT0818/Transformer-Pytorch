import copy
import math

import torch
from torch import nn, clone
from torch.autograd import Variable
from torch.nn import functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Embeddings(nn.Module):
    """
    词嵌入层：将分词结果转换为词嵌入词向量
    (batch_size, seq_len, vocab) → (batch_size, seq_len, d_model)
    """
    def __init__(self, d_model, vocab):
        # 初始化方法，传入模型的维度和词汇表的大小
        super().__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model
    def forward(self, x):
        """
        前向传播方法，传入输入x
        x: (batch_size, seq_len, vocab)
        return: (batch_size, seq_len, d_model)
        输出乘以sqrt(d_model),使嵌入向量的量级与后续编码在同一尺度，稳定训练、加快收敛
        """
        return self.lut(x) * math.sqrt(self.d_model)

class PositionalEncoding(nn.Module):
    """
    位置编码层:为输入的词嵌入向量添加位置信息
    通过正弦/余弦函数相关运算得到位置编码向量(batch_size, seq_len, d_model)
    再将位置编码向量与词嵌入向量逐元素相加，得到最终的输入向量(batch_size, seq_len, d_model)
    """
    def __init__(self, d_model, dropout, max_len = 5000):
        super().__init__()
        # dropout: 随机失活的概率
        self.dropout = dropout

        pe = torch.zeros(max_len, d_model, device=DEVICE) # print(pe): (max_len, d_model)
        position = torch.arange(0, max_len, device=DEVICE).unsqueeze(1) # print(position): (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2, device=DEVICE) * (-math.log(10000.0) / d_model))
        # torch.arange(0, d_model, 2) 生成从0到d_model的偶数索引
        '''
        演示了如何通过指数运算和三角函数运算得到位置编码向量的元素值
        e^{2i \times \frac{-\ln 10000}{d}} \\
        (e^{-\ln 10000})^{\frac{2i}{d}}\\
        (\frac{1}{10000})^{\frac{2i}{d}}\\
        \frac{1}{10000^{\frac{2i}{d}}}
        '''
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # 加一个batch_size维度，(max_len, d_model) → (batch_size = 1, max_len, d_model)
        pe = pe.unsqueeze(0)
        # 注册位置编码向量为缓冲区，使其不参与训练优化过程
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        x : (batch_size, seq_len, d_model)
        pe: (1, max_len, d_model)
        x + pe : 将位置编码向量与输入的词嵌入向量(x)的维度对齐,(1, max_len, d_model)→(1, seq_len, d_model)
        pe的一维会在batch_size维度上广播，(1, seq_len, d_model) → (batch_size, seq_len, d_model)
        """
        x = x + Variable(self.pe[:, :x.size(1)], requires_grad=False)
        # 为什么要Variable: 使位置编码向量不参与梯度计算，即不参与训练优化过程
        return self.dropout(x)

def attention(query, key, value, mask=None, dropout=None):
    """
    attention机制
    query, key, value: (batch_size, seq_len, d_k)
    mask: (batch_size, seq_len, seq_len)
    dropout: 随机失活的概率
    """
    # 取query.size = (batch_size, seq_len, d_k)的最后一个维度d_k
    d_k = query.size(-1)
    '''
    计算注意力分数: Q * K^T / sqrt(d_k)
    torch.matmul 支持广播，但两个输入的最后两个维度必须满足矩阵乘法的维度要求。
    key.transpose(-2, -1): (batch_size, seq_len, d_k) → (batch_size, d_k, seq_len)
    (batch_size, seq_len, d_k) * (batch_size, d_k, seq_len) → (batch_size, seq_len, seq_len)
    '''
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    '''
    mask是可广播为scores的形状的张量,一般为(1, seq_len, seq_len) → (batch_size, seq_len, seq_len)
    scores.masked_fill(mask, value)表示将mask == True对应位置的scores中的值设为value
    '''
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    # 对scores矩阵最后一维进行softmax运算，
    p_attn = F.softmax(scores, dim=-1)
    # dropout正则化
    if dropout is not None:
        p_attn = dropout(p_attn)
    '''
    将注意力分数矩阵p_attn与value矩阵相乘，得到最终的输出矩阵
    (batch_size, seq_len, seq_len) * (batch_size, seq_len, d_k) → (batch_size, seq_len, d_k)
    返回输出矩阵和注意力分数矩阵
    '''
    return torch.matmul(p_attn, value), p_attn

def clones(module, N):
    # 复制N个module，返回一个ModuleList
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout = 0.1):
        super().__init__()
        '''
        由此可见，预先设置的
        '''
        assert d_model % h == 0

        self.d_k = d_model // h
        self.h = h # number of heads
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1)    # Add another dimension(batch_size) to mask
        # query的第一个维度为batch_size
        nbatches = query.size(0)
        query, key, value = [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
                             for l, x in zip(self.linears, (query, key, value))]
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)

class LayerNorm(nn.Module):
    def __init__(self, features, eps = 1e-6):
        super().__init__()
        # 初始化α为1，β为0
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True) #
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / torch.sqrt(std ** 2 + self.eps) + self.b_2

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))

class SublayerConnection(nn.Module):
    '''
    SublayConnection的作用是把Multi-Head Attention和Feed Forward层连在一起
    每一层输出之后都要先做LayerNorm再残差连接
    '''
    def __init__(self, size, dropout):
        super().__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)
    '''
    sublayer参数是SublayerConnection类中的核心组件
    它代表了Transformer中的具体处理层，通过这种设计实现了代码的模块化和灵活性
    '''
    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))