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
    query, key, value: (batch_size, h, seq_len, d_k)
    mask: (batch_size, h, seq_len, seq_len)
    dropout: 随机失活的概率
    """
    # 取query.size = (batch_size, h, seq_len, d_k)的最后一个维度d_k
    d_k = query.size(-1)
    '''
    计算注意力分数: Q * K^T / sqrt(d_k)
    torch.matmul 支持广播，但两个输入的最后两个维度必须满足矩阵乘法的维度要求。
    key.transpose(-2, -1): (batch_size, h, seq_len, d_k) → (batch_size, h, d_k, seq_len)
    (batch_size, h, seq_len, d_k) * (batch_size, h, d_k, seq_len) → (batch_size, h, seq_len, seq_len)
    '''
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    '''
    mask是可广播为scores的形状的张量,一般为(batch_size = 1, head = 1, seq_len, seq_len) → (batch_size, head, seq_len, seq_len)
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
        由此可见，预先设置的d_model为多头注意力的总维度,在论文中设置为512
        d_k为单头注意力的维度,即d_model除以头数h
        '''
        # assert断言用于防止程序运行时错误
        assert d_model % h == 0

        self.d_k = d_model // h
        self.h = h # number of heads
        # 4个线性层，分别用于Q、K、V的权重模型，以及最终的输出线性层
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        """
        mask是表示掩码的多维张量
        通过mask.unsqueeze(1)增加一个head维度,使维度匹配
        mask: (batch_size, seq_len, seq_len) → (batch_size, head, seq_len, seq_len)
        """
        if mask is not None:
            mask = mask.unsqueeze(1)
        # query的第一个维度为batch_size
        nbatches = query.size(0)
        '''
        传入的query, key, value实际上应为词嵌入向量，通过Q,K,V权重模型进行线性变换得到query, key, value
        在论文中,将d = d_k = d_model = 512
        x : (batch_size, seq_len, d_model) → query, key, value : (batch_size, seq_len, d_model)
        此时的向量大小是多个头的向量大小,即(batch_size, seq_len, h * d_k)
        而后通过view(nbatches, -1, self.h, self.d_k)增加一个head维度,即(batch_size, seq_len, h, d_k)
        最后通过transpose(1, 2)将seq_len维度和head维度交换位置,即(batch_size, h, seq_len, d_k)
        '''
        query, key, value = [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
                             for l, x in zip(self.linears, (query, key, value))]
        '''
        在attention函数中，A = softmax(Q * K^T / sqrt(d_k))得到注意力分数矩阵
        A * V得到最终的输出矩阵
        '''
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)
        '''
        x = output: (batch_size, h, seq_len, d_k) → (batch_size, seq_len, h, d_k) → (batch_size, seq_len, d_model = h * d_k)
        '''
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)

class LayerNorm(nn.Module):
    """
    LayerNorm层，对输入进行层归一化处理，使输入的均值为0，方差为1
    """
    def __init__(self, features, eps = 1e-6):
        super().__init__()
        # 初始化α为1，β为0
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True) # 计算x最后一维的均值，keepdim表示是否保留该维度
        std = x.std(-1, keepdim=True)
        # sqrt(std ** 2 + self.eps)防止标准差为0导致除0错误
        # a * b: 元素级乘法,矩阵对应位置元素相乘
        return self.a_2 * (x - mean) / torch.sqrt(std ** 2 + self.eps) + self.b_2

class PositionwiseFeedForward(nn.Module):
    """
    PositionwiseFeedForward层，前馈神经网络
    对输入进行前馈全连接操作
    将512升维到2048，使得输入数据可以完成更加丰富的特征表达和运算
    中间通过ReLU激活函数引入非线性，从而可以使模型拟合出更加复杂的关系。
    最后通过一个线性层将2048降维到512，得到最终的输出
    """
    def __init__(self, d_model, d_ff, dropout = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))

class SublayerConnection(nn.Module):
    '''
    SublayerConnection的作用是把Multi-Head Attention和Feed Forward层连在一起
    统一在该类中做归一化和残差连接
    '''
    def __init__(self, size, dropout):
        super().__init__()
        # 传入size 应为表示(batch_size, seq_len, d_model)形状的列表
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)
    '''
    sublayer参数是SublayerConnection类中的核心组件
    它代表了Transformer中的具体处理层，通过这种设计实现了代码的模块化和灵活性
    '''
    def forward(self, x, sublayer):
        '''
        sublayer: 表示Multi-Head Attention或Feed Forward层
        注意残差连接和层归一化的顺序
        '''
        return x + self.dropout(sublayer(self.norm(x)))

class EncoderLayer(nn.Module):
    '''
    一个EncoderLayer包含两个子层,分别为Multi-Head Attention和Feed Forward层
    '''
    def __init__(self, size, self_attn, feed_forward, dropout):
        super().__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        self.size = size
    def forward(self, x, mask):
        # 为什么要加lambda x? 因为sublayer需要传入一个函数，而self.self_attn(x, x, x, mask)是一个计算过程，需要一个函数来包装
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)

class Encoder(nn.Module):
    def __init__(self, layer, N):
        """
        layer: 表示EncoderLayer
        N: 表示EncoderLayer的个数
        """
        super().__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)
    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class DecoderLayer(nn.Module):
    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super().__init__()
        self.size = size
        # 自注意力
        self.self_attn =  self_attn
        # 交叉注意力
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        # memory: 表示Encoder的输出,用于Decoder的交叉注意力机制
        m = memory
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        # 交叉注意力: K，V来自Encoder的输出， Q来自Decoder的输出
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)

class Decoder(nn.Module):
    def __init__(self, layer, N):
        super().__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)
    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)

class Generator(nn.Module):
    def __init__(self, d_model, vocab):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab)
    def forward(self, x):
        return F.logsigmoid(self.proj(x), dim=-1)

class Transformer(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator
    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)
    def decode(self, memory, src_mask, tgt, tgt_mask):
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)
    def forward(self, src, tgt, src_mask, tgt_mask):
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)

def make_model(src_vocab, tgt_vocab, N = 6, d_model = 512, d_ff = 2048, h = 8, dropout = 0.1):
    c = copy.deepcopy
    # 多头注意力层
    attn = MultiHeadedAttention(h, d_model, dropout).to(DEVICE)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout).to(DEVICE)
    position = PositionalEncoding(d_model, dropout).to(DEVICE)

    model = Transformer(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout).to(DEVICE), N).to(DEVICE),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout).to(DEVICE), N).to(DEVICE),
        nn.Sequential(Embeddings(d_model, src_vocab).to(DEVICE), c(position)),
        nn.Sequential(Embeddings(d_model, tgt_vocab).to(DEVICE), c(position)),
        Generator(d_model, tgt_vocab).to(DEVICE)
    )
    # 对模型中的权重矩阵进行参数初始化，使用Xavier初始化方法
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return model.to(DEVICE)