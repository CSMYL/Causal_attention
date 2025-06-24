import numpy as np
import torch
import torch.nn as nn

class UciEmbedding(nn.Module):
    ''' simplified version for ALL numerial features '''
    def __init__(self, nfeat, nemb):
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros(nfeat, nemb))  # F×E
        nn.init.xavier_uniform_(self.embedding)

    def forward(self, x):
        """
        :param x:   FloatTensor B×F
        :return:    embeddings B×F×E
        """
        return torch.einsum('bf,fe->bfe', x, self.embedding)    # B×F×E

class Embedding(nn.Module):
    def __init__(self, nfeat, nemb):
        super().__init__()
        self.embedding = nn.Embedding(nfeat, nemb)
        nn.init.xavier_uniform_(self.embedding.weight)

    def forward(self, x):
        """
        :param x:   {'ids': LongTensor B×F, 'vals': FloatTensor B×F}
        :return:    embeddings B×F×E
        """
        emb = self.embedding(x['ids'])                      # B×F×E
        return emb * x['vals'].unsqueeze(2)                # B×F×E

class Linear(nn.Module):
    def __init__(self, nfeat):
        super().__init__()
        self.weight = nn.Embedding(nfeat, 1)
        self.bias = nn.Parameter(torch.zeros((1,)))

    def forward(self, x):
        """
        :param x:   {'ids': LongTensor B×F, 'vals': FloatTensor B×F}
        :return:    linear transform of x  -> B
        """
        linear = self.weight(x['ids']).squeeze(2) * x['vals']  # B×F
        return torch.sum(linear, dim=1) + self.bias           # B

# =====================
# 解码层：用于参数共享时的embedding反向映射
# =====================
class DecodingEmbedding(nn.Module):
    """
    解码层：共享参数时，使用编码器embedding的转置作为输出层权重。
    """
    def __init__(self, encoder_embedding, num_classes_dict, cat_idx):
        super().__init__()
        self.embedding = encoder_embedding.embedding  # nn.Embedding实例
        self.num_classes_dict = num_classes_dict
        self.cat_idx = cat_idx

    def forward(self, x):
        # x: [B, F, D]，输出: 每个特征对应其类别数的输出
        # 对每个特征分别进行解码
        B, F, D = x.shape
        outputs = []
        for i, idx in enumerate(self.cat_idx):
            # 获取当前特征的类别数
            n_class = self.num_classes_dict.get(idx.item(), 10)
            # 对当前特征进行线性变换
            out = torch.matmul(x[:, i, :], self.embedding.weight[:n_class, :].T)  # [B, n_class]
            outputs.append(out)
        return outputs

class DecodingUciEmbedding(nn.Module):
    """
    解码层：共享参数时，使用编码器UciEmbedding的参数转置作为输出层权重。
    """
    def __init__(self, encoder_embedding):
        super().__init__()
        self.embedding = encoder_embedding.embedding  # nn.Parameter [F, D]

    def forward(self, x):
        # x: [B, F, D]，输出: [B, F]
        # 用embedding.T作为线性层权重
        # 对每个特征分别进行解码
        B, F, D = x.shape
        outputs = []
        for i in range(F):
            # 对每个特征进行线性变换
            out = torch.matmul(x[:, i, :], self.embedding[i:i+1, :].T)  # [B, 1]
            outputs.append(out.squeeze(-1))  # [B]
        return torch.stack(outputs, dim=1)  # [B, F]