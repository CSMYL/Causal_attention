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