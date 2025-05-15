import torch
import torch.nn as nn
import torch.nn.functional as F
from embedding_layers import Embedding, UciEmbedding

class MaskedTransformerBlock(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.layernorm1 = nn.LayerNorm(d_model)
        self.layernorm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x, mask):
        # Self-attention with mask
        Q = K = V = x  # [B, F, D]
        scores = torch.matmul(Q, K.transpose(1, 2)) / (Q.size(-1) ** 0.5)  # [B, F, F]
        scores = scores * mask  # apply soft mask (sigmoid(mask_logits))
        attn_weights = F.softmax(scores, dim=-1)
        attended = torch.matmul(attn_weights, V)  # [B, F, D]

        # Residual + Norm
        x = self.layernorm1(x + self.dropout(attended))

        # FFN
        ffn_out = self.ffn(x)
        x = self.layernorm2(x + ffn_out)

        return x


class MaskedReconstructTransformer(nn.Module):
    def __init__(self, v, num_classes_dict, d_model=64, dropout=0.1):
        super().__init__()
        self.v = v
        self.num_features = len(v)
        self.cont_idx = (v == 0).nonzero(as_tuple=True)[0]
        self.cat_idx = (v == 1).nonzero(as_tuple=True)[0]
        self.num_cont = len(self.cont_idx)
        self.num_cat = len(self.cat_idx)
        self.num_classes_dict = num_classes_dict

        self.cont_embedding = UciEmbedding(self.num_cont, d_model)
        self.cat_embedding = Embedding(nfeat=1000, nemb=d_model)

        self.mask_logits = nn.Parameter(torch.randn(self.num_features, self.num_features))

        self.encoder = MaskedTransformerBlock(d_model=d_model, dropout=dropout)

        self.reconstruct_heads = nn.ModuleList()
        for i in range(self.num_features):
            if v[i] == 0:
                self.reconstruct_heads.append(nn.Linear(d_model, 1))
            else:
                n_class = num_classes_dict.get(i.item(), 10)
                self.reconstruct_heads.append(nn.Linear(d_model, n_class))

    def forward(self, x):  # x: Tensor [B, F]
        B, F = x.shape
        x_cont = x[:, self.cont_idx]
        x_cat = x[:, self.cat_idx]
        x_cat_ids = x_cat.long()
        x_cat_vals = torch.ones_like(x_cat, dtype=torch.float32)

        cont_embed = self.cont_embedding(x_cont)
        cat_embed = self.cat_embedding({'ids': x_cat_ids, 'vals': x_cat_vals})

        feat_embed = [None] * F
        for i, idx in enumerate(self.cont_idx): feat_embed[idx] = cont_embed[:, i]
        for i, idx in enumerate(self.cat_idx): feat_embed[idx] = cat_embed[:, i]
        feats = torch.stack(feat_embed, dim=1)  # [B, F, D]

        soft_mask = torch.sigmoid(self.mask_logits)  # [F, F]
        mask = soft_mask.unsqueeze(0).expand(B, -1, -1)  # [B, F, F]

        encoded = self.encoder(feats, mask)  # [B, F, D]

        outputs = [self.reconstruct_heads[i](encoded[:, i]) for i in range(F)]
        return outputs, soft_mask