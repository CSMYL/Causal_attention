import torch
import torch.nn as nn
import torch.nn.functional as F
from .embedding_layers import Embedding, UciEmbedding, DecodingEmbedding, DecodingUciEmbedding
from .mask_generators import MaskGenerator

class MaskedTransformerBlock(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.layernorm1 = nn.LayerNorm(d_model)
        self.layernorm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # 添加QKV的线性映射层
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x, mask):
        # Self-attention with mask
        Q = self.q_proj(x)  # [B, F, D]
        K = self.k_proj(x)  # [B, F, D]
        V = self.v_proj(x)  # [B, F, D]
        
        scores = torch.matmul(Q, K.transpose(1, 2)) / (Q.size(-1) ** 0.5)  # [B, F, F]
        
        # 将对角线元素设置为负无穷
        diag_mask = torch.eye(scores.size(-1), device=scores.device)
        scores = scores.masked_fill(diag_mask.bool(), float('-inf'))
        
        # 先做softmax，再应用mask
        attn_weights = F.softmax(scores, dim=-1)  # 对每一行做softmax
        attn_weights = attn_weights * mask  # apply soft mask after softmax
        
        attended = torch.matmul(attn_weights, V)  # [B, F, D]

        # 去掉残差连接，直接使用注意力输出
        x = self.layernorm1(self.dropout(attended))

        # FFN
        ffn_out = self.ffn(x)
        x = self.layernorm2(ffn_out)  # 这里也去掉残差连接
        x = x + self.dropout(ffn_out)

        return x

class MaskedReconstructTransformer(nn.Module):
    def __init__(self, v, num_classes_dict, d_model=64, dropout=0.1, share_embedding=False, mask_generator=None):
        super().__init__()
        self.v = v
        self.num_features = len(v)
        self.cont_idx = (v == 0).nonzero(as_tuple=True)[0]
        self.cat_idx = (v == 1).nonzero(as_tuple=True)[0]
        self.num_cont = len(self.cont_idx)
        self.num_cat = len(self.cat_idx)
        self.num_classes_dict = num_classes_dict
        self.share_embedding = share_embedding

        self.cont_embedding = UciEmbedding(self.num_cont, d_model)
        # 使用ARM-net的原始Embedding层
        max_classes = max(num_classes_dict.values())
        self.cat_embedding = Embedding(nfeat=max_classes, nemb=d_model)
        
        # 解码层：根据share_embedding参数决定是否共享参数
        if share_embedding:
            # 共享参数，解码层用编码器embedding的转置
            self.cont_decoder = DecodingUciEmbedding(self.cont_embedding)
            self.cat_decoder = DecodingEmbedding(self.cat_embedding, num_classes_dict, self.cat_idx)
        else:
            # 不共享参数，解码层用独立的nn.Linear
            self.cont_decoder = nn.ModuleList([
                nn.Linear(d_model, 1) for _ in range(self.num_cont)
            ])
            self.cat_decoder = nn.ModuleList([
                nn.Linear(d_model, num_classes_dict.get(idx.item(), 10)) for idx in self.cat_idx
            ])

        # 使用MaskGenerator生成mask
        self.mask_generator = mask_generator if mask_generator is not None else MaskGenerator(self.num_features)
        
        # 初始化mask_logits，确保在正确的设备上
        self.mask_logits = nn.Parameter(
            self.mask_generator.initialize_mask_logits(device=next(self.parameters()).device)
        )

        # Transformer编码器
        self.encoder = MaskedTransformerBlock(d_model=d_model, dropout=dropout)
        
    def update_parameters(self):
        """更新模型参数"""
        self.mask_generator.update_parameters()
        
    def get_parameters(self):
        """获取当前参数状态"""
        params = self.mask_generator.get_parameters()
        params['mask_logits'] = self.mask_logits.detach().cpu().numpy()
        return params

    def get_embeddings(self, x):
        """获取特征嵌入"""
        B, F = x.shape
        x_cont = x[:, self.cont_idx]  # [B, F_cont]
        x_cat = x[:, self.cat_idx]    # [B, F_cat]
        x_cat_ids = x_cat.long()
        x_cat_vals = torch.ones_like(x_cat, dtype=torch.float32)

        cont_embed = self.cont_embedding(x_cont)  # [B, F_cont, D]
        cat_embed = self.cat_embedding({'ids': x_cat_ids, 'vals': x_cat_vals})  # [B, F_cat, D]

        # 创建与输入相同形状的嵌入张量
        feat_embed = torch.zeros(B, F, cont_embed.size(-1), device=x.device)
        
        # 按原始顺序填充嵌入
        for i, idx in enumerate(self.cont_idx):
            feat_embed[:, idx, :] = cont_embed[:, i, :]
        for i, idx in enumerate(self.cat_idx):
            feat_embed[:, idx, :] = cat_embed[:, i, :]
            
        return feat_embed  # [B, F, D]

    def forward(self, x, return_intermediate=False):
        batch_size, num_features = x.shape
        feats = self.get_embeddings(x)  # [B, F, D]
        
        # 使用MaskGenerator生成mask
        mask = self.mask_generator(self.mask_logits, batch_size)
        
        # 获取attention scores
        Q = K = V = feats  # [B, F, D]
        scores = torch.matmul(Q, K.transpose(1, 2)) / (Q.size(-1) ** 0.5)  # [B, F, F]
        scores = scores * mask  # apply soft mask
        attention_scores = F.softmax(scores, dim=-1)  # dim=-1表示对每一行做softmax
        
        encoded = self.encoder(feats, mask)  # [B, F, D]

        # 连续特征重建
        cont_outputs = []
        cont_encoded = encoded[:, self.cont_idx, :]  # [B, F_cont, D]
        if self.share_embedding:
            # 共享参数，使用DecodingUciEmbedding
            cont_out = self.cont_decoder(cont_encoded)  # [B, F_cont]
            cont_outputs = [cont_out[:, i] for i in range(self.num_cont)]
        else:
            # 不共享参数，分别用nn.Linear
            for i in range(self.num_cont):
                cont_outputs.append(self.cont_decoder[i](cont_encoded[:, i, :]).squeeze(-1))  # [B]

        # 分类特征重建
        cat_outputs = []
        cat_encoded = encoded[:, self.cat_idx, :]  # [B, F_cat, D]
        if self.share_embedding:
            # 共享参数，使用DecodingEmbedding
            cat_outputs = self.cat_decoder(cat_encoded)  # 返回每个特征的输出列表
        else:
            # 不共享参数，分别用nn.Linear
            for i in range(self.num_cat):
                cat_outputs.append(self.cat_decoder[i](cat_encoded[:, i, :]))  # [B, n_class]

        # 返回所有特征的重建输出和mask
        outputs = [None] * num_features
        for i, idx in enumerate(self.cont_idx): outputs[idx] = cont_outputs[i]
        for i, idx in enumerate(self.cat_idx): outputs[idx] = cat_outputs[i]
        
        if return_intermediate:
            return outputs, mask, attention_scores
        return outputs, mask
        
    def get_causal_mask(self):
        """获取最终的因果结构mask
        
        Returns:
            numpy.ndarray: shape为[num_features, num_features]的二值化因果结构矩阵
        """
        # 使用mask_generator生成二值化的因果结构
        causal_mask = self.mask_generator.get_causal_mask(self.mask_logits)
        return causal_mask.detach().cpu().numpy()