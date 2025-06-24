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

    def forward(self, x, mask, prediction_mode=False, target_idx=None):
        # 在预测模式下，对Q、K进行特殊处理
        if prediction_mode and target_idx is not None:
            # 创建输入副本，将label列置零用于Q、K计算
            x_masked = x.clone()
            x_masked[:, target_idx, :] = 0.0
            
            # Q、K使用屏蔽后的输入
            Q = self.q_proj(x_masked)  # [B, F, D]
            K = self.k_proj(x_masked)  # [B, F, D]
            # V直接使用原始输入，保留label信息
            V = x  # [B, F, D]
        else:
            # 正常模式，所有都使用原始输入
            Q = self.q_proj(x)  # [B, F, D]
            K = self.k_proj(x)  # [B, F, D]
            V = x  # [B, F, D]
        
        scores = torch.matmul(Q, K.transpose(1, 2)) / (Q.size(-1) ** 0.5)  # [B, F, F]
        
        # 将对角线元素设置为负无穷
        diag_mask = torch.eye(scores.size(-1), device=scores.device)
        scores = scores.masked_fill(diag_mask.bool(), float('-inf'))
        
        # 在预测模式下，将target_idx对应的列置零
        if prediction_mode and target_idx is not None:
            scores[:, :, target_idx] = float('-inf')
        
        # 先做softmax，再应用mask
        attn_weights = F.softmax(scores, dim=-1)  # 对每一行做softmax
        
        # 在softmax之后再次将对角线置0，确保严格为0
        attn_weights = attn_weights * (1 - diag_mask)
        
        # 在预测模式下，再次将label列置0，确保严格为0
        if prediction_mode and target_idx is not None:
            attn_weights[:, :, target_idx] = 0.0
        
        attn_weights = attn_weights * mask  # apply soft mask after softmax
        
        attended = torch.matmul(attn_weights, V)  # [B, F, D]

        # 去掉残差连接，直接使用注意力输出
        x = self.layernorm1(self.dropout(attended))

        # FFN
        ffn_out = self.ffn(x)
        x = self.layernorm2(ffn_out)
        x = x + self.dropout(ffn_out)

        return x

class CausalPredictor(nn.Module):
    """因果预测模块，使用因果父亲和目标特征进行预测"""
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        
        # 预测网络
        self.predictor = nn.Sequential(
            nn.Linear(d_model * 2, d_model),  # 因果父亲 + 目标特征
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )
        
    def forward(self, encoded_features, mask, target_idx):
        """
        Args:
            encoded_features: [B, F, D] 编码后的特征
            mask: [B, F, F] 因果结构掩码
            target_idx: int 目标特征的索引
        Returns:
            prediction: [B, 1] 预测结果
        """
        batch_size = encoded_features.size(0)
        
        # 获取目标特征的因果父亲
        causal_parents = mask[:, target_idx, :]  # [B, F]
        
        # 获取因果父亲的嵌入
        parent_embeddings = encoded_features * causal_parents.unsqueeze(-1)  # [B, F, D]
        parent_embedding = parent_embeddings.sum(dim=1)  # [B, D] 聚合所有因果父亲
        
        # 获取目标特征自己的嵌入
        target_embedding = encoded_features[:, target_idx, :]  # [B, D]
        
        # 拼接因果父亲和目标特征的嵌入
        combined_embedding = torch.cat([parent_embedding, target_embedding], dim=-1)  # [B, 2*D]
        
        # 预测
        prediction = self.predictor(combined_embedding)  # [B, 1]
        
        return prediction

class CausalAttentionModel(nn.Module):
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

        # encoder部分保持你已接受的实现
        self.cont_embeddings = nn.ModuleList([UciEmbedding(1, d_model) for _ in range(self.num_cont)])
        self.cat_embeddings = nn.ModuleList([Embedding(num_classes_dict[idx.item()], d_model) for idx in self.cat_idx])

        # decoder部分：每列独立，是否共享参数由share_embedding控制
        if self.share_embedding:
            # 每列encoder/decoder共享参数
            self.cont_decoders = nn.ModuleList([
                DecodingUciEmbedding(self.cont_embeddings[i]) for i in range(self.num_cont)
            ])
            self.cat_decoders = nn.ModuleList([
                DecodingEmbedding(self.cat_embeddings[i], {idx.item(): num_classes_dict[idx.item()]}, torch.tensor([idx]))
                for i, idx in enumerate(self.cat_idx)
            ])
        else:
            # 每列encoder/decoder完全独立
            self.cont_decoders = nn.ModuleList([
                nn.Linear(d_model, 1) for _ in range(self.num_cont)
            ])
            self.cat_decoders = nn.ModuleList([
                nn.Linear(d_model, num_classes_dict.get(idx.item(), 10)) for idx in self.cat_idx
            ])

        # 预测器
        self.predictor = CausalPredictor(d_model, dropout)
        # Mask生成器
        self.mask_generator = mask_generator if mask_generator is not None else MaskGenerator(self.num_features)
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
        B, F = x.shape
        x_cont = x[:, self.cont_idx]  # [B, F_cont]
        x_cat = x[:, self.cat_idx]    # [B, F_cat]
        x_cat_ids = x_cat.long()
        x_cat_vals = torch.ones_like(x_cat, dtype=torch.float32)
        cont_embed = []
        for i, emb in enumerate(self.cont_embeddings):
            cont_embed.append(emb(x_cont[:, i:i+1]))  # [B, 1, D]
        cont_embed = torch.cat(cont_embed, dim=1) if cont_embed else torch.empty(B, 0, self.encoder.q_proj.out_features, device=x.device)
        cat_embed = []
        for i, emb in enumerate(self.cat_embeddings):
            cat_embed.append(emb({'ids': x_cat_ids[:, i:i+1], 'vals': x_cat_vals[:, i:i+1]}))  # [B, 1, D]
        cat_embed = torch.cat(cat_embed, dim=1) if cat_embed else torch.empty(B, 0, self.encoder.q_proj.out_features, device=x.device)
        feat_embed = torch.zeros(B, F, cont_embed.size(-1), device=x.device)
        for i, idx in enumerate(self.cont_idx):
            feat_embed[:, idx, :] = cont_embed[:, i, :]
        for i, idx in enumerate(self.cat_idx):
            feat_embed[:, idx, :] = cat_embed[:, i, :]
        return feat_embed  # [B, F, D]

    def forward(self, x, target_idx=None):
        batch_size, num_features = x.shape
        feats = self.get_embeddings(x)  # [B, F, D]
        
        # 使用MaskGenerator生成mask
        mask = self.mask_generator(self.mask_logits, batch_size)
        
        # 重建编码 - 正常模式
        encoded = self.encoder(feats, mask, prediction_mode=False)

        # 重建部分
        cont_outputs = []
        cont_encoded = encoded[:, self.cont_idx, :]  # [B, F_cont, D]
        for i in range(self.num_cont):
            if self.share_embedding:
                cont_outputs.append(self.cont_decoders[i](cont_encoded[:, i:i+1, :]).squeeze(-1))  # [B]
            else:
                cont_outputs.append(self.cont_decoders[i](cont_encoded[:, i, :]).squeeze(-1))  # [B]
        cat_outputs = []
        cat_encoded = encoded[:, self.cat_idx, :]  # [B, F_cat, D]
        for i in range(self.num_cat):
            if self.share_embedding:
                cat_outputs.append(self.cat_decoders[i](cat_encoded[:, i:i+1, :])[0])  # [B, n_class]
            else:
                cat_outputs.append(self.cat_decoders[i](cat_encoded[:, i, :]))  # [B, n_class]

        # 预测部分 - 使用预测模式
        if target_idx is not None:
            # 使用预测模式重新编码特征
            encoded_pred = self.encoder(feats, mask, prediction_mode=True, target_idx=target_idx)
            prediction = self.predictor(encoded_pred, mask, target_idx)
        else:
            # 如果没有指定target_idx，使用默认值（最后一列）
            target_idx = self.num_features - 1
            encoded_pred = self.encoder(feats, mask, prediction_mode=True, target_idx=target_idx)
            prediction = self.predictor(encoded_pred, mask, target_idx)

        # 返回所有特征的重建输出、预测结果和mask
        outputs = [None] * num_features
        for i, idx in enumerate(self.cont_idx): outputs[idx] = cont_outputs[i]
        for i, idx in enumerate(self.cat_idx): outputs[idx] = cat_outputs[i]
        
        return outputs, prediction, mask
        
    def get_causal_mask(self):
        """获取最终的因果结构mask
        
        Returns:
            numpy.ndarray: shape为[num_features, num_features]的二值化因果结构矩阵
        """
        causal_mask = self.mask_generator.get_causal_mask(self.mask_logits)
        return causal_mask.detach().cpu().numpy() 