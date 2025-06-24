import torch
import torch.nn as nn
import torch.nn.functional as F
from models.embedding_layers import Embedding, UciEmbedding, DecodingEmbedding, DecodingUciEmbedding
from models.mask_generators import MaskGenerator

class MaskedTransformerBlock(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.layernorm1 = nn.LayerNorm(d_model)
        self.layernorm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # QKV的线性映射层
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
        
        Q = self.q_proj(x)  # [B, F, D]
        K = self.k_proj(x)  # [B, F, D]
        V = self.v_proj(x)  # [B, F, D]  # V可以通过线性层，后续可以做单行线性也可以直接等于X
        
        scores = torch.matmul(Q, K.transpose(1, 2)) / (Q.size(-1) ** 0.5)  # [B, F, F]
        
        # 将对角线元素设置为负无穷
        diag_mask = torch.eye(scores.size(-1), device=scores.device)
        scores = scores.masked_fill(diag_mask.bool(), float('-inf'))
        
        # 先做softmax，再应用mask
        attn_weights = F.softmax(scores, dim=-1)  # 对每一行做softmax
        
        # 在softmax之后再次将对角线置0，确保严格为0
        attn_weights = attn_weights * (1 - diag_mask)
        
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
    """因果预测模块，使用所有特征进行预测"""
    def __init__(self, d_model, num_features, target_type=1, num_classes=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_features = num_features
        self.target_type = target_type  # 0: 回归, 1: 分类
        self.num_classes = num_classes  # 分类时的类别数
        
        # 预测网络 - 使用所有特征的嵌入
        self.predictor = nn.Sequential(
            nn.Linear(d_model * num_features, d_model * 2),  # 所有特征
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes if target_type == 1 else 1)  # 分类输出类别数，回归输出1
        )
        
    def forward(self, encoded_features, mask):
        """
        Args:
            encoded_features: [B, F, D] 编码后的特征
            mask: [B, F, F] 因果结构掩码（保留用于未来扩展）
        Returns:
            prediction: [B, num_classes] 或 [B, 1] 预测结果
        """
        batch_size = encoded_features.size(0)
        
        # 将所有特征的嵌入展平
        flattened_features = encoded_features.view(batch_size, -1)  # [B, F*D]
        
        # 预测
        prediction = self.predictor(flattened_features)  # [B, num_classes] 或 [B, 1]
        
        return prediction

class CausalAttentionMskModel(nn.Module):
    def __init__(self, v, num_classes_dict, d_model=64, dropout=0.1, share_embedding=False, mask_generator=None, target_idx=None):
        super().__init__()
        self.v = v
        self.num_features = len(v)
        self.cont_idx = (v == 0).nonzero(as_tuple=True)[0]
        self.cat_idx = (v == 1).nonzero(as_tuple=True)[0]
        self.num_cont = len(self.cont_idx)
        self.num_cat = len(self.cat_idx)
        self.num_classes_dict = num_classes_dict
        self.share_embedding = share_embedding

        # encoder部分每一列对应一个
        self.cont_embeddings = nn.ModuleList([UciEmbedding(1, d_model) for _ in range(self.num_cont)])
        self.cat_embeddings = nn.ModuleList([Embedding(num_classes_dict[idx.item()], d_model) for idx in self.cat_idx])

        # [msk] embedding
        self.mask_embedding = nn.Parameter(torch.randn(1, 1, d_model))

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

        # 预测器 - 根据目标特征类型初始化
        # 根据v动态确定目标特征类型和类别数
        # 如果未指定target_idx，则默认为最后一列
        if target_idx is None:
            target_idx = len(v) - 1  # 默认最后一列是目标
        
        if target_idx < len(v):
            target_type = v[target_idx].item()  # 0: 回归, 1: 分类
            if target_type == 0:
                # 回归任务
                num_classes = 1
            else:
                # 分类任务，从num_classes_dict获取类别数
                num_classes = num_classes_dict.get(target_idx, 2)  # 默认二分类
        else:
            # 默认分类
            target_type = 1
            num_classes = 2
        
        self.predictor = CausalPredictor(d_model, self.num_features, target_type=target_type, num_classes=num_classes, dropout=dropout)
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

    def get_embeddings(self, x, mask_positions=None):
        """
        获取特征嵌入，支持mask功能
        
        Args:
            x: 输入数据 [B, F]
            mask_positions: 需要mask的位置 [B, num_masked]，None表示不mask
        """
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
        
        # 应用mask
        if mask_positions is not None:
            # 扩展mask_embedding到batch维度
            mask_emb = self.mask_embedding.expand(B, -1, -1)  # [B, 1, D]
            
            # 对每个batch样本应用mask
            for b in range(B):
                for pos in mask_positions[b]:
                    if pos < F:  # 确保位置有效
                        feat_embed[b, pos, :] = mask_emb[b, 0, :]
        
        return feat_embed  # [B, F, D]

    def forward(self, x, mask_positions=None, target_idx=None, task_type='reconstruction'):
        """
        前向传播
        
        Args:
            x: 输入数据 [B, F]
            mask_positions: 需要mask的位置 [B, num_masked]，None表示不mask
            target_idx: 预测目标索引，仅在task_type='prediction'时使用
            task_type: 任务类型，'reconstruction'或'prediction'
        """
        batch_size, num_features = x.shape
        
        # 根据任务类型决定mask策略
        if task_type == 'prediction' and target_idx is not None:
            # 预测任务：mask目标列
            if mask_positions is None:
                mask_positions = torch.zeros(batch_size, 1, dtype=torch.long, device=x.device)
                mask_positions[:, 0] = target_idx
        
        # 获取特征嵌入（应用mask）
        feats = self.get_embeddings(x, mask_positions)  # [B, F, D]
        
        # 使用MaskGenerator生成mask
        mask = self.mask_generator(self.mask_logits, batch_size)
        
        # 编码
        encoded = self.encoder(feats, mask)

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

        # 预测部分
        prediction = self.predictor(encoded, mask)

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