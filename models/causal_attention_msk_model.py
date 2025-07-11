import torch
import torch.nn as nn
import torch.nn.functional as F
from models.embedding_layers import Embedding, UciEmbedding, DecodingEmbedding, DecodingUciEmbedding
from models.mask_generators import MaskGenerator

class MaskedTransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度
        
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.layernorm1 = nn.LayerNorm(d_model)
        self.layernorm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Multi-head QKV的线性映射层
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        
        # 输出投影层
        self.out_proj = nn.Linear(d_model, d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x, mask):
        B, num_features, D = x.shape
        
        # 生成Q, K, V
        Q = self.q_proj(x)  # [B, num_features, D]
        K = self.k_proj(x)  # [B, num_features, D]
        V = self.v_proj(x)  # [B, num_features, D]
        
        # 重塑为多头格式
        Q = Q.view(B, num_features, self.num_heads, self.d_k).transpose(1, 2)  # [B, H, num_features, d_k]
        K = K.view(B, num_features, self.num_heads, self.d_k).transpose(1, 2)  # [B, H, num_features, d_k]
        V = V.view(B, num_features, self.num_heads, self.d_k).transpose(1, 2)  # [B, H, num_features, d_k]
        
        # 计算attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_k ** 0.5)  # [B, H, num_features, num_features]
        
        # 将对角线元素设置为负无穷（对每个头都应用）
        diag_mask = torch.eye(num_features, device=scores.device).unsqueeze(0).unsqueeze(0)  # [1, 1, num_features, num_features]
        scores = scores.masked_fill(diag_mask.bool(), float('-inf'))
        
        # 应用softmax
        attn_weights = F.softmax(scores, dim=-1)  # [B, H, num_features, num_features]
        
        # 在softmax之后再次将对角线置0，确保严格为0
        attn_weights = attn_weights * (1 - diag_mask)
        
        # 应用因果mask（对每个头都应用）
        mask_expanded = mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)  # [B, H, num_features, num_features]
        attn_weights = attn_weights * mask_expanded
        
        # 应用attention到V
        attended = torch.matmul(attn_weights, V)  # [B, H, num_features, d_k]
        
        # 重塑回原始格式
        attended = attended.transpose(1, 2).contiguous().view(B, num_features, D)  # [B, num_features, D]
        
        # 应用输出投影
        attended = self.out_proj(attended)
        
        # # 去掉残差连接，直接使用输出
        # x = self.layernorm1(self.dropout(attended))
        # 因为有了msk，所以加上resnet
        x = x + self.dropout(attended)
        x = self.layernorm1(x)

        # FFN
        ffn_out = self.ffn(x)
        x = x + self.dropout(ffn_out)
        x = self.layernorm2(x)

        return x

class CausalPredictorOld(nn.Module):
    """因果预测模块（旧版本），使用label embedding和因果加权的其他特征"""
    def __init__(self, d_model, num_features, target_type=1, num_classes=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_features = num_features
        self.target_type = target_type  # 0: 回归, 1: 分类
        self.num_classes = num_classes  # 分类时的类别数
        
        # 预测网络 - 使用label embedding + 因果加权的其他特征
        self.predictor = nn.Sequential(
            nn.Linear(d_model * 2, d_model),  # label embedding + 因果加权特征
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes if target_type == 1 else 1)  # 分类输出类别数，回归输出1
        )
        
        # LayerNorm用于因果加权特征
        self.causal_layernorm = nn.LayerNorm(d_model)
        
    def forward(self, encoded_features, mask, target_idx):
        """
        Args:
            encoded_features: [B, F, D] 编码后的特征
            mask: [B, F, F] 因果结构掩码
            target_idx: int 目标特征的索引
        Returns:
            prediction: [B, num_classes] 或 [B, 1] 预测结果
        """
        batch_size = encoded_features.size(0)
        
        # 1. 获取label对应的embedding（第target_idx行）
        label_embedding = encoded_features[:, target_idx, :]  # [B, D]
        
        # 2. 根据mask对其他特征进行因果加权
        # mask[target_idx, :] 表示目标特征对其他特征的因果权重
        causal_weights = mask[:, target_idx, :]  # [B, F] - 目标特征对其他特征的因果权重
        
        # 对其他特征进行加权求和
        weighted_features = encoded_features * causal_weights.unsqueeze(-1)  # [B, F, D]
        causal_aggregated = weighted_features.sum(dim=1)  # [B, D] - 因果加权的其他特征
        
        # 对因果加权特征进行LayerNorm
        causal_aggregated = self.causal_layernorm(causal_aggregated)  # [B, D]
        
        # 3. 拼接label embedding和因果加权特征
        combined_features = torch.cat([label_embedding, causal_aggregated], dim=-1)  # [B, 2*D]
        
        # 4. 预测
        prediction = self.predictor(combined_features)  # [B, num_classes] 或 [B, 1]
        
        return prediction

class CausalPredictor(nn.Module):
    """因果预测模块（新版本），使用F个可训练参数对F行embedding进行加权求和"""
    def __init__(self, d_model, num_features, target_type=1, num_classes=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_features = num_features
        self.target_type = target_type  # 0: 回归, 1: 分类
        self.num_classes = num_classes  # 分类时的类别数
        
        # 创建F个可训练参数作为权重
        self.feature_weights = nn.Parameter(torch.randn(num_features))
        
        # 预测网络 - 使用加权聚合的embedding
        self.predictor = nn.Sequential(
            nn.Linear(d_model, d_model // 2),  # 加权聚合的embedding
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, num_classes if target_type == 1 else 1)  # 分类输出类别数，回归输出1
        )
        
        # LayerNorm用于加权聚合特征
        self.weighted_layernorm = nn.LayerNorm(d_model)
        
    def forward(self, encoded_features, mask, target_idx):
        """
        Args:
            encoded_features: [B, F, D] 编码后的特征
            mask: [B, F, F] 因果结构掩码（在新版本中不使用）
            target_idx: int 目标特征的索引（在新版本中不使用）
        Returns:
            prediction: [B, num_classes] 或 [B, 1] 预测结果
        """
        batch_size = encoded_features.size(0)
        
        # 1. 使用可训练参数对F行embedding进行加权求和
        # 应用softmax确保权重和为1
        feature_weights = torch.softmax(self.feature_weights, dim=0)  # [F]
        
        # 对每行embedding进行加权
        weighted_features = encoded_features * feature_weights.unsqueeze(0).unsqueeze(-1)  # [B, F, D]
        
        # 对所有特征进行加权求和
        aggregated_features = weighted_features.sum(dim=1)  # [B, D]
        
        # 对加权聚合特征进行LayerNorm
        aggregated_features = self.weighted_layernorm(aggregated_features)  # [B, D]
        
        # 2. 通过FNN进行预测
        prediction = self.predictor(aggregated_features)  # [B, num_classes] 或 [B, 1]
        
        return prediction

class CausalAttentionMskModel(nn.Module):
    def __init__(self, v, num_classes_dict, d_model=64, num_heads=4, num_layers=1, dropout=0.1, share_embedding=False, mask_generator=None, target_idx=None):
        super().__init__()
        self.v = v
        self.num_features = len(v)
        self.cont_idx = (v == 0).nonzero(as_tuple=True)[0]
        self.cat_idx = (v == 1).nonzero(as_tuple=True)[0]
        self.num_cont = len(self.cont_idx)
        self.num_cat = len(self.cat_idx)
        self.num_classes_dict = num_classes_dict
        self.share_embedding = share_embedding

        # 优化：使用单个embedding处理所有连续特征
        if self.num_cont > 0:
            self.cont_embedding = UciEmbedding(self.num_cont, d_model)
        else:
            self.cont_embedding = None
            
        # 优化：使用单个embedding处理所有分类特征
        if self.num_cat > 0:
            # 计算所有分类特征的总类别数
            total_cat_classes = sum(num_classes_dict[idx.item()] for idx in self.cat_idx)
            self.cat_embedding = Embedding(total_cat_classes, d_model)
            # 记录每个分类特征的类别数偏移量
            self.cat_offsets = {}
            current_offset = 0
            for idx in self.cat_idx:
                self.cat_offsets[idx.item()] = current_offset
                current_offset += num_classes_dict[idx.item()]
        else:
            self.cat_embedding = None
            self.cat_offsets = {}

        # [msk] embedding
        self.mask_embedding = nn.Parameter(torch.randn(1, 1, d_model))

        # decoder部分：每列独立，是否共享参数由share_embedding控制
        if self.share_embedding:
            # 每列encoder/decoder共享参数
            if self.num_cont > 0:
                self.cont_decoder = DecodingUciEmbedding(self.cont_embedding)
            else:
                self.cont_decoder = None
                
            if self.num_cat > 0:
                self.cat_decoder = DecodingEmbedding(self.cat_embedding, num_classes_dict, self.cat_idx, self.cat_offsets)
            else:
                self.cat_decoder = None
        else:
            # 每列encoder/decoder完全独立
            if self.num_cont > 0:
                self.cont_decoders = nn.ModuleList([
                    nn.Linear(d_model, 1) for _ in range(self.num_cont)
                ])
            else:
                self.cont_decoders = None
                
            if self.num_cat > 0:
                self.cat_decoders = nn.ModuleList([
                    nn.Linear(d_model, num_classes_dict.get(idx.item(), 10)) for idx in self.cat_idx
                ])
            else:
                self.cat_decoders = None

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
        # Mask生成器 - 使用SigmoidMaskGenerator作为默认实现
        if mask_generator is None:
            from models.mask_generators import SigmoidMaskGenerator
            self.mask_generator = SigmoidMaskGenerator(self.num_features)
        else:
            self.mask_generator = mask_generator
            
        self.mask_logits = nn.Parameter(
            self.mask_generator.initialize_mask_logits(device=next(self.parameters()).device)
        )
        # Transformer编码器 - 支持多层多头注意力
        self.encoder = nn.ModuleList([
            MaskedTransformerBlock(d_model=d_model, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])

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
        feat_embed = torch.zeros(B, F, self.encoder[0].q_proj.out_features, device=x.device)
        
        # 优化：一次性处理所有连续特征
        if self.num_cont > 0:
            x_cont = x[:, self.cont_idx]  # [B, F_cont]
            cont_embed = self.cont_embedding(x_cont)  # [B, F_cont, D]
            # 将连续特征嵌入放回原位置
            for i, idx in enumerate(self.cont_idx):
                feat_embed[:, idx, :] = cont_embed[:, i, :]
        
        # 优化：一次性处理所有分类特征
        if self.num_cat > 0:
            x_cat = x[:, self.cat_idx]  # [B, F_cat]
            x_cat_ids = x_cat.long()
            x_cat_vals = torch.ones_like(x_cat, dtype=torch.float32)
            
            # 调整分类特征的ID，考虑偏移量
            adjusted_ids = torch.zeros_like(x_cat_ids)
            for i, idx in enumerate(self.cat_idx):
                offset = self.cat_offsets[idx.item()]
                adjusted_ids[:, i] = x_cat_ids[:, i] + offset
            
            # 一次性处理所有分类特征
            cat_embed = self.cat_embedding({'ids': adjusted_ids, 'vals': x_cat_vals})  # [B, F_cat, D]
            # 将分类特征嵌入放回原位置
            for i, idx in enumerate(self.cat_idx):
                feat_embed[:, idx, :] = cat_embed[:, i, :]
        
        # 应用mask
        if mask_positions is not None:
            # 向量化mask应用 - 更高效的方式
            batch_size, num_masked = mask_positions.shape
            
            # 创建有效的batch和position索引
            batch_indices = torch.arange(batch_size, device=x.device).unsqueeze(1).expand(-1, num_masked)
            valid_positions = mask_positions < F
            
            # 只处理有效的位置
            if valid_positions.any():
                valid_batch = batch_indices[valid_positions]
                valid_pos = mask_positions[valid_positions]
                
                # 使用索引赋值替代循环
                feat_embed[valid_batch, valid_pos] = self.mask_embedding.squeeze(0).squeeze(0)
        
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
        
        # 编码 - 多层Transformer
        encoded = feats
        for layer in self.encoder:
            encoded = layer(encoded, mask)

        # 重建部分
        outputs = [None] * num_features
        
        if self.num_cont > 0:
            cont_encoded = encoded[:, self.cont_idx, :]  # [B, F_cont, D]
            if self.share_embedding:
                # 使用共享参数的解码器
                cont_outputs = self.cont_decoder(cont_encoded)  # [B, F_cont]
                for i, idx in enumerate(self.cont_idx):
                    outputs[idx] = cont_outputs[:, i]
            else:
                # 使用独立的解码器
                for i in range(self.num_cont):
                    outputs[self.cont_idx[i]] = self.cont_decoders[i](cont_encoded[:, i, :]).squeeze(-1)  # [B]
        
        if self.num_cat > 0:
            cat_encoded = encoded[:, self.cat_idx, :]  # [B, F_cat, D]
            if self.share_embedding:
                # 使用共享参数的解码器
                cat_outputs = self.cat_decoder(cat_encoded)  # List of [B, n_class]
                for i, idx in enumerate(self.cat_idx):
                    outputs[idx] = cat_outputs[i]
            else:
                # 使用独立的解码器
                for i in range(self.num_cat):
                    outputs[self.cat_idx[i]] = self.cat_decoders[i](cat_encoded[:, i, :])  # [B, n_class]

        # 预测部分
        if target_idx is None:
            target_idx = self.num_features - 1  # 默认最后一列是目标
        prediction = self.predictor(encoded, mask, target_idx)

        # 返回所有特征的重建输出、预测结果和mask
        return outputs, prediction, mask
        
    def get_causal_mask(self):
        """获取最终的因果结构mask
        
        Returns:
            numpy.ndarray: shape为[num_features, num_features]的二值化因果结构矩阵
        """
        causal_mask = self.mask_generator.get_causal_mask(self.mask_logits)
        return causal_mask.detach().cpu().numpy() 