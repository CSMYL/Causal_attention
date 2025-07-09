import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

# 添加项目根目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from models.embedding_layers import UciEmbedding, Embedding, DecodingUciEmbedding, DecodingEmbedding

class TransformerBlock(nn.Module):
    """标准的Transformer块，没有mask设计"""
    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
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

    def forward(self, x):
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
        
        # 应用softmax
        attn_weights = F.softmax(scores, dim=-1)  # [B, H, num_features, num_features]
        
        # 应用attention到V
        attended = torch.matmul(attn_weights, V)  # [B, H, num_features, d_k]
        
        # 重塑回原始格式
        attended = attended.transpose(1, 2).contiguous().view(B, num_features, D)  # [B, num_features, D]
        
        # 应用输出投影
        attended = self.out_proj(attended)
        
        # 残差连接和LayerNorm
        x = x + self.dropout(attended)
        x = self.layernorm1(x)

        # FFN
        ffn_out = self.ffn(x)
        x = x + self.dropout(ffn_out)
        x = self.layernorm2(x)

        return x

class SimplePredictor(nn.Module):
    """标准的Transformer预测器，使用简单的线性层"""
    def __init__(self, d_model, num_features, target_type=1, num_classes=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_features = num_features
        self.target_type = target_type  # 0: 回归, 1: 分类
        self.num_classes = num_classes
        
        # 标准Transformer的预测器：简单的线性层
        if target_type == 0:  # 回归任务
            self.predictor = nn.Linear(d_model, 1)
        else:  # 分类任务
            self.predictor = nn.Linear(d_model, num_classes)
        
    def forward(self, encoded_features, target_idx):
        """
        Args:
            encoded_features: [B, F, D] 编码后的特征
            target_idx: int 目标特征的索引（这里不使用，保持接口一致）
        Returns:
            prediction: [B, num_classes] 或 [B, 1] 预测结果
        """
        # 对所有特征进行平均池化（标准做法）
        pooled_features = encoded_features.mean(dim=1)  # [B, D]
        
        # 标准Transformer预测：直接线性层
        prediction = self.predictor(pooled_features)  # [B, num_classes] 或 [B, 1]
        
        return prediction

class TransformerBaselineModel(nn.Module):
    """简单的Transformer baseline模型，没有mask和reconstruction"""
    def __init__(self, v, num_classes_dict, d_model=64, num_heads=4, num_layers=1, dropout=0.1, share_embedding=False, target_idx=None):
        super().__init__()
        self.v = v
        self.num_features = len(v)
        self.cont_idx = (v == 0).nonzero(as_tuple=True)[0]
        self.cat_idx = (v == 1).nonzero(as_tuple=True)[0]
        self.num_cont = len(self.cont_idx)
        self.num_cat = len(self.cat_idx)
        self.num_classes_dict = num_classes_dict
        self.share_embedding = share_embedding

        # 连续特征嵌入
        if self.num_cont > 0:
            self.cont_embedding = UciEmbedding(self.num_cont, d_model)
        else:
            self.cont_embedding = None
            
        # 分类特征嵌入
        if self.num_cat > 0:
            total_cat_classes = sum(num_classes_dict[idx.item()] for idx in self.cat_idx)
            self.cat_embedding = Embedding(total_cat_classes, d_model)
            self.cat_offsets = {}
            current_offset = 0
            for idx in self.cat_idx:
                self.cat_offsets[idx.item()] = current_offset
                current_offset += num_classes_dict[idx.item()]
        else:
            self.cat_embedding = None
            self.cat_offsets = {}

        # 预测器
        if target_idx is None:
            target_idx = len(v) - 1
        
        if target_idx < len(v):
            target_type = v[target_idx].item()
            if target_type == 0:
                num_classes = 1
            else:
                num_classes = num_classes_dict.get(target_idx, 2)
        else:
            target_type = 1
            num_classes = 2
        
        self.predictor = SimplePredictor(d_model, self.num_features, target_type=target_type, num_classes=num_classes, dropout=dropout)
        
        # Transformer编码器
        self.encoder = nn.ModuleList([
            TransformerBlock(d_model=d_model, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])

    def get_embeddings(self, x):
        """获取特征嵌入"""
        B, F = x.shape
        feat_embed = torch.zeros(B, F, self.encoder[0].q_proj.out_features, device=x.device)
        
        # 处理连续特征
        if self.num_cont > 0:
            x_cont = x[:, self.cont_idx]
            cont_embed = self.cont_embedding(x_cont)
            for i, idx in enumerate(self.cont_idx):
                feat_embed[:, idx, :] = cont_embed[:, i, :]
        
        # 处理分类特征
        if self.num_cat > 0:
            x_cat = x[:, self.cat_idx]
            x_cat_ids = x_cat.long()
            x_cat_vals = torch.ones_like(x_cat, dtype=torch.float32)
            
            adjusted_ids = torch.zeros_like(x_cat_ids)
            for i, idx in enumerate(self.cat_idx):
                offset = self.cat_offsets[idx.item()]
                adjusted_ids[:, i] = x_cat_ids[:, i] + offset
            
            cat_embed = self.cat_embedding({'ids': adjusted_ids, 'vals': x_cat_vals})
            for i, idx in enumerate(self.cat_idx):
                feat_embed[:, idx, :] = cat_embed[:, i, :]
        
        return feat_embed

    def forward(self, x, target_idx=None):
        """
        前向传播
        
        Args:
            x: 输入数据 [B, F] - 输入特征（目标特征位置为0）
            target_idx: 预测目标索引（这里不使用，保持接口一致）
        """
        # 获取特征嵌入
        feats = self.get_embeddings(x)  # [B, F, D]
        
        # 编码 - 多层Transformer
        encoded = feats
        for layer in self.encoder:
            encoded = layer(encoded)
        
        # 预测
        if target_idx is None:
            target_idx = self.num_features - 1
        prediction = self.predictor(encoded, target_idx)

        return prediction 