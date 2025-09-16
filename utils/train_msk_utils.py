import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
import torch.nn.functional as F
import time

class EarlyStopping:
    """早停机制"""
    def __init__(self, patience=7, min_delta=0, mask_generator=None, use_prediction_loss=False):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.mask_generator = mask_generator
        self.use_prediction_loss = use_prediction_loss

    def __call__(self, val_loss, val_prediction_loss=None):
        # 选择用于早停的损失
        if self.use_prediction_loss and val_prediction_loss is not None:
            current_loss = val_prediction_loss
        else:
            current_loss = val_loss
            
        if self.best_loss is None:
            self.best_loss = current_loss
        elif current_loss > self.best_loss - self.min_delta:
            self.counter += 1
            # 当patience累积到一半时，更新mask generator
            if self.counter == self.patience // 2 and self.mask_generator is not None:
                self.mask_generator.update_parameters_for_early_stopping()
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = current_loss
            self.counter = 0

def get_nodes_at_distance(adj_matrix, target_idx, max_distance=3, threshold=0.45, binary_mask_path=None):
    """
    计算到target距离为1、2、3的节点
    
    Args:
        adj_matrix: [num_features, num_features] 邻接矩阵
        target_idx: 目标节点索引
        max_distance: 最大距离
        threshold: 阈值，用于二值化邻接矩阵
        binary_mask_path: 存储binary_adj的文件路径，如果为None则不存储
        
    Returns:
        dict: {0: [target], 1: [节点列表], 2: [节点列表], 3: [节点列表]}
    """
    # 以threshold为阈值处理mask矩阵，并转置以获得正确的有向图邻接矩阵
    binary_adj = (adj_matrix > threshold).float().t()  # 转置以获得正确的方向
    
    # 如果指定了存储路径，则保存binary_adj
    if binary_mask_path is not None:
        import os
        # 确保目录存在
        os.makedirs(os.path.dirname(binary_mask_path) if os.path.dirname(binary_mask_path) else '.', exist_ok=True)
        
        # 将binary_adj转换为numpy数组并保存
        binary_adj_np = binary_adj.detach().cpu().numpy()
        
        # 以追加模式写入文件
        with open(binary_mask_path, 'a') as f:
            f.write(f"Binary Adj Matrix (threshold={threshold}):\n")
            f.write(str(binary_adj_np))
            f.write("\n" + "="*50 + "\n")
    
    num_features = adj_matrix.shape[0]
    distances = {i: [] for i in range(max_distance + 1)}  # 包含距离0
    
    # 记录已访问的节点，避免重复计算（包括target本身）
    visited_nodes = {target_idx}
    
    # 使用累积方式计算各距离的节点
    adj_power = binary_adj  # 初始为A^1
    
    for dist in range(1, max_distance + 1):
        if dist == 1:
            # 距离为1的节点：直接邻居
            dist_candidates = adj_power[:, target_idx].nonzero(as_tuple=True)[0]
        else:
            # 累积计算A^dist
            adj_power = torch.mm(adj_power, binary_adj)
            
            # 获取可达的节点
            dist_candidates = adj_power[:, target_idx].nonzero(as_tuple=True)[0]
        
        # 排除已访问的节点（在GPU上操作）
        dist_nodes = []
        for node in dist_candidates:
            if node.item() not in visited_nodes:
                dist_nodes.append(node.item())
                visited_nodes.add(node.item())
        
        distances[dist] = dist_nodes
    
    # 设置target的距离为0
    distances[0] = [target_idx]
    
    return distances

def notears_dag_loss(adj_matrix):
    """计算NOTEARS DAG约束损失，使用CASTLE的方法
    
    Args:
        adj_matrix: 邻接矩阵，shape为[num_features, num_features]
        
    Returns:
        torch.Tensor: DAG约束损失
    """
    d = adj_matrix.shape[0]
    # 对权重矩阵进行平方
    Z = adj_matrix * adj_matrix
    
    # 使用截断的幂级数展开
    dag_l = torch.tensor(d, dtype=torch.float32, device=adj_matrix.device)
    Z_in = torch.eye(d, device=adj_matrix.device)
    coff = 1.0
    
    for i in range(1, 5):
        Z_in = torch.matmul(Z_in, Z)
        dag_l = dag_l + (1.0 / coff) * torch.trace(Z_in)
        coff = coff * (i + 1)
    
    # 最终的DAG约束
    h = dag_l - d
    
    return h

def compute_prediction_accuracy(model, data_loader, target_idx, device, v=None):
    """
    计算预测准确率，用于验证过程中的评估
    
    Args:
        model: 模型
        data_loader: 数据加载器
        target_idx: 目标特征索引
        device: 设备
        v: 特征类型向量，用于判断目标特征类型
    
    Returns:
        float: 准确率
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            
            # 获取预测结果 - 使用与测试集相同的方式
            outputs, prediction, mask = model(data, target_idx=target_idx, task_type='prediction')
            pred = prediction.squeeze(-1)
            
            # 获取目标特征的真实值
            target_values = target[:, target_idx]
            
            # 使用与测试集相同的预测处理方式
            if v is not None and target_idx < len(v):
                target_type = v[target_idx]
                if target_type == 0:  # 数值型特征
                    # 回归任务，直接使用预测值
                    pred_classes = pred
                else:  # 分类特征
                    # 分类任务
                    if pred.dim() > 1 and pred.size(-1) > 1:
                        # 多分类情况
                        pred_classes = pred.argmax(dim=-1)
                    else:
                        # 二分类情况
                        pred_probs = torch.sigmoid(pred) if pred.size(-1) == 1 else pred
                        pred_classes = (pred_probs > 0.5).long().view(-1)
            else:
                # 默认按分类处理（向后兼容）
                if pred.dim() > 1 and pred.size(-1) > 1:
                    pred_classes = pred.argmax(dim=-1)
                else:
                    pred_probs = torch.sigmoid(pred) if pred.size(-1) == 1 else pred
                    pred_classes = (pred_probs > 0.5).long().view(-1)
            
            correct += (pred_classes == target_values).sum().item()
            total += target_values.size(0)
    
    return correct / total if total > 0 else 0.0

def compute_auc_score(model, data_loader, target_idx, device, v=None):
    """
    计算AUC分数
    
    Args:
        model: 模型
        data_loader: 数据加载器
        target_idx: 目标特征索引
        device: 设备
        v: 特征类型向量，用于判断目标特征类型
    
    Returns:
        float: AUC分数
    """
    model.eval()
    all_targets = []
    all_pred_probs = []
    
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            
            # 获取预测结果
            outputs, prediction, mask = model(data, target_idx=target_idx, task_type='prediction')
            pred = prediction.squeeze(-1)
            
            # 根据目标特征类型处理预测结果
            if v is not None and target_idx < len(v):
                target_type = v[target_idx]
                if target_type == 0:  # 数值型特征
                    # 回归任务，直接使用预测值
                    pred_probs = pred
                else:  # 分类特征
                    # 分类任务
                    if pred.dim() > 1 and pred.size(-1) > 1:
                        # 多分类情况，取正类的概率
                        pred_probs = torch.softmax(pred, dim=-1)[:, 1]  # 取类别1的概率
                    else:
                        # 二分类情况
                        pred_probs = torch.sigmoid(pred) if pred.size(-1) == 1 else pred
            else:
                # 默认按分类处理（向后兼容）
                if pred.dim() > 1 and pred.size(-1) > 1:
                    pred_probs = torch.softmax(pred, dim=-1)[:, 1]
                else:
                    pred_probs = torch.sigmoid(pred) if pred.size(-1) == 1 else pred
            
            # 存储结果
            if v is not None and target_idx < len(v) and v[target_idx] == 0:
                # 数值型特征
                all_pred_probs.extend(pred_probs.detach().cpu().numpy())
            else:
                # 分类特征
                all_pred_probs.extend(pred_probs.detach().cpu().numpy())
            
            all_targets.extend(target[:, target_idx].cpu().numpy())
    
    all_targets = np.array(all_targets)
    all_pred_probs = np.array(all_pred_probs)
    
    # 计算AUC（二分类）
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(all_targets, all_pred_probs)
    except Exception:
        auc = 0.0
    
    return auc

def compute_loss(model, x, y, v, num_classes_dict, alpha=1.0, beta=1.0, regression_weight=1.0, device='cuda', 
                prediction_target=None, prediction_idx=None, mask_positions=None, task_type='reconstruction', mask=None, binary_mask_path=None):
    """
    计算总损失，包括重建损失、稀疏性损失、DAG约束损失和预测损失（可选）
    
    Args:
        model: 模型
        x: 输入数据
        y: 重建目标
        v: 特征类型向量
        num_classes_dict: 分类特征类别数字典
        alpha: 重建损失权重
        beta: 稀疏性和DAG损失权重
        regression_weight: 回归任务损失权重，用于平衡回归和分类任务的量纲差距
        device: 设备
        prediction_target: 预测目标标签 [B, 1] 或 None
        prediction_idx: 预测目标特征索引，None表示不进行预测
        mask_positions: 被mask的位置 [B, num_masked]
        task_type: 任务类型，'reconstruction'或'prediction'
    """
    # 前向传播
    if prediction_target is not None and prediction_idx is not None:
        outputs, prediction, mask = model(x, mask_positions=mask_positions, target_idx=prediction_idx, task_type=task_type)
    else:
        outputs, prediction, mask = model(x, mask_positions=mask_positions, task_type=task_type)
        prediction = None
    
    # 计算重建损失
    reconstruction_loss = torch.tensor(0.0, device=x.device, requires_grad=True)
    if task_type == 'reconstruction' and mask_positions is not None:
        # 每个batch只mask一列，所有样本使用相同的mask位置
        mask_pos = mask_positions[0, 0].item()  # 获取mask的位置
        
        if mask_pos < len(outputs) and outputs[mask_pos] is not None:
            if v[mask_pos] == 0:  # 连续特征
                target = y[:, mask_pos:mask_pos+1] if outputs[mask_pos].dim() > 1 else y[:, mask_pos]
                # 确保target和outputs[mask_pos]的尺寸匹配
                if outputs[mask_pos].dim() > 1:
                    loss = F.mse_loss(outputs[mask_pos], target)
                else:
                    loss = F.mse_loss(outputs[mask_pos].squeeze(), target)
                # 为回归任务添加权重
                loss = loss * regression_weight
                reconstruction_loss = loss
            else:  # 分类特征
                # 获取该特征的类别数
                num_classes = num_classes_dict.get(mask_pos, 2)  # 默认为2类
                # 计算CE loss并除以log(C)来平衡不同类别数的梯度
                loss = F.cross_entropy(outputs[mask_pos], y[:, mask_pos].long()) / torch.log(torch.tensor(num_classes, dtype=torch.float32, device=x.device))
                reconstruction_loss = loss
    elif task_type == 'reconstruction':
        # 计算所有位置的损失（向后兼容）
        for i, output in enumerate(outputs):
            if v[i] == 0:  # 连续特征
                target = y[:, i:i+1] if output.dim() > 1 else y[:, i]
                loss = F.mse_loss(output, target)
                # 为回归任务添加权重
                loss = loss * regression_weight
                reconstruction_loss = reconstruction_loss + loss
            else:  # 分类特征
                # 获取该特征的类别数
                num_classes = num_classes_dict.get(i, 2)  # 默认为2类
                # 计算CE loss并除以log(C)来平衡不同类别数的梯度
                loss = F.cross_entropy(output, y[:, i].long()) / torch.log(torch.tensor(num_classes, dtype=torch.float32, device=x.device))
                reconstruction_loss = reconstruction_loss + loss
    
    # 计算稀疏性损失（使用group lasso，按每个节点的出度分组）
    sparsity_loss = torch.tensor(0.0, device=x.device, requires_grad=True)
    if task_type == 'reconstruction':
            # 对每个节点的出边（列）做group lasso
            # 每列代表一个节点的出度，作为一个组
        col_groups = torch.sum(torch.abs(mask[0]), dim=0)  # 每列的L1范数 [num_features]
            # Group lasso: 对每列的L2范数求和
        sparsity_loss = torch.sum(torch.sqrt(col_groups + 1e-8))  # 添加小常数避免数值问题
    
    # 计算DAG约束损失（使用NOTEARS方法）
    dag_loss = torch.tensor(0.0, device=x.device, requires_grad=True)
    if task_type == 'reconstruction':
        dag_loss = notears_dag_loss(mask[0])
    
    # 计算正则化损失（alpha * 重建 + beta * (稀疏 + DAG)）
    regularization_loss = alpha * reconstruction_loss + beta * (sparsity_loss + dag_loss)
    
    # 计算预测损失（如果提供了预测目标）
    prediction_loss = torch.tensor(0.0, device=x.device, requires_grad=True)
    if prediction_target is not None and prediction is not None:
        # 根据特征类型判断损失函数，而不是数据类型
        if v is not None and prediction_idx is not None and prediction_idx < len(v):
            target_type = v[prediction_idx]
            if target_type == 0:  # 数值型特征 - 回归
                prediction_loss = F.mse_loss(prediction.squeeze(-1), prediction_target.squeeze(-1))
                # 为回归预测任务添加权重
                prediction_loss = prediction_loss * regression_weight
            else:  # 分类特征 - 分类
                # 对于二分类，根据输出维度选择损失函数
                if prediction.size(-1) == 1:
                    # 单值输出，使用BCEWithLogitsLoss（自动应用sigmoid）
                    prediction_loss = F.binary_cross_entropy_with_logits(prediction.squeeze(-1), prediction_target.squeeze(-1).float())
                else:
                    # 多值输出 [B, num_classes]，使用CrossEntropy（自动应用softmax）
                    # 获取预测目标的类别数
                    num_classes = prediction.size(-1)
                    # 计算CE loss并除以log(C)来平衡不同类别数的梯度
                    prediction_loss = F.cross_entropy(prediction, prediction_target.squeeze(-1).long()) / torch.log(torch.tensor(num_classes, dtype=torch.float32, device=x.device))
        else:
            # 默认按分类处理
            if prediction.size(-1) == 1:
                prediction_loss = F.binary_cross_entropy_with_logits(prediction.squeeze(-1), prediction_target.squeeze(-1).float())
            else:
                # 获取预测目标的类别数
                num_classes = prediction.size(-1)
                # 计算CE loss并除以log(C)来平衡不同类别数的梯度
                prediction_loss = F.cross_entropy(prediction, prediction_target.squeeze(-1).long()) / torch.log(torch.tensor(num_classes, dtype=torch.float32, device=x.device))
    
    # 为CausalPredictor的feature_weights参数手动计算L2正则化
    feature_weights_l2_loss = torch.tensor(0.0, device=x.device, requires_grad=True)
    if task_type == 'prediction' and hasattr(model, 'predictor') and hasattr(model.predictor, 'feature_weights'):
        lambda_l2 = 1e-4  # 基础正则化强度
        
        if mask is not None and prediction_idx is not None:
            # 计算到target的距离
            max_distance = 5
            distances = get_nodes_at_distance(mask[0], prediction_idx, max_distance=max_distance, threshold=0.5, binary_mask_path=binary_mask_path)
            
            # 创建距离权重向量 [num_features]
            num_features = model.predictor.feature_weights.shape[0]
            distance_weights = torch.ones(num_features, device=x.device)
            
            # 记录已分配距离的节点
            assigned_nodes = set()
            
            # 根据距离设置权重：距离越近，正则化强度越小
            for dist, nodes in distances.items():
                if dist == 0:  # target本身，距离为0，正则化最弱
                    for node in nodes:
                        if node < num_features:
                            distance_weights[node] = 0.0  # 距离为0，正则化权重为0
                            assigned_nodes.add(node)
                else:  # 其他距离
                    for node in nodes:
                        if node < num_features:
                            distance_weights[node] = 1.0 * dist
                            assigned_nodes.add(node)
            
            # 没有计算距离的点的距离视为n+1（这里n=3）
            for node in range(num_features):
                if node not in assigned_nodes:
                    distance_weights[node] = 1.0 * (max_distance + 1)  # 距离为4
            
            # 手动计算带距离权重的L2正则化
            weighted_l2_loss = lambda_l2 * torch.sum((model.predictor.feature_weights ** 2) * distance_weights)
            feature_weights_l2_loss = weighted_l2_loss
        else:
            # 如果没有mask或prediction_idx，使用原始L2正则化
            feature_weights_l2_loss = lambda_l2 * torch.sum(model.predictor.feature_weights ** 2)
        
        # 将L2正则化加到prediction_loss中
        prediction_loss = prediction_loss + feature_weights_l2_loss
    
    # 计算总损失
    total_loss = regularization_loss + prediction_loss
    
    loss_components = {
        'reconstruction_loss': reconstruction_loss.item(),
        'sparsity_loss': sparsity_loss.item(),
        'dag_loss': dag_loss.item(),
        'regularization_loss': regularization_loss.item(),
        'prediction_loss': prediction_loss.item() if prediction_target is not None else 0.0,
        'total_loss': total_loss.item()
    }
    
    return total_loss, regularization_loss, prediction_loss, loss_components

def should_update_batch(batch_idx, update_strategy):
    """
    判断当前batch是否应该更新
    
    Args:
        batch_idx: 当前batch索引
        update_strategy: (num, interval, offset) 更新策略
        - num: 更新的batch数量
        - interval: 间隔大小
        - offset: 偏移量，0表示从开始更新，1表示从结束更新
        
    Returns:
        bool: 是否应该更新
    """
    num, interval, offset = update_strategy
    
    if interval <= 0:
        return True  # 总是更新
    
    # 计算当前batch在间隔中的位置（从0开始）
    position_in_interval = (batch_idx % interval)
    
    if offset == 0:
        # 更新前num个batch
        return position_in_interval < num
    else:
        # 更新后num个batch（从interval-num开始）
        return position_in_interval >= (interval - num)

def generate_random_mask_positions(batch_size, num_features, device='cuda'):
    """
    生成随机的mask位置（每个batch只mask一列）
    
    Args:
        batch_size: batch大小
        num_features: 特征数量
        device: 设备
        
    Returns:
        torch.Tensor: shape为[batch_size, 1]的mask位置
    """
    # 为整个batch生成一个随机位置，所有样本使用相同的mask位置
    mask_position = torch.randint(0, num_features, (1,), device=device)
    mask_positions = mask_position.repeat(batch_size, 1)
    return mask_positions

def train_msk_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    v: torch.Tensor,
    num_classes_dict: Dict[int, int],
    test_loader: DataLoader = None,  # 添加测试集参数
    # 超参数
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    num_epochs: int = 30,
    patience: int = 7,
    # 损失权重参数
    alpha: float = 1.0,      # 重建损失权重
    beta: float = 1.0,       # 稀疏性和DAG损失权重
    regression_weight: float = 1.0,  # 回归任务损失权重
    # 更新策略参数
    recon_update_strategy: tuple = (4, 5, 0),  # (num, interval, offset) reconstruction链路更新策略
    pred_update_strategy: tuple = (4, 5, 0),   # (num, interval, offset) prediction链路更新策略
    # 预测相关参数
    prediction_idx=None,     # 预测目标特征索引
    # 优化器参数
    optimizer_name: str = 'adam',
    scheduler_name: str = 'reduce_on_plateau',
    # 其他参数
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    save_dir: Optional[str] = None,
    log_interval: int = 10,
    binary_mask_path: Optional[str] = None,  # 存储binary_adj的文件路径
    log_infer_time: bool = True  # 是否输出推理时间
) -> nn.Module:
    """
    训练模型的主函数，支持重建和预测任务（MSK版本）
    """
    # 设置日志
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # 创建保存目录
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        # 创建训练日志目录
        log_dir = save_dir / 'training_logs'
        log_dir.mkdir(exist_ok=True)
    
    # 将模型移到指定设备
    model = model.to(device)
    
    # 选择优化器
    if optimizer_name.lower() == 'adam':
        # 分离不同类型的参数
        mask_params = [p for n, p in model.named_parameters() if 'mask_logits' in n]
        attention_params = [p for n, p in model.named_parameters() if any(x in n for x in ['q_proj', 'k_proj', 'v_proj'])]
        feature_weights_params = [p for n, p in model.named_parameters() if 'feature_weights' in n]
        predictor_params = [p for n, p in model.named_parameters() 
                          if 'predictor' in n and 'feature_weights' not in n]
        other_params = [p for n, p in model.named_parameters() 
                       if 'mask_logits' not in n and not any(x in n for x in ['q_proj', 'k_proj', 'v_proj']) 
                       and 'predictor' not in n]
        
        optimizer = optim.Adam([
            {'params': other_params, 'weight_decay': weight_decay},
            {'params': mask_params, 'weight_decay': 0.0},
            {'params': attention_params, 'weight_decay': 0.0},
            {'params': predictor_params, 'weight_decay': weight_decay},
            {'params': feature_weights_params, 'weight_decay': 0.0}  # feature_weights不使用weight_decay
        ], lr=learning_rate)
    elif optimizer_name.lower() == 'sgd':
        # 分离不同类型的参数
        mask_params = [p for n, p in model.named_parameters() if 'mask_logits' in n]
        attention_params = [p for n, p in model.named_parameters() if any(x in n for x in ['q_proj', 'k_proj', 'v_proj'])]
        feature_weights_params = [p for n, p in model.named_parameters() if 'feature_weights' in n]
        predictor_params = [p for n, p in model.named_parameters() 
                          if 'predictor' in n and 'feature_weights' not in n]
        other_params = [p for n, p in model.named_parameters() 
                       if 'mask_logits' not in n and not any(x in n for x in ['q_proj', 'k_proj', 'v_proj']) 
                       and 'predictor' not in n]
        
        optimizer = optim.SGD([
            {'params': other_params, 'weight_decay': weight_decay},
            {'params': mask_params, 'weight_decay': 0.0},
            {'params': attention_params, 'weight_decay': 0.0},
            {'params': predictor_params, 'weight_decay': weight_decay},
            {'params': feature_weights_params, 'weight_decay': 0.0}  # feature_weights不使用weight_decay
        ], lr=learning_rate, momentum=0.9)
    else:
        raise ValueError(f"不支持的优化器: {optimizer_name}")
    
    # 选择学习率调度器
    if scheduler_name.lower() == 'reduce_on_plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    elif scheduler_name.lower() == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    else:
        raise ValueError(f"不支持的学习率调度器: {scheduler_name}")
    
    # 早停
    early_stopping = EarlyStopping(patience=patience, mask_generator=model.mask_generator, use_prediction_loss=True)
    
    # 训练循环
    for epoch in range(num_epochs):
        # 更新参数
        model.update_parameters()
        current_params = model.get_parameters()
        
        # 训练阶段
        model.train()
        
        # 用于存储上一次更新时的loss
        last_total_loss = 0
        last_reg_loss = 0
        last_pred_loss = 0
        
        # 记录训练开始时间
        epoch_start_time = time.time()
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            # 从target中获取预测目标（如果指定了预测索引）
            batch_prediction_target = None
            if prediction_idx is not None:
                batch_prediction_target = target[:, prediction_idx]
            
            # 训练阶段
            # 1. 先进行重建任务
            mask_positions = generate_random_mask_positions(data.size(0), data.size(1), device=device)
            
            # 检查是否应该更新reconstruction链路（在第10个epoch后停止更新）
            should_update_recon = should_update_batch(batch_idx, recon_update_strategy) and epoch < 15
            
            if should_update_recon:
                optimizer.zero_grad()
                
                # 在reconstruction链路冻结feature_weights参数
                if hasattr(model, 'predictor') and hasattr(model.predictor, 'feature_weights'):
                    model.predictor.feature_weights.requires_grad_(False)
                
                outputs, prediction, mask = model(data, mask_positions=mask_positions, task_type='reconstruction')
                total_loss, reg_loss, pred_loss, loss_components = compute_loss(
                    model, data, target, v, num_classes_dict, 
                        alpha, beta, regression_weight, device,
                        batch_prediction_target, prediction_idx,
                    mask_positions=mask_positions, task_type='reconstruction', mask=mask
                )
                # 使用总损失进行反向传播
                total_loss.backward()
                optimizer.step()
                
                # 恢复feature_weights参数的梯度计算
                if hasattr(model, 'predictor') and hasattr(model.predictor, 'feature_weights'):
                    model.predictor.feature_weights.requires_grad_(True)
            
                # 记录上一次更新时的loss
                last_total_loss = total_loss.item()
                last_reg_loss = reg_loss.item()
                last_pred_loss = pred_loss.item()
            
            # 2. 再进行预测任务（如果有预测目标）
            if prediction_idx is not None:
                # 检查是否应该更新prediction链路
                should_update_pred = should_update_batch(batch_idx, pred_update_strategy)
                
                if should_update_pred:
                    optimizer.zero_grad()
                    
                    # 在预测链路冻结mask相关参数
                    mask_params_frozen = []
                    for name, param in model.named_parameters():
                        if 'mask_logits' in name or 'mask_generator' in name:
                            if param.requires_grad:
                                param.requires_grad_(False)
                                mask_params_frozen.append(name)
                    
                    outputs_pred, prediction_pred, mask_pred = model(data, target_idx=prediction_idx, task_type='prediction')
                    total_loss_pred, reg_loss_pred, pred_loss_pred, loss_components_pred = compute_loss(
                        model, data, target, v, num_classes_dict, 
                            alpha, beta, regression_weight, device,
                            batch_prediction_target, prediction_idx,
                        task_type='prediction', mask=mask_pred, binary_mask_path=binary_mask_path
                    )
                    # 只使用预测损失进行反向传播
                    pred_loss_pred.backward()
                    optimizer.step()
                    
                    # 恢复mask参数的梯度计算
                    for name in mask_params_frozen:
                        for param_name, param in model.named_parameters():
                            if param_name == name:
                                param.requires_grad_(True)
                                break
            
            # 记录每个batch的数据
            if batch_idx % log_interval == 0:
                logger.info(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
                          f'({100. * batch_idx / len(train_loader):.0f}%)]\t'
                          f'Total Loss: {last_total_loss:.6f}\t'
                          f'Reg Loss: {last_reg_loss:.6f}\t'
                          f'Pred Loss: {last_pred_loss:.6f}')
        
        # 计算并记录训练时间
        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        logger.info(f'Epoch {epoch} time consumption: {epoch_duration:.2f}s')
            
        # 验证阶段
        model.eval()
        val_loss = 0
        val_recon_loss = 0
        val_sparse_loss = 0
        val_dag_loss = 0
        val_reg_loss = 0
        val_pred_loss = 0
        
        # 用于计算准确率和AUC的变量
        val_correct = 0
        val_total = 0
        all_val_targets = []
        all_val_pred_probs = []
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(val_loader):
                data, target = data.to(device), target.to(device)
                
                # 从target中获取预测目标（如果指定了预测索引）
                batch_prediction_target = None
                if prediction_idx is not None:
                    batch_prediction_target = target[:, prediction_idx]
                
                # 验证时只进行预测任务评估
                outputs, prediction, mask = model(data, target_idx=prediction_idx, task_type='prediction')
                total_loss, reg_loss, pred_loss, loss_components = compute_loss(
                    model, data, target, v, num_classes_dict, 
                    alpha, beta, regression_weight, device,
                    batch_prediction_target, prediction_idx,
                    task_type='prediction', mask=mask
                )
                val_loss += total_loss.item()
                val_recon_loss += loss_components['reconstruction_loss']
                val_sparse_loss += loss_components['sparsity_loss']
                val_dag_loss += loss_components['dag_loss']
                val_reg_loss += loss_components['regularization_loss']
                val_pred_loss += loss_components['prediction_loss']
                
                # 同时计算准确率和AUC（如果有预测任务）
                if prediction_idx is not None:
                    pred = prediction.squeeze(-1)
                    target_values = target[:, prediction_idx]
                    
                    # 根据目标特征类型处理预测结果（与验证集逻辑一致）
                    if v is not None and prediction_idx < len(v):
                        target_type = v[prediction_idx]
                        if target_type == 0:  # 数值型特征
                            pred_probs = pred
                            pred_classes = pred
                        else:  # 分类特征
                            if pred.dim() > 1 and pred.size(-1) > 1:
                                # 多值输出 [B, 2]，使用softmax获取概率，argmax获取类别
                                pred_probs = torch.softmax(pred, dim=-1)[:, 1]  # 取类别1的概率
                                pred_classes = pred.argmax(dim=-1)
                            else:
                                # 单值输出，使用sigmoid
                                pred_probs = torch.sigmoid(pred)
                                pred_classes = (pred_probs > 0.5).long().view(-1)
                    else:
                        # 默认按分类处理
                        if pred.dim() > 1 and pred.size(-1) > 1:
                            pred_probs = torch.softmax(pred, dim=-1)[:, 1]
                            pred_classes = pred.argmax(dim=-1)
                        else:
                            pred_probs = torch.sigmoid(pred)
                            pred_classes = (pred_probs > 0.5).long().view(-1)
                    
                    # 计算准确率
                    val_correct += (pred_classes == target_values).sum().item()
                    val_total += target_values.size(0)
                    
                    # 存储AUC计算所需的数据
                    all_val_pred_probs.extend(pred_probs.detach().cpu().numpy())
                    all_val_targets.extend(target_values.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_recon_loss /= len(val_loader)
        val_sparse_loss /= len(val_loader)
        val_dag_loss /= len(val_loader)
        val_reg_loss /= len(val_loader)
        val_pred_loss /= len(val_loader)
        
        # 计算验证集准确率和AUC（如果有预测任务）
        val_accuracy = 0.0
        val_auc = 0.0
        val_mse = 0.0  # 添加MSE用于回归任务
        if prediction_idx is not None:
            # 判断任务类型
            is_regression = v is not None and prediction_idx < len(v) and v[prediction_idx] == 0
            
            if is_regression:
                # 回归任务：计算MSE
                from sklearn.metrics import mean_squared_error
                val_mse = mean_squared_error(all_val_targets, all_val_pred_probs)
                val_accuracy = 0.0  # 回归任务没有准确率概念
                val_auc = 0.0       # 回归任务没有AUC概念
            else:
                # 分类任务：计算准确率和AUC
                val_accuracy = val_correct / val_total if val_total > 0 else 0.0
                
                # 计算验证集AUC
                all_val_targets = np.array(all_val_targets)
                all_val_pred_probs = np.array(all_val_pred_probs)
            
            try:
                from sklearn.metrics import roc_auc_score
                val_auc = roc_auc_score(all_val_targets, all_val_pred_probs)
            except Exception as e:
                val_auc = 0.0
        
        # 计算训练集准确率（如果有预测任务）
        train_accuracy = 0.0
        train_mse = 0.0  # 添加训练集MSE
        if prediction_idx is not None:
            train_correct = 0
            train_total = 0
            all_train_targets = []
            all_train_pred_probs = []
            
            for data, target in train_loader:
                data, target = data.to(device), target.to(device)
                outputs, prediction, mask = model(data, target_idx=prediction_idx, task_type='prediction')
                pred = prediction.squeeze(-1)
                target_values = target[:, prediction_idx]
                
                # 根据目标特征类型处理预测结果（与验证集逻辑一致）
                if v is not None and prediction_idx < len(v):
                    target_type = v[prediction_idx]
                    if target_type == 0:  # 数值型特征
                        pred_classes = pred
                        pred_probs = pred
                    else:  # 分类特征
                        if pred.dim() > 1 and pred.size(-1) > 1:
                            # 多值输出 [B, 2]，使用argmax获取类别
                            pred_classes = pred.argmax(dim=-1)
                            pred_probs = torch.softmax(pred, dim=-1)[:, 1]
                        else:
                            # 单值输出，使用sigmoid
                            pred_probs = torch.sigmoid(pred)
                            pred_classes = (pred_probs > 0.5).long().view(-1)
                else:
                    # 默认按分类处理
                    if pred.dim() > 1 and pred.size(-1) > 1:
                        pred_classes = pred.argmax(dim=-1)
                        pred_probs = torch.softmax(pred, dim=-1)[:, 1]
                    else:
                        pred_probs = torch.sigmoid(pred)
                        pred_classes = (pred_probs > 0.5).long().view(-1)
                
                train_correct += (pred_classes == target_values).sum().item()
                train_total += target_values.size(0)
                
                # 存储用于MSE计算的数据
                all_train_targets.extend(target_values.cpu().numpy())
                all_train_pred_probs.extend(pred_probs.detach().cpu().numpy())
            
            # 判断任务类型并计算相应指标
            is_regression = v is not None and prediction_idx < len(v) and v[prediction_idx] == 0
            if is_regression:
                # 回归任务：计算MSE
                from sklearn.metrics import mean_squared_error
                train_mse = mean_squared_error(all_train_targets, all_train_pred_probs)
                train_accuracy = 0.0  # 回归任务没有准确率概念
            else:
                # 分类任务：计算准确率
                train_accuracy = train_correct / train_total if train_total > 0 else 0.0
                train_mse = 0.0  # 分类任务没有MSE概念
        
        # 更新学习率
        if scheduler_name.lower() == 'reduce_on_plateau':
            # 基于预测损失进行学习率调度
            scheduler.step(val_pred_loss)
        else:
            scheduler.step()
        
        # 测试集评估（如果提供了测试集）
        test_results = None
        if test_loader is not None and prediction_idx is not None:
            test_results = evaluate_test_set(model, test_loader, prediction_idx, device, v, log_infer_time)
        
        # 打印训练信息
        if prediction_idx is not None:
            # 判断任务类型
            is_regression = v is not None and prediction_idx < len(v) and v[prediction_idx] == 0
            
            if is_regression:
                # 回归任务输出
                test_info = f'Test MSE: {test_results["mse"]:.6f}' if test_results else ''
                logger.info(f'Epoch: {epoch}\t'
                           f'Val Loss: {val_loss:.6f}\t'
                           f'Train MSE: {train_mse:.6f}\t'
                           f'Val MSE: {val_mse:.6f}\t'
                           f'{test_info}')
            else:
                # 分类任务输出
                test_info = f'Test Acc: {test_results["acc"]:.4f} Test AUC: {test_results["auc"]:.4f}' if test_results else ''
                logger.info(f'Epoch: {epoch}\t'
                            f'Val Loss: {val_loss:.6f}\t'
                            f'Train Acc: {train_accuracy:.4f}\t'
                            f'Val Acc: {val_accuracy:.4f}\t'
                            f'Val AUC: {val_auc:.4f}\t'
                            f'{test_info}')
        else:
            logger.info(f'Epoch: {epoch}\t'
                       f'Val Loss: {val_loss:.6f}\t'
                       f'Last Total Loss: {last_total_loss:.6f}\t'
                       f'Last Reg Loss: {last_reg_loss:.6f}\t'
                       f'Last Pred Loss: {last_pred_loss:.6f}')
        
        # 保存最佳模型
        if save_dir:
            # 基于预测损失保存最佳模型
            if val_pred_loss < early_stopping.val_loss_min:
                early_stopping.val_loss_min = val_pred_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'val_loss': val_loss,
                    'val_prediction_loss': val_pred_loss,
                    'mask_params': current_params,
                }, save_dir / 'best_model.pth')
        
        # 早停检查
        early_stopping(val_loss, val_pred_loss)
        if early_stopping.early_stop:
            logger.info("Early stopping triggered")
            break
    
    # 加载最佳模型
    if save_dir:
        checkpoint = torch.load(save_dir / 'best_model.pth')
        model.load_state_dict(checkpoint['model_state_dict'])
    
    return model 

def evaluate_test_set(model, test_loader, target_idx, device, v=None, log_infer_time=False):
    """
    评估测试集性能，返回AUC、ACC（分类）或MSE（回归）
    
    Args:
        model: 模型
        test_loader: 测试数据加载器
        target_idx: 目标特征索引
        device: 设备
        v: 特征类型向量，用于判断目标特征类型
        log_infer_time: 是否输出推理时间
    
    Returns:
        dict: 包含测试指标的字典
    """
    import time
    import logging
    logger = logging.getLogger(__name__)
    model.eval()
    all_targets = []
    all_pred_probs = []
    all_pred_classes = []
    
    # 统计推理时间
    start_time = time.time()
    num_samples = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            num_samples += data.size(0)
            # 获取预测结果
            outputs, prediction, mask = model(data, target_idx=target_idx, task_type='prediction')
            pred = prediction.squeeze(-1)
            target_values = target[:, target_idx]
            
            # 根据目标特征类型处理预测结果
            if v is not None and target_idx < len(v):
                target_type = v[target_idx]
                if target_type == 0:  # 数值型特征 - 回归
                    pred_probs = pred
                    pred_classes = pred  # 回归任务没有类别概念
                else:  # 分类特征
                    if pred.dim() > 1 and pred.size(-1) > 1:
                        # 多分类情况
                        pred_probs = torch.softmax(pred, dim=-1)[:, 1]  # 取类别1的概率
                        pred_classes = pred.argmax(dim=-1)
                    else:
                        # 二分类情况
                        pred_probs = torch.sigmoid(pred) if pred.size(-1) == 1 else pred
                        pred_classes = (pred_probs > 0.5).long().view(-1)
            else:
                # 默认按分类处理
                if pred.dim() > 1 and pred.size(-1) > 1:
                    pred_probs = torch.softmax(pred, dim=-1)[:, 1]
                    pred_classes = pred.argmax(dim=-1)
                else:
                    pred_probs = torch.sigmoid(pred) if pred.size(-1) == 1 else pred
                    pred_classes = (pred_probs > 0.5).long().view(-1)
            
            # 存储结果
            all_pred_probs.extend(pred_probs.detach().cpu().numpy())
            all_pred_classes.extend(pred_classes.detach().cpu().numpy())
            all_targets.extend(target_values.cpu().numpy())
    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / num_samples if num_samples > 0 else 0.0
    if log_infer_time:
        logger.info(f"[Test] 推理总耗时: {total_time:.4f}s, 平均每样本耗时: {avg_time*1000:.4f}ms")
    
    all_targets = np.array(all_targets)
    all_pred_probs = np.array(all_pred_probs)
    all_pred_classes = np.array(all_pred_classes)
    
    # 判断任务类型
    is_regression = v is not None and target_idx < len(v) and v[target_idx] == 0
    
    results = {}
    
    if is_regression:
        # 回归任务：计算MSE
        from sklearn.metrics import mean_squared_error
        mse = mean_squared_error(all_targets, all_pred_probs)
        results['mse'] = mse
        results['auc'] = 0.0  # 回归任务没有AUC
        results['acc'] = 0.0  # 回归任务没有准确率
    else:
        # 分类任务：计算AUC和准确率
        try:
            from sklearn.metrics import roc_auc_score, accuracy_score
            auc = roc_auc_score(all_targets, all_pred_probs)
            acc = accuracy_score(all_targets, all_pred_classes)
        except Exception:
            auc = 0.0
            acc = 0.0
        
        results['auc'] = auc
        results['acc'] = acc
        results['mse'] = 0.0  # 分类任务没有MSE
    
    return results 