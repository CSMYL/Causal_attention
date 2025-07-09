import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
import torch.nn.functional as F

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
    
    for i in range(1, 10):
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

def compute_loss(model, x, y, v, num_classes_dict, alpha=1.0, beta=1.0, device='cuda', 
                prediction_target=None, prediction_idx=None, mask_positions=None, task_type='reconstruction'):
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
        # 只计算被mask位置的损失
        for b in range(x.size(0)):
            for pos in mask_positions[b]:
                if pos < len(outputs) and outputs[pos] is not None:
                    if v[pos] == 0:  # 连续特征
                        target = y[b, pos:pos+1] if outputs[pos].dim() > 1 else y[b, pos]
                        # 确保target和outputs[pos][b:b+1]的尺寸匹配
                        if outputs[pos].dim() > 1:
                            loss = F.mse_loss(outputs[pos][b:b+1], target)
                        else:
                            loss = F.mse_loss(outputs[pos][b:b+1].squeeze(), target)
                        reconstruction_loss = reconstruction_loss + loss
                    else:  # 分类特征
                        loss = F.cross_entropy(outputs[pos][b:b+1], y[b:b+1, pos].long())
                        reconstruction_loss = reconstruction_loss + loss
        reconstruction_loss = reconstruction_loss / x.size(0)  # 对batch取平均
    elif task_type == 'reconstruction':
        # 计算所有位置的损失（向后兼容）
        for i, output in enumerate(outputs):
            if v[i] == 0:  # 连续特征
                target = y[:, i:i+1] if output.dim() > 1 else y[:, i]
                loss = F.mse_loss(output, target)
                reconstruction_loss = reconstruction_loss + loss
            else:  # 分类特征
                loss = F.cross_entropy(output, y[:, i].long())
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
            else:  # 分类特征 - 分类
                # 对于二分类，根据输出维度选择损失函数
                if prediction.size(-1) == 1:
                    # 单值输出，使用BCEWithLogitsLoss（自动应用sigmoid）
                    prediction_loss = F.binary_cross_entropy_with_logits(prediction.squeeze(-1), prediction_target.squeeze(-1).float())
                else:
                    # 多值输出 [B, 2]，使用CrossEntropy（自动应用softmax）
                    prediction_loss = F.cross_entropy(prediction, prediction_target.squeeze(-1).long())
        else:
            # 默认按分类处理
            if prediction.size(-1) == 1:
                prediction_loss = F.binary_cross_entropy_with_logits(prediction.squeeze(-1), prediction_target.squeeze(-1).float())
            else:
                prediction_loss = F.cross_entropy(prediction, prediction_target.squeeze(-1).long())
    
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

def generate_random_mask_positions(batch_size, num_features, num_masked=2, device='cuda'):
    """
    生成随机的mask位置
    
    Args:
        batch_size: batch大小
        num_features: 特征数量
        num_masked: 每个样本mask的特征数量
        device: 设备
        
    Returns:
        torch.Tensor: shape为[batch_size, num_masked]的mask位置
    """
    mask_positions = torch.zeros(batch_size, num_masked, dtype=torch.long, device=device)
    for b in range(batch_size):
        # 随机选择num_masked个不重复的位置
        positions = torch.randperm(num_features, device=device)[:num_masked]
        mask_positions[b] = positions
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
    # 预测相关参数
    prediction_idx=None,     # 预测目标特征索引
    # 优化器参数
    optimizer_name: str = 'adam',
    scheduler_name: str = 'reduce_on_plateau',
    # 其他参数
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    save_dir: Optional[str] = None,
    log_interval: int = 10
) -> Tuple[nn.Module, Dict[str, List[float]]]:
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
        predictor_params = [p for n, p in model.named_parameters() if 'predictor' in n]
        other_params = [p for n, p in model.named_parameters() 
                       if 'mask_logits' not in n and not any(x in n for x in ['q_proj', 'k_proj', 'v_proj']) and 'predictor' not in n]
        
        optimizer = optim.Adam([
            {'params': other_params, 'weight_decay': weight_decay},
            {'params': mask_params, 'weight_decay': 0.0},
            {'params': attention_params, 'weight_decay': 0.0},
            {'params': predictor_params, 'weight_decay': weight_decay}
        ], lr=learning_rate)
    elif optimizer_name.lower() == 'sgd':
        # 分离不同类型的参数
        mask_params = [p for n, p in model.named_parameters() if 'mask_logits' in n]
        attention_params = [p for n, p in model.named_parameters() if any(x in n for x in ['q_proj', 'k_proj', 'v_proj'])]
        predictor_params = [p for n, p in model.named_parameters() if 'predictor' in n]
        other_params = [p for n, p in model.named_parameters() 
                       if 'mask_logits' not in n and not any(x in n for x in ['q_proj', 'k_proj', 'v_proj']) and 'predictor' not in n]
        
        optimizer = optim.SGD([
            {'params': other_params, 'weight_decay': weight_decay},
            {'params': mask_params, 'weight_decay': 0.0},
            {'params': attention_params, 'weight_decay': 0.0},
            {'params': predictor_params, 'weight_decay': weight_decay}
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
    
    # 训练历史记录
    history = {
        'train_loss': [],
        'val_loss': [],
        'learning_rates': [],
        'reconstruction_loss': [],
        'sparsity_loss': [],
        'dag_loss': [],
        'regularization_loss': [],
        'prediction_loss': [],
        'train_accuracy': [],
        'val_accuracy': [],
        'val_auc': [],  # 添加验证集AUC记录
        'train_mse': [],  # 添加训练集MSE
        'val_mse': [],    # 添加验证集MSE
        'mask_params': [],  # 记录mask生成器的参数
        'batch_masks': [],  # 添加mask记录
        'batch_losses': []  # 添加batch损失记录
    }
    
    # 训练循环
    for epoch in range(num_epochs):
        # 更新参数
        model.update_parameters()
        current_params = model.get_parameters()
        
        # 训练阶段
        model.train()
        train_loss = 0
        epoch_recon_loss = 0
        epoch_sparse_loss = 0
        epoch_dag_loss = 0
        epoch_reg_loss = 0
        epoch_pred_loss = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            # 从target中获取预测目标（如果指定了预测索引）
            batch_prediction_target = None
            if prediction_idx is not None:
                batch_prediction_target = target[:, prediction_idx]
            
            # 训练阶段
            # 1. 先进行重建任务
            mask_positions = generate_random_mask_positions(data.size(0), data.size(1), num_masked=1, device=device)
            
            optimizer.zero_grad()
            outputs, prediction, mask = model(data, mask_positions=mask_positions, task_type='reconstruction')
            total_loss, reg_loss, pred_loss, loss_components = compute_loss(
                model, data, target, v, num_classes_dict, 
                alpha, beta, device,
                batch_prediction_target, prediction_idx,
                mask_positions=mask_positions, task_type='reconstruction'
            )
            # 使用总损失进行反向传播
            total_loss.backward()
            optimizer.step()
            
            # 记录重建任务的损失
            train_loss += total_loss.item()
            epoch_recon_loss += loss_components['reconstruction_loss']
            epoch_sparse_loss += loss_components['sparsity_loss']
            epoch_dag_loss += loss_components['dag_loss']
            epoch_reg_loss += loss_components['regularization_loss']
            epoch_pred_loss += loss_components['prediction_loss']
            
            # 2. 再进行预测任务（如果有预测目标）
            if prediction_idx is not None:
                optimizer.zero_grad()
                outputs_pred, prediction_pred, mask_pred = model(data, target_idx=prediction_idx, task_type='prediction')
                total_loss_pred, reg_loss_pred, pred_loss_pred, loss_components_pred = compute_loss(
                    model, data, target, v, num_classes_dict, 
                    alpha, beta, device,
                    batch_prediction_target, prediction_idx,
                    task_type='prediction'
                )
                # 只使用预测损失进行反向传播
                pred_loss_pred.backward()
                optimizer.step()
            
            # 记录每个batch的数据
            history['batch_masks'].append(mask.detach().cpu().numpy())
            history['batch_losses'].append(total_loss.item())
            
            if batch_idx % log_interval == 0:
                logger.info(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
                          f'({100. * batch_idx / len(train_loader):.0f}%)]\t'
                          f'Total Loss: {total_loss.item():.6f}\t'
                          f'Reg Loss: {reg_loss.item():.6f}\t'
                          f'Pred Loss: {pred_loss.item():.6f}')
            
            # 每100个batch保存一次中间数据
            if batch_idx % 1000 == 0 and save_dir:
                np.savez(
                    log_dir / f'batch_logs_epoch_{epoch}_batch_{batch_idx}.npz',
                    mask=mask.detach().cpu().numpy(),
                    total_loss=total_loss.item(),
                    reg_loss=reg_loss.item(),
                    pred_loss=pred_loss.item()
                )
        
        # 计算平均损失
        train_loss /= len(train_loader)
        epoch_recon_loss /= len(train_loader)
        epoch_sparse_loss /= len(train_loader)
        epoch_dag_loss /= len(train_loader)
        epoch_reg_loss /= len(train_loader)
        epoch_pred_loss /= len(train_loader)
        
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
                    alpha, beta, device,
                    batch_prediction_target, prediction_idx,
                    task_type='prediction'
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
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['learning_rates'].append(optimizer.param_groups[0]['lr'])
        history['reconstruction_loss'].append(epoch_recon_loss)
        history['sparsity_loss'].append(epoch_sparse_loss)
        history['dag_loss'].append(epoch_dag_loss)
        history['regularization_loss'].append(epoch_reg_loss)
        history['prediction_loss'].append(epoch_pred_loss)
        history['train_accuracy'].append(train_accuracy)
        history['val_accuracy'].append(val_accuracy)
        history['val_auc'].append(val_auc)
        history['train_mse'].append(train_mse)  # 添加训练集MSE
        history['val_mse'].append(val_mse)      # 添加验证集MSE
        history['mask_params'].append(current_params)
        
        # 测试集评估（如果提供了测试集）
        test_results = None
        if test_loader is not None and prediction_idx is not None:
            test_results = evaluate_test_set(model, test_loader, prediction_idx, device, v)
        
        # 打印训练信息
        if prediction_idx is not None:
            # 判断任务类型
            is_regression = v is not None and prediction_idx < len(v) and v[prediction_idx] == 0
            
            if is_regression:
                # 回归任务输出
                test_info = f'Test MSE: {test_results["mse"]:.6f}' if test_results else ''
                logger.info(f'Epoch: {epoch}\t'
                            f'Train Loss: {train_loss:.6f}\t'
                            f'Val Loss: {val_loss:.6f}\t'
                            f'Train MSE: {train_mse:.6f}\t'
                            f'Val MSE: {val_mse:.6f}\t'
                            f'Pred Loss: {epoch_pred_loss:.6f}\t'
                            f'{test_info}')
            else:
                # 分类任务输出
                test_info = f'Test Acc: {test_results["acc"]:.4f} Test AUC: {test_results["auc"]:.4f}' if test_results else ''
                logger.info(f'Epoch: {epoch}\t'
                            f'Train Loss: {train_loss:.6f}\t'
                            f'Val Loss: {val_loss:.6f}\t'
                            f'Train Acc: {train_accuracy:.4f}\t'
                            f'Val Acc: {val_accuracy:.4f}\t'
                            f'Val AUC: {val_auc:.4f}\t'
                            f'Pred Loss: {epoch_pred_loss:.6f}\t'
                            f'{test_info}')
        else:
            logger.info(f'Epoch: {epoch}\t'
                       f'Train Loss: {train_loss:.6f}\t'
                       f'Val Loss: {val_loss:.6f}\t'
                       f'Recon: {epoch_recon_loss:.6f}\t'
                       f'Sparse: {epoch_sparse_loss:.6f}\t'
                       f'DAG: {epoch_dag_loss:.6f}\t'
                       f'Reg: {epoch_reg_loss:.6f}')
        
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
    
    return model, history 

def evaluate_test_set(model, test_loader, target_idx, device, v=None):
    """
    评估测试集性能，返回AUC、ACC（分类）或MSE（回归）
    
    Args:
        model: 模型
        test_loader: 测试数据加载器
        target_idx: 目标特征索引
        device: 设备
        v: 特征类型向量，用于判断目标特征类型
    
    Returns:
        dict: 包含测试指标的字典
    """
    model.eval()
    all_targets = []
    all_pred_probs = []
    all_pred_classes = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            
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