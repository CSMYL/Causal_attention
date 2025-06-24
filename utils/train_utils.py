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

def compute_prediction_accuracy(model, data_loader, target_idx, device):
    """
    计算预测准确率，用于验证过程中的评估
    
    Args:
        model: 模型
        data_loader: 数据加载器
        target_idx: 目标特征索引
        device: 设备
    
    Returns:
        float: 准确率
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            
            # 获取预测结果
            outputs, prediction, mask = model(data, target_idx=target_idx)
            
            # 获取目标特征的真实值
            target_values = target[:, target_idx]
            
            # 将预测结果转换为类别（对于二分类）
            if prediction.size(-1) == 1:  # 二分类
                pred_classes = (prediction.squeeze(-1) > 0.5).long()
            else:  # 多分类
                pred_classes = torch.argmax(prediction, dim=-1)
            
            correct += (pred_classes == target_values).sum().item()
            total += target_values.size(0)
    
    return correct / total if total > 0 else 0.0

def compute_loss(model, x, y, v, num_classes_dict, lambda_sparse=0.1, rho=1.0, alpha=1.0, device='cuda', 
                prediction_target=None, prediction_idx=None, reg_coefficient=1.0):
    """
    计算总损失，包括重建损失、稀疏性损失、DAG约束损失和预测损失（可选）
    
    Args:
        model: 模型
        x: 输入数据
        y: 重建目标
        v: 特征类型向量
        num_classes_dict: 分类特征类别数字典
        lambda_sparse: 稀疏性损失权重
        rho: DAG约束损失权重
        alpha: 其他权重
        device: 设备
        prediction_target: 预测目标标签 [B, 1] 或 None
        prediction_idx: 预测目标特征索引，None表示不进行预测
        reg_coefficient: 正则化损失系数
    """
    # 前向传播
    if prediction_target is not None and prediction_idx is not None:
        outputs, prediction, mask = model(x, target_idx=prediction_idx)  # 包含预测输出
    else:
        outputs, mask = model(x)  # 只有重建输出
        prediction = None
    
    # 计算重建损失
    reconstruction_loss = 0.0
    for i, output in enumerate(outputs):
        if v[i] == 0:  # 连续特征
            # 使用MSE损失
            target = y[:, i:i+1] if output.dim() > 1 else y[:, i]
            loss = F.mse_loss(output, target)
            reconstruction_loss += loss
        else:  # 分类特征
            # 使用交叉熵损失
            loss = F.cross_entropy(output, y[:, i].long())
            reconstruction_loss += loss
    
    # 计算稀疏性损失（使用group lasso，按每个节点的出度分组）
    sparsity_loss = 0.0
    for b in range(mask.size(0)):
        # 对每个节点的出边（列）做group lasso
        # 每列代表一个节点的出度，作为一个组
        col_groups = torch.sum(torch.abs(mask[b]), dim=0)  # 每列的L1范数 [num_features]
        # Group lasso: 对每列的L2范数求和
        sparsity_loss += torch.sum(torch.sqrt(col_groups + 1e-8))  # 添加小常数避免数值问题
    sparsity_loss = sparsity_loss / mask.size(0)  # 对batch取平均
    
    # 计算DAG约束损失（使用NOTEARS方法）
    dag_loss = 0.0
    for b in range(mask.size(0)):
        dag_loss += notears_dag_loss(mask[b])
    dag_loss = dag_loss / mask.size(0)  # 对batch取平均
    
    # 计算正则化损失（重建+稀疏+DAG）
    regularization_loss = reg_coefficient * (reconstruction_loss + lambda_sparse * sparsity_loss + rho * dag_loss)
    
    # 计算预测损失（如果提供了预测目标）
    prediction_loss = 0.0
    if prediction_target is not None and prediction is not None:
        if prediction_target.dtype == torch.long:  # 分类预测
            prediction_loss = F.cross_entropy(prediction.squeeze(-1), prediction_target.squeeze(-1))
        else:  # 回归预测
            prediction_loss = F.mse_loss(prediction.squeeze(-1), prediction_target.squeeze(-1))
    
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

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    v: torch.Tensor,
    num_classes_dict: Dict[int, int],
    # 超参数
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    num_epochs: int = 30,
    patience: int = 7,
    # DAG相关参数
    lambda_sparse: float = 1,
    rho: float = 2.0,
    alpha: float = 2.0,
    # 预测相关参数
    prediction_idx=None,     # 预测目标特征索引
    alternate_training: bool = False,  # 是否交替训练
    reg_coefficient: float = 1.0,  # 正则化损失系数
    # 优化器参数
    optimizer_name: str = 'adam',
    scheduler_name: str = 'reduce_on_plateau',
    # 其他参数
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    save_dir: Optional[str] = None,
    log_interval: int = 10
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """
    训练模型的主函数，支持重建和预测任务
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
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    elif scheduler_name.lower() == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    else:
        raise ValueError(f"不支持的学习率调度器: {scheduler_name}")
    
    # 早停
    early_stopping = EarlyStopping(patience=patience, mask_generator=model.mask_generator, use_prediction_loss=prediction_idx is not None)
    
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
            
            if alternate_training and prediction_idx is not None:
                # 交替训练模式
                if batch_idx % 2 == 0:
                    # 重建任务
                    optimizer.zero_grad()
                    outputs, prediction, mask = model(data, target_idx=prediction_idx)
                    total_loss, reg_loss, pred_loss, loss_components = compute_loss(
                        model, data, target, v, num_classes_dict, 
                        lambda_sparse, rho, alpha, device,
                        batch_prediction_target, prediction_idx, reg_coefficient=reg_coefficient
                    )
                    # 只使用正则化损失进行反向传播
                    reg_loss.backward()
                    optimizer.step()
                    
                    # 记录损失
                    train_loss += total_loss.item()
                    epoch_recon_loss += loss_components['reconstruction_loss']
                    epoch_sparse_loss += loss_components['sparsity_loss']
                    epoch_dag_loss += loss_components['dag_loss']
                    epoch_reg_loss += loss_components['regularization_loss']
                    epoch_pred_loss += loss_components['prediction_loss']
                    
                else:
                    # 预测任务
                    optimizer.zero_grad()
                    outputs, prediction, mask = model(data, target_idx=prediction_idx)
                    total_loss, reg_loss, pred_loss, loss_components = compute_loss(
                        model, data, target, v, num_classes_dict, 
                        lambda_sparse, rho, alpha, device,
                        batch_prediction_target, prediction_idx, reg_coefficient=reg_coefficient
                    )
                    # # 冻结mask参数
                    # for name, param in model.named_parameters():
                    #     if 'mask_logits' in name:
                    #         param.requires_grad = False
                    pred_loss.backward()
                    optimizer.step()
                    # for name, param in model.named_parameters():
                    #     if 'mask_logits' in name:
                    #         param.requires_grad = True
                    
                    # 记录损失
                    train_loss += total_loss.item()
                    epoch_recon_loss += loss_components['reconstruction_loss']
                    epoch_sparse_loss += loss_components['sparsity_loss']
                    epoch_dag_loss += loss_components['dag_loss']
                    epoch_reg_loss += loss_components['regularization_loss']
                    epoch_pred_loss += loss_components['prediction_loss']
            else:
                # 联合训练模式（默认）
                optimizer.zero_grad()
                if prediction_idx is not None:
                    outputs, prediction, mask = model(data, target_idx=prediction_idx)
                else:
                    outputs, prediction, mask = model(data)
                total_loss, reg_loss, pred_loss, loss_components = compute_loss(
                    model, data, target, v, num_classes_dict, 
                    lambda_sparse, rho, alpha, device,
                    batch_prediction_target, prediction_idx, reg_coefficient=reg_coefficient
                )
            
                # 使用总损失进行反向传播
                total_loss.backward()
            optimizer.step()
            
            # 累加各个损失
                train_loss += total_loss.item()
            epoch_recon_loss += loss_components['reconstruction_loss']
            epoch_sparse_loss += loss_components['sparsity_loss']
            epoch_dag_loss += loss_components['dag_loss']
                epoch_reg_loss += loss_components['regularization_loss']
                epoch_pred_loss += loss_components['prediction_loss']
            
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
            if batch_idx % 100 == 0 and save_dir:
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
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(val_loader):
                data, target = data.to(device), target.to(device)
                
                # 从target中获取预测目标（如果指定了预测索引）
                batch_prediction_target = None
                if prediction_idx is not None:
                    batch_prediction_target = target[:, prediction_idx]
                
                total_loss, reg_loss, pred_loss, loss_components = compute_loss(
                    model, data, target, v, num_classes_dict, 
                    lambda_sparse, rho, alpha, device,
                    batch_prediction_target, prediction_idx, reg_coefficient=reg_coefficient
                )
                val_loss += total_loss.item()
                val_recon_loss += loss_components['reconstruction_loss']
                val_sparse_loss += loss_components['sparsity_loss']
                val_dag_loss += loss_components['dag_loss']
                val_reg_loss += loss_components['regularization_loss']
                val_pred_loss += loss_components['prediction_loss']
        
        val_loss /= len(val_loader)
        val_recon_loss /= len(val_loader)
        val_sparse_loss /= len(val_loader)
        val_dag_loss /= len(val_loader)
        val_reg_loss /= len(val_loader)
        val_pred_loss /= len(val_loader)
        
        # 计算准确率（如果有预测任务）
        train_accuracy = 0.0
        val_accuracy = 0.0
        if prediction_idx is not None:
            train_accuracy = compute_prediction_accuracy(model, train_loader, prediction_idx, device)
            val_accuracy = compute_prediction_accuracy(model, val_loader, prediction_idx, device)
        
        # 更新学习率
        if scheduler_name.lower() == 'reduce_on_plateau':
            # 选择用于学习率调度的损失
            if prediction_idx is not None:
                scheduler.step(val_pred_loss)
            else:
            scheduler.step(val_loss)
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
        history['mask_params'].append(current_params)
        
        # 打印训练信息
        if prediction_idx is not None:
            logger.info(f'Epoch: {epoch}\t'
                       f'Train Loss: {train_loss:.6f}\t'
                       f'Val Loss: {val_loss:.6f}\t'
                       f'Train Acc: {train_accuracy:.4f}\t'
                       f'Val Acc: {val_accuracy:.4f}\t'
                       f'Pred Loss: {epoch_pred_loss:.6f}')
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
            # 选择用于保存最佳模型的损失
            if prediction_idx is not None and val_pred_loss < early_stopping.val_loss_min:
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
            elif prediction_idx is None and val_loss < early_stopping.val_loss_min:
            early_stopping.val_loss_min = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': val_loss,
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