import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import logging
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, mean_squared_error, mean_absolute_error, r2_score

class EarlyStopping:
    """早停机制"""
    def __init__(self, patience=7, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

def evaluate_prediction_accuracy(model, data_loader, target_idx, device, v=None):
    """
    评估预测准确率（支持分类和回归）
    """
    model.eval()
    all_targets = []
    all_predictions = []
    all_pred_probs = []
    infer_start = time.time()
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            # 获取预测结果
            prediction = model(data, target_idx=target_idx)
            pred = prediction.squeeze(-1)
            # 获取目标特征的真实值（现在target就是目标值）
            target_values = target.squeeze(-1)  # [B]
            # 根据目标特征类型处理预测结果
            if v is not None and target_idx < len(v):
                target_type = v[target_idx]
                if target_type == 0:  # 数值型特征
                    pred_values = pred
                    pred_labels = pred
                else:  # 分类特征
                    if pred.dim() > 1 and pred.size(-1) > 1:
                        pred_probs = torch.softmax(pred, dim=-1)[:, 1]
                        pred_labels = pred.argmax(dim=-1)
                    else:
                        pred_probs = torch.sigmoid(pred)
                        pred_labels = (pred_probs > 0.5).long().view(-1)
            else:
                # 默认按分类处理
                if pred.dim() > 1 and pred.size(-1) > 1:
                    pred_probs = torch.softmax(pred, dim=-1)[:, 1]
                    pred_labels = pred.argmax(dim=-1)
                else:
                    pred_probs = torch.sigmoid(pred)
                    pred_labels = (pred_probs > 0.5).long().view(-1)
            # 存储结果
            if v is not None and target_idx < len(v) and v[target_idx] == 0:
                all_pred_probs.extend(pred_values.detach().cpu().numpy())
                all_predictions.extend(pred_values.detach().cpu().numpy())
            else:
                all_pred_probs.extend(pred_probs.detach().cpu().numpy())
                all_predictions.extend(pred_labels.detach().cpu().numpy())
            all_targets.extend(target_values.cpu().numpy())
    infer_end = time.time()
    infer_time = infer_end - infer_start
    num_samples = len(data_loader.dataset)
    logging.info(f"推理总耗时: {infer_time:.2f} 秒，平均每样本: {infer_time/num_samples:.4f} 秒")
    all_targets = np.array(all_targets)
    all_predictions = np.array(all_predictions)
    all_pred_probs = np.array(all_pred_probs)
    
    # 根据目标特征类型计算不同的评估指标
    if v is not None and target_idx < len(v) and v[target_idx] == 0:
        # 数值型特征 - 回归任务
        mse = mean_squared_error(all_targets, all_predictions)
        mae = mean_absolute_error(all_targets, all_predictions)
        r2 = r2_score(all_targets, all_predictions)
        rmse = np.sqrt(mse)
        
        return {
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'rmse': rmse
        }
    else:
        # 分类特征 - 分类任务
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_targets, all_predictions, average='binary'
        )
        accuracy = accuracy_score(all_targets, all_predictions)
        
        # 计算AUC（二分类）
        try:
            auc = roc_auc_score(all_targets, all_pred_probs)
        except Exception:
            auc = 0.0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc
        }

def train_baseline_model(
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
    # 预测相关参数
    prediction_idx=None,
    # 优化器参数
    optimizer_name: str = 'adam',
    scheduler_name: str = 'reduce_on_plateau',
    # 其他参数
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    save_dir: Optional[str] = None,
    log_interval: int = 10
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """
    训练baseline模型的主函数
    """
    # 设置日志
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # 创建保存目录
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    
    # 将模型移到指定设备
    model = model.to(device)
    
    # 选择优化器
    if optimizer_name.lower() == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_name.lower() == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay, momentum=0.9)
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
    early_stopping = EarlyStopping(patience=patience)
    
    # 训练历史记录
    history = {
        'train_loss': [],
        'val_loss': [],
        'learning_rates': [],
        'train_accuracy': [],
        'val_accuracy': [],
        'train_mse': [],
        'val_mse': []
    }
    
    # 训练循环
    for epoch in range(num_epochs):
        # 记录训练开始时间
        epoch_start_time = time.time()
        
        # 训练阶段
        model.train()
        train_loss = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            # 获取预测目标（现在target就是目标值）
            batch_prediction_target = target.squeeze(-1)  # [B]
            
            optimizer.zero_grad()
            
            # 前向传播
            prediction = model(data, target_idx=prediction_idx)
            
            # 计算损失
            if prediction_idx is not None and batch_prediction_target is not None:
                # 根据目标特征类型判断损失函数
                if v is not None and prediction_idx < len(v):
                    target_type = v[prediction_idx]
                    if target_type == 0:  # 数值型特征 - 回归
                        loss = F.mse_loss(prediction.squeeze(-1), batch_prediction_target)
                    else:  # 分类特征 - 分类
                        if prediction.size(-1) == 1:
                            loss = F.binary_cross_entropy_with_logits(prediction.squeeze(-1), batch_prediction_target.float())
                        else:
                            loss = F.cross_entropy(prediction, batch_prediction_target.long())
                else:
                    # 默认按分类处理
                    if prediction.size(-1) == 1:
                        loss = F.binary_cross_entropy_with_logits(prediction.squeeze(-1), batch_prediction_target.float())
                    else:
                        loss = F.cross_entropy(prediction, batch_prediction_target.long())
            else:
                # 如果没有指定预测目标，使用默认损失
                loss = F.mse_loss(prediction.squeeze(-1), target.squeeze(-1))
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if batch_idx % log_interval == 0:
                logger.info(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
                          f'({100. * batch_idx / len(train_loader):.0f}%)]\t'
                          f'Loss: {loss.item():.6f}')
        
        # 计算并记录训练时间
        epoch_end_time = time.time()
        epoch_duration = epoch_end_time - epoch_start_time
        logger.info(f'Epoch {epoch} time consumption: {epoch_duration:.2f}s')
        
        # 计算平均训练损失
        train_loss /= len(train_loader)
        
        # 验证阶段
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                
                # 获取预测目标
                batch_prediction_target = target.squeeze(-1)  # [B]
                
                # 前向传播
                prediction = model(data, target_idx=prediction_idx)
                
                # 计算损失
                if prediction_idx is not None and batch_prediction_target is not None:
                    if v is not None and prediction_idx < len(v):
                        target_type = v[prediction_idx]
                        if target_type == 0:  # 数值型特征 - 回归
                            loss = F.mse_loss(prediction.squeeze(-1), batch_prediction_target)
                        else:  # 分类特征 - 分类
                            if prediction.size(-1) == 1:
                                loss = F.binary_cross_entropy_with_logits(prediction.squeeze(-1), batch_prediction_target.float())
                            else:
                                loss = F.cross_entropy(prediction, batch_prediction_target.long())
                    else:
                        if prediction.size(-1) == 1:
                            loss = F.binary_cross_entropy_with_logits(prediction.squeeze(-1), batch_prediction_target.float())
                        else:
                            loss = F.cross_entropy(prediction, batch_prediction_target.long())
                else:
                    loss = F.mse_loss(prediction.squeeze(-1), target.squeeze(-1))
                
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        # 计算训练集和验证集的评估指标
        train_metrics = evaluate_prediction_accuracy(model, train_loader, prediction_idx, device, v)
        val_metrics = evaluate_prediction_accuracy(model, val_loader, prediction_idx, device, v)
        
        # 更新学习率
        if scheduler_name.lower() == 'reduce_on_plateau':
            scheduler.step(val_loss)
        else:
            scheduler.step()
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['learning_rates'].append(optimizer.param_groups[0]['lr'])
        
        # 根据任务类型记录不同的指标
        is_regression = v is not None and prediction_idx is not None and prediction_idx < len(v) and v[prediction_idx] == 0
        if is_regression:
            history['train_mse'].append(train_metrics['mse'])
            history['val_mse'].append(val_metrics['mse'])
            history['train_accuracy'].append(0.0)  # 回归任务没有准确率
            history['val_accuracy'].append(0.0)
        else:
            history['train_accuracy'].append(train_metrics['accuracy'])
            history['val_accuracy'].append(val_metrics['accuracy'])
            history['train_mse'].append(0.0)  # 分类任务没有MSE
            history['val_mse'].append(0.0)
        
        # 打印训练信息
        if is_regression:
            logger.info(f'Epoch: {epoch}\t'
                       f'Train Loss: {train_loss:.6f}\t'
                       f'Val Loss: {val_loss:.6f}\t'
                       f'Train MSE: {train_metrics["mse"]:.6f}\t'
                       f'Val MSE: {val_metrics["mse"]:.6f}\t'
                       f'Val R²: {val_metrics["r2"]:.4f}')
        else:
            logger.info(f'Epoch: {epoch}\t'
                       f'Train Loss: {train_loss:.6f}\t'
                       f'Val Loss: {val_loss:.6f}\t'
                       f'Train Acc: {train_metrics["accuracy"]:.4f}\t'
                       f'Val Acc: {val_metrics["accuracy"]:.4f}\t'
                       f'Val AUC: {val_metrics["auc"]:.4f}')
        

        
        # 早停检查
        early_stopping(val_loss)
        if early_stopping.early_stop:
            logger.info("Early stopping triggered")
            break
    
    return model, history 