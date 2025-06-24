import torch
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.causal_attention_msk_model import CausalAttentionMskModel
from datasets.creditcard_dataset import load_creditcard_reconstruct_dataset
from torch.utils.data import DataLoader, random_split
import logging
import numpy as np
from models.mask_generators import SigmoidMaskGenerator
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

print(f"PyTorch版本: {torch.__version__}")

def evaluate_prediction_accuracy(model, data_loader, target_idx, device, v=None):
    """
    评估预测准确率（支持分类和回归）
    
    Args:
        model: 训练好的模型
        data_loader: 数据加载器
        target_idx: 目标特征索引
        device: 设备
        v: 特征类型向量，用于判断目标特征类型
    
    Returns:
        dict: 包含各种评估指标
    """
    model.eval()
    all_targets = []
    all_predictions = []
    all_pred_probs = []  # 存储预测概率用于AUC计算
    
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            # 测试时使用MSK embedding，传递target_idx确保目标列被mask
            outputs, prediction, mask = model(data, task_type='prediction', target_idx=target_idx)
            pred = prediction.squeeze(-1)
            
            # 根据目标特征类型处理预测结果
            if v is not None and target_idx < len(v):
                target_type = v[target_idx]
                if target_type == 0:  # 数值型特征
                    # 回归任务，直接使用预测值
                    pred_values = pred
                    pred_labels = pred  # 回归任务没有标签概念
                else:  # 分类特征
                    # 分类任务
                    if pred.dim() > 1 and pred.size(-1) > 1:
                        # 多分类情况，取正类的概率
                        pred_probs = torch.softmax(pred, dim=-1)[:, 1]  # 取类别1的概率
                        pred_labels = pred.argmax(dim=-1)
                    else:
                        # 二分类情况，使用sigmoid（与训练时的BCEWithLogitsLoss对应）
                        pred_probs = torch.sigmoid(pred)
                        pred_labels = (pred_probs > 0.5).long().view(-1)
            else:
                # 默认按分类处理（向后兼容）
                if pred.dim() > 1 and pred.size(-1) > 1:
                    pred_probs = torch.softmax(pred, dim=-1)[:, 1]
                    pred_labels = pred.argmax(dim=-1)
                else:
                    # 二分类情况，使用sigmoid
                    pred_probs = torch.sigmoid(pred)
                    pred_labels = (pred_probs > 0.5).long().view(-1)
            
            # 存储结果
            if v is not None and target_idx < len(v) and v[target_idx] == 0:
                # 数值型特征
                all_pred_probs.extend(pred_values.cpu().numpy())
                all_predictions.extend(pred_values.cpu().numpy())
            else:
                # 分类特征
                all_pred_probs.extend(pred_probs.cpu().numpy())
                all_predictions.extend(pred_labels.cpu().numpy())
            
            all_targets.extend(target[:, target_idx].cpu().numpy())
    
    all_targets = np.array(all_targets)
    all_predictions = np.array(all_predictions)
    all_pred_probs = np.array(all_pred_probs)
    
    # 根据目标特征类型计算不同的评估指标
    if v is not None and target_idx < len(v) and v[target_idx] == 0:
        # 数值型特征 - 回归任务
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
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

def load_and_test_model():
    """
    加载最优模型并测试测试集结果
    """
    # 设置随机种子，确保结果可复现
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据集
    print("加载信用卡数据集...")
    dataset, v, num_classes_dict = load_creditcard_reconstruct_dataset()
    
    # 确保v是torch.Tensor类型并移到正确的设备上
    if not isinstance(v, torch.Tensor):
        v = torch.tensor(v)
    v = v.to(device)
    
    # 确定预测目标（最后一列）
    target_idx = len(v) - 1  # 最后一列是预测目标
    
    # 按8:2比例顺序划分训练集和测试集（与训练时保持一致）
    total_size = len(dataset)
    train_test_split_idx = int(0.7 * total_size)
    
    # 按顺序截取：前80%为训练集，后20%为测试集
    train_and_val_dataset = torch.utils.data.Subset(dataset, range(0, train_test_split_idx))
    test_dataset = torch.utils.data.Subset(dataset, range(train_test_split_idx, total_size))
    
    # 从训练集中随机取20%作为验证集
    train_val_size = len(train_and_val_dataset)
    val_size = int(0.2 * train_val_size)
    train_size = train_val_size - val_size
    
    train_dataset, val_dataset = random_split(train_and_val_dataset, [train_size, val_size])
    
    # 创建测试集数据加载器
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # 初始化mask生成器（需要与训练时保持一致）
    mask_generator = SigmoidMaskGenerator(
        num_features=len(v),
        initial_threshold=0.2,
        final_threshold=0.2,
        threshold_multiplier=1.1
    )
    
    # 初始化模型（需要与训练时保持相同的架构）
    model = CausalAttentionMskModel(
        v=v,  # 特征类型向量
        num_classes_dict=num_classes_dict,  # 分类特征类别数
        d_model=64,  # 隐藏层维度
        dropout=0.1,  # dropout率
        share_embedding=True,  # 是否共享编码器和解码器的参数
        mask_generator=mask_generator,  # 使用SigmoidMaskGenerator
        target_idx=target_idx  # 指定目标索引
    ).to(device)
    
    # 加载最优模型
    model_path = 'checkpoints_causal_msk/best_model.pth'
    print(f"加载最优模型: {model_path}")
    
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"模型加载成功！")
    else:
        print(f"模型文件不存在: {model_path}")
        return None
    
    # 判断任务类型
    is_regression = v is not None and target_idx < len(v) and v[target_idx] == 0
    task_type = "回归任务" if is_regression else "分类任务"
    
    # 测试集评估（最终性能评估）
    print("\n" + "="*50)
    print("测试集性能评估结果")
    print("="*50)
    
    test_metrics = evaluate_prediction_accuracy(model, test_loader, target_idx, device, v)
    
    if is_regression:
        print(f"任务类型: {task_type}")
        print(f"MSE: {test_metrics['mse']:.4f}")
        print(f"MAE: {test_metrics['mae']:.4f}")
        print(f"R²: {test_metrics['r2']:.4f}")
        print(f"RMSE: {test_metrics['rmse']:.4f}")
    else:
        print(f"任务类型: {task_type}")
        print(f"准确率: {test_metrics['accuracy']:.4f}")
        print(f"精确率: {test_metrics['precision']:.4f}")
        print(f"召回率: {test_metrics['recall']:.4f}")
        print(f"F1分数: {test_metrics['f1_score']:.4f}")
        print(f"AUC: {test_metrics['auc']:.4f}")
    
    print("="*50)
    
    return test_metrics

if __name__ == "__main__":
    results = load_and_test_model()
    if results:
        print("测试完成！")
    else:
        print("测试失败！") 